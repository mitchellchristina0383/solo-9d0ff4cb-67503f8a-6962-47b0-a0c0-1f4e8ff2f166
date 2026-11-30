"""双面送检工作台。

业务规则（见 README）：
- 同一工件的正面(front)/侧面(side)由两台相机分别送检，每面只接收一次。
- 首面受理即开启 10 秒收件窗口，并把“当时已发布”的归一化统计量整组钉住；
  两面的推理都使用这份快照（revision 记录在工件上），期间发布换版不影响在途工件。
- 推理在线程池中异步执行（不持状态锁）：一件工件还在推理时，别的工件照样出结果。
- 截止前收下的面即使晚于截止才算完，也参与判定；截止后到达的面一律拒收。
- 任一面检出缺陷（label != intact）立即拦截；两面都合格才放行。
- 收件截止且已收下的面全部算完后仍无终判（如只收到一面），转人工复检。
- 终判/人工复检后补交或重传，只返回已有判定，状态不再变化。

状态机（工件级）：
    OPEN（收件中） ──两面齐且合格──> RELEASED（放行）
                  ──任一面缺陷──> REJECTED（拦截，可在窗口内提前发生）
                  ──窗口关闭且已收面算完仍无终判──> MANUAL_REVIEW（人工复检）
    RELEASED / REJECTED / MANUAL_REVIEW 均为终态，后续提交只回现有判定。
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .classifier import CLASS_NAMES, N_FEATURES, DefectClassifier
from .store import Store

FACES = ("front", "side")
FACE_LABELS = {"front": "正面", "side": "侧面"}

# 收件窗口长度（秒）：首面受理起 10 秒停止收件。
WINDOW_SECONDS = float(os.environ.get("INSPECT_WINDOW_SECONDS", "10"))
# 演示用推理耗时（毫秒），也可在提交时按件用 delay_ms 覆盖。
DEFAULT_INFER_DELAY_MS = int(os.environ.get("INSPECT_INFER_DELAY_MS", "0"))
# 推理线程数 >1：一件在算时，别的工件仍能完成推理。
MAX_WORKERS = int(os.environ.get("INSPECT_INFER_WORKERS", "4"))

ST_OPEN = "OPEN"
ST_RELEASED = "RELEASED"
ST_REJECTED = "REJECTED"
ST_MANUAL = "MANUAL_REVIEW"
TERMINAL_STATES = (ST_RELEASED, ST_REJECTED, ST_MANUAL)

VERDICT_PASS = "PASS"
VERDICT_REJECT = "REJECT"
VERDICT_MANUAL = "MANUAL_REVIEW"


@dataclass
class FaceRecord:
    face: str
    vector: np.ndarray
    received_monotonic: float
    received_wall: str
    delay_ms: int
    status: str = "PENDING"          # PENDING / DONE
    label: str | None = None
    is_defect: bool | None = None
    distance: float | None = None
    detail: dict | None = None
    finished_wall: str | None = None


@dataclass
class Workpiece:
    workpiece_id: str
    opened_monotonic: float
    opened_wall: str
    deadline_monotonic: float
    calibration_revision: int
    calibration_source: str
    calibration_mean: np.ndarray
    calibration_var: np.ndarray
    faces: dict[str, FaceRecord] = field(default_factory=dict)
    state: str = ST_OPEN
    verdict: str | None = None
    reason: str = ""
    judged_wall: str | None = None

    @property
    def window_closed(self) -> bool:
        return time.monotonic() >= self.deadline_monotonic

    def pending_faces(self) -> list[FaceRecord]:
        return [f for f in self.faces.values() if f.status == "PENDING"]


class InspectionService:
    def __init__(self, store: Store, classifier: DefectClassifier) -> None:
        self._store = store
        self._classifier = classifier
        self._lock = threading.RLock()
        self._items: dict[str, Workpiece] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=MAX_WORKERS, thread_name_prefix="infer"
        )
        self._stop = threading.Event()
        self._reaper = threading.Thread(
            target=self._reap_loop, name="inspect-reaper", daemon=True
        )
        self._reaper.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- 提交 -----------------------------------------------------------
    def submit(
        self, workpiece_id: str, face: str, vector: np.ndarray, delay_ms: int | None
    ) -> dict:
        """受理一个面。返回 {accepted, reason, workpiece}；拒绝不改变任何状态。"""
        if face not in FACES:
            raise ValueError(f"face 必须是 {FACES[0]}（正面）或 {FACES[1]}（侧面）")
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (N_FEATURES,):
            raise ValueError(f"vector 必须是长度 {N_FEATURES} 的数值数组")
        if delay_ms is None:
            delay_ms = DEFAULT_INFER_DELAY_MS
        delay_ms = max(0, int(delay_ms))

        now_mono = time.monotonic()
        now_wall = _wall_now()
        scheduled: list[tuple[Workpiece, FaceRecord, np.ndarray, np.ndarray]] = []

        with self._lock:
            wp = self._items.get(workpiece_id)
            if wp is not None and wp.state in TERMINAL_STATES:
                # 终判/人工复检后补交或重传：只返回已有判定。
                return {
                    "accepted": False,
                    "reason": "工件已有终判，补交/重传不再受理，仅返回已有判定",
                    "workpiece": self._wp_json(wp),
                }

            if wp is None:
                rev, source, mean, var = self._store.calibration_snapshot()
                wp = Workpiece(
                    workpiece_id=workpiece_id,
                    opened_monotonic=now_mono,
                    opened_wall=now_wall,
                    deadline_monotonic=now_mono + WINDOW_SECONDS,
                    calibration_revision=rev,
                    calibration_source=source,
                    calibration_mean=mean,
                    calibration_var=var,
                )
                self._items[workpiece_id] = wp
            elif now_mono > wp.deadline_monotonic:
                # 窗口已关闭。先让已收下的面完成评估，再拒收迟到的面。
                self._evaluate(wp, now_mono)
                return {
                    "accepted": False,
                    "reason": (
                        f"收件窗口已截止（首面受理后 {WINDOW_SECONDS:g} 秒），"
                        "该面不再受理"
                    ),
                    "workpiece": self._wp_json(wp),
                }

            if face in wp.faces:
                # 每面只接收一次：重传不覆盖原记录。
                return {
                    "accepted": False,
                    "reason": f"{FACE_LABELS[face]}（{face}）已受理，每面只接收一次",
                    "workpiece": self._wp_json(wp),
                }

            record = FaceRecord(
                face=face,
                vector=np.array(vector, dtype=float),
                received_monotonic=now_mono,
                received_wall=now_wall,
                delay_ms=delay_ms,
            )
            wp.faces[face] = record
            # 推理用快照在锁内取副本，任务本身在锁外执行，避免长推理阻塞其他工件。
            scheduled.append(
                (wp, record, np.array(wp.calibration_mean), np.array(wp.calibration_var))
            )
            snapshot = self._wp_json(wp)

        for wp_, rec, mean, var in scheduled:
            self._pool.submit(self._run_face, wp_, rec, mean, var)
        return {"accepted": True, "reason": "accepted", "workpiece": snapshot}

    # ---- 推理（线程池，无锁耗时） ---------------------------------------
    def _run_face(
        self,
        wp: Workpiece,
        rec: FaceRecord,
        mean: np.ndarray,
        var: np.ndarray,
    ) -> None:
        if rec.delay_ms:
            # 演示用：模拟相机/模型耗时，可让推理跨过收件截止。
            self._stop.wait(rec.delay_ms / 1000.0)
            if self._stop.is_set():
                return
        result = self._classifier.classify(rec.vector, mean, var)
        with self._lock:
            if rec.status != "PENDING":
                return
            rec.status = "DONE"
            rec.label = result["label"]
            rec.is_defect = result["label"] != "intact"
            rec.distance = result["distance"]
            rec.detail = result
            rec.finished_wall = _wall_now()
            self._evaluate(wp, time.monotonic())

    # ---- 判定（始终持锁） -----------------------------------------------
    def _evaluate(self, wp: Workpiece, now_mono: float | None = None) -> None:
        if wp.state in TERMINAL_STATES:
            return
        if now_mono is None:
            now_mono = time.monotonic()

        done = [f for f in wp.faces.values() if f.status == "DONE"]
        defects = [f for f in done if f.is_defect]

        # 规则 1：任一面检出缺陷即拦截（不必等另一面，也不必等截止）。
        if defects:
            self._finalize(
                wp,
                ST_REJECTED,
                VERDICT_REJECT,
                "、".join(
                    f"{FACE_LABELS[f.face]}检出缺陷({f.label})" for f in defects
                ),
            )
            return

        # 规则 2：两面都已收下且都算完、且都合格 → 放行。
        if len(wp.faces) == len(FACES) and not wp.pending_faces():
            self._finalize(wp, ST_RELEASED, VERDICT_PASS, "两面均合格，放行")
            return

        # 规则 3：收件截止，且已收下的面全部算完，仍无终判 → 人工复检。
        if now_mono >= wp.deadline_monotonic and not wp.pending_faces():
            missing = [f for f in FACES if f not in wp.faces]
            why = "、".join(f"缺少{FACE_LABELS[f]}（{f}）" for f in missing)
            self._finalize(
                wp,
                ST_MANUAL,
                VERDICT_MANUAL,
                f"收件截止且已收面均算完仍无终判：{why or '信息不足'}，转人工复检",
            )

    def _finalize(self, wp: Workpiece, state: str, verdict: str, reason: str) -> None:
        wp.state = state
        wp.verdict = verdict
        wp.reason = reason
        wp.judged_wall = _wall_now()

    def _reap_loop(self) -> None:
        # 周期扫描到期工件；查询路径也会顺带触发评估，双保险。
        while not self._stop.wait(0.2):
            with self._lock:
                now_mono = time.monotonic()
                for wp in self._items.values():
                    if wp.state == ST_OPEN and now_mono >= wp.deadline_monotonic:
                        self._evaluate(wp, now_mono)

    # ---- 查询 -----------------------------------------------------------
    def get(self, workpiece_id: str) -> dict | None:
        with self._lock:
            wp = self._items.get(workpiece_id)
            if wp is None:
                return None
            self._evaluate(wp, time.monotonic())
            return self._wp_json(wp)

    def list_all(self) -> list[dict]:
        with self._lock:
            now_mono = time.monotonic()
            for wp in self._items.values():
                if wp.state == ST_OPEN and now_mono >= wp.deadline_monotonic:
                    self._evaluate(wp, now_mono)
            items = sorted(
                self._items.values(), key=lambda w: w.opened_monotonic, reverse=True
            )
            return [self._wp_json(w) for w in items]

    # ---- 序列化 ---------------------------------------------------------
    def _wp_json(self, wp: Workpiece) -> dict:
        now_mono = time.monotonic()
        remaining = max(0.0, wp.deadline_monotonic - now_mono)
        faces = {}
        for name in FACES:
            rec = wp.faces.get(name)
            faces[name] = None if rec is None else self._face_json(rec)
        return {
            "workpiece_id": wp.workpiece_id,
            "state": wp.state,
            "verdict": wp.verdict,
            "reason": wp.reason,
            "calibration_revision": wp.calibration_revision,
            "calibration_source": wp.calibration_source,
            "opened_at": wp.opened_wall,
            "deadline_at": _iso(wp.deadline_monotonic),
            "window_seconds": WINDOW_SECONDS,
            "seconds_remaining": round(remaining, 3),
            "window_closed": now_mono >= wp.deadline_monotonic,
            "received_faces": sorted(wp.faces.keys()),
            "pending_faces": sorted(f.face for f in wp.pending_faces()),
            "judged_at": wp.judged_wall,
            "faces": faces,
        }

    @staticmethod
    def _face_json(rec: FaceRecord) -> dict:
        return {
            "face": rec.face,
            "face_label": FACE_LABELS[rec.face],
            "status": rec.status,
            "vector": rec.vector.tolist(),
            "received_at": rec.received_wall,
            "finished_at": rec.finished_wall,
            "delay_ms": rec.delay_ms,
            "label": rec.label,
            "is_defect": rec.is_defect,
            "distance": rec.distance,
            "class_names": list(CLASS_NAMES),
            "distances": None if rec.detail is None else rec.detail["distances"],
        }


def _wall_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) + (
        f".{int((time.time() % 1) * 1000):03d}"
    )


def _iso(mono_ts: float) -> str:
    """把单调时钟时刻换算回墙上时间字符串（依赖当前 monotonic 差值）。"""
    wall = time.time() + (mono_ts - time.monotonic())
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall)) + (
        f".{int((wall % 1) * 1000):03d}"
    )

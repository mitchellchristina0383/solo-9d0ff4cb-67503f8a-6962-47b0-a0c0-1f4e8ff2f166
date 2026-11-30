"""线程安全的内存状态：批统计、试跑有效性、发布版本。

状态说明：
- batches: 仅保存 BatchStats（n/mean/M2），重传同一 batch_id 直接替换。
- trial_fingerprint: 最近一次试跑时批次集合的内容指纹；为 None 表示没有试跑。
- 批次任何增/删/改都会让旧指纹失效，发布要求指纹与当前集合一致，
  即“批次一变，之前的试跑就不能用于发布”。
- active_revision: 已发布统计量的版本号，发布成功才递增。
"""

from __future__ import annotations

import threading

import numpy as np

from .classifier import CLASS_NAMES, N_FEATURES, DefectClassifier
from .stats import (
    BatchStats,
    batches_fingerprint,
    candidate_from_batches,
    stats_from_rows,
)


class Store:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._batches: dict[str, BatchStats] = {}
        self.classifier = DefectClassifier()
        # 初始现用统计量来自内置训练数据，视为第 0 版（基线）。
        self.active_revision = 0
        self.active_source = "builtin-seed"
        self.trial_fingerprint: str | None = None
        self.last_trial: dict | None = None

    # ---- 批次录入 -------------------------------------------------------
    def upsert_batch(self, batch_id: str, rows) -> tuple[BatchStats, bool]:
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2:
            raise ValueError("rows 必须是二维数组")
        if rows.shape[1] != N_FEATURES:
            raise ValueError(
                f"每批特征数必须为 {N_FEATURES}，收到 {rows.shape[1]}"
            )
        if rows.shape[0] == 0:
            raise ValueError("批次至少包含一行")
        stats = stats_from_rows(batch_id, rows)
        with self._lock:
            replaced = batch_id in self._batches
            self._batches[batch_id] = stats
            self.trial_fingerprint = None  # 批次变化，旧试跑作废
            self.last_trial = None
        return stats, replaced

    def delete_batch(self, batch_id: str) -> bool:
        with self._lock:
            existed = self._batches.pop(batch_id, None) is not None
            if existed:
                self.trial_fingerprint = None
                self.last_trial = None
            return existed

    def list_batches(self) -> list[dict]:
        with self._lock:
            return [b.to_json() for _, b in sorted(self._batches.items())]

    def has_batches(self) -> bool:
        with self._lock:
            return bool(self._batches)

    def candidate(self) -> tuple[np.ndarray, np.ndarray, str]:
        with self._lock:
            batches = list(self._batches.values())
            mean, var = candidate_from_batches(batches)
            return mean, var, batches_fingerprint(batches)

    # ---- 试跑 -----------------------------------------------------------
    def run_trial(self, vector) -> dict:
        with self._lock:
            mean, var, fingerprint = self.candidate()
            if fingerprint == "":
                raise ValueError("还没有任何批次，无法按候选统计量试跑")
            result = self.classifier.compare(vector, mean, var)
            result["fingerprint"] = fingerprint
            self.trial_fingerprint = fingerprint
            self.last_trial = result
            return result

    def trial_valid(self) -> bool:
        with self._lock:
            _, _, fingerprint = self.candidate()
            return (
                self.trial_fingerprint is not None
                and self.trial_fingerprint == fingerprint
            )

    # ---- 发布 -----------------------------------------------------------
    def publish(self) -> dict:
        """发布候选统计量。失败（无批次/试跑过期）抛 RuntimeError，现用量不动。"""
        with self._lock:
            mean, var, fingerprint = self.candidate()
            if not self._batches:
                raise RuntimeError("没有任何批次，无可发布的候选统计量")
            if self.trial_fingerprint is None:
                raise RuntimeError("尚未试跑，不能发布")
            if self.trial_fingerprint != fingerprint:
                raise RuntimeError("批次已变化，之前的试跑已失效，请重新试跑后再发布")
            self.classifier.publish(mean, var)
            self.active_revision += 1
            self.active_source = f"batches:{fingerprint}"
            return {
                "revision": self.active_revision,
                "fingerprint": fingerprint,
                "stats": self.classifier.stats_json(),
            }

    def calibration_snapshot(self) -> tuple[int, str, np.ndarray, np.ndarray]:
        """当前已发布校准的不可变快照 (revision, source, mean 副本, var 副本)。

        送检受理首面时取一次：推理全程使用该副本，此后发布换版不影响在途工件。
        """
        with self._lock:
            return (
                self.active_revision,
                self.active_source,
                np.array(self.classifier.active_mean, dtype=float),
                np.array(self.classifier.active_var, dtype=float),
            )

    def infer(self, vector) -> dict:
        with self._lock:
            result = self.classifier.classify(
                vector, self.classifier.active_mean, self.classifier.active_var
            )
            result["revision"] = self.active_revision
            result["source"] = self.active_source
            return result

    def snapshot(self) -> dict:
        with self._lock:
            mean, var, fingerprint = self.candidate()
            return {
                "n_features": N_FEATURES,
                "class_names": list(CLASS_NAMES),
                "active_revision": self.active_revision,
                "active_source": self.active_source,
                "active_stats": self.classifier.stats_json(),
                "candidate": (
                    None
                    if not self._batches
                    else {"mean": mean.tolist(), "variance": var.tolist()}
                ),
                "fingerprint": fingerprint or None,
                "trial_valid": self.trial_valid(),
                "last_trial": self.last_trial,
                "batches": self.list_batches(),
            }

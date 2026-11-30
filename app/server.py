"""Flask 操作页：校准（批次/试跑/发布/推理）与双面送检。"""

from __future__ import annotations

import numpy as np
from flask import Flask, jsonify, render_template, request

from .classifier import N_FEATURES
from .inspection import WINDOW_SECONDS, InspectionService
from .store import Store


def create_app() -> Flask:
    app = Flask(__name__)
    store = Store()
    app.config["STORE"] = store
    # 送检服务与校准共用同一个分类器与已发布统计量。
    inspection = InspectionService(store, store.classifier)
    app.config["INSPECTION"] = inspection

    def error(message: str, status: int = 400):
        return jsonify({"ok": False, "error": message}), status

    @app.get("/")
    def index():
        return render_template("index.html", n_features=N_FEATURES)

    @app.get("/inspect")
    def inspect_page():
        return render_template(
            "inspect.html", n_features=N_FEATURES, window_seconds=WINDOW_SECONDS
        )

    @app.get("/api/state")
    def get_state():
        return jsonify({"ok": True, "state": store.snapshot()})

    @app.post("/api/batches")
    def upsert_batch():
        payload = request.get_json(silent=True) or {}
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            return error("batch_id 不能为空")
        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows:
            return error("rows 必须是非空数组")
        try:
            arr = np.asarray(rows, dtype=float)
        except (TypeError, ValueError):
            return error("rows 中存在非数值项")
        if arr.ndim != 2 or arr.shape[1] != N_FEATURES:
            return error(f"每行必须恰好包含 {N_FEATURES} 个特征")
        try:
            stats, replaced = store.upsert_batch(batch_id, arr)
        except ValueError as exc:
            return error(str(exc))
        return jsonify(
            {
                "ok": True,
                "replaced": replaced,
                "batch": stats.to_json(),
                "state": store.snapshot(),
            }
        )

    @app.delete("/api/batches/<batch_id>")
    def delete_batch(batch_id: str):
        existed = store.delete_batch(batch_id)
        if not existed:
            return error(f"批次 {batch_id} 不存在", 404)
        return jsonify({"ok": True, "state": store.snapshot()})

    @app.get("/api/candidate")
    def get_candidate():
        mean, var, fingerprint = store.candidate()
        if fingerprint == "":
            return error("还没有批次，无候选统计量", 404)
        return jsonify(
            {
                "ok": True,
                "fingerprint": fingerprint,
                "mean": mean.tolist(),
                "variance": var.tolist(),
                "trial_valid": store.trial_valid(),
            }
        )

    @app.post("/api/trial")
    def run_trial():
        payload = request.get_json(silent=True) or {}
        vector = payload.get("vector")
        try:
            arr = np.asarray(vector, dtype=float)
        except (TypeError, ValueError):
            return error("vector 中存在非数值项")
        if arr.shape != (N_FEATURES,):
            return error(f"vector 必须是长度 {N_FEATURES} 的数组")
        try:
            result = store.run_trial(arr)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "trial": result, "state": store.snapshot()})

    @app.post("/api/publish")
    def publish():
        try:
            result = store.publish()
        except RuntimeError as exc:
            # 发布失败：不改动现用统计量，返回 409 让操作页提示。
            return jsonify(
                {
                    "ok": False,
                    "error": str(exc),
                    "active_revision": store.active_revision,
                    "active_stats": store.classifier.stats_json(),
                }
            ), 409
        return jsonify({"ok": True, "publish": result, "state": store.snapshot()})

    @app.post("/api/infer")
    def infer():
        payload = request.get_json(silent=True) or {}
        vector = payload.get("vector")
        try:
            arr = np.asarray(vector, dtype=float)
        except (TypeError, ValueError):
            return error("vector 中存在非数值项")
        if arr.shape != (N_FEATURES,):
            return error(f"vector 必须是长度 {N_FEATURES} 的数组")
        try:
            result = store.infer(arr)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "inference": result})

    # ---------------- 双面送检 ----------------
    @app.post("/api/inspection/submit")
    def inspection_submit():
        payload = request.get_json(silent=True) or {}
        workpiece_id = str(payload.get("workpiece_id", "")).strip()
        if not workpiece_id:
            return error("workpiece_id 不能为空")
        face = str(payload.get("face", "")).strip()
        vector = payload.get("vector")
        try:
            arr = np.asarray(vector, dtype=float)
        except (TypeError, ValueError):
            return error("vector 中存在非数值项")
        if arr.shape != (N_FEATURES,):
            return error(f"vector 必须是长度 {N_FEATURES} 的数组")
        delay_ms = payload.get("delay_ms")
        if delay_ms is not None:
            try:
                delay_ms = int(delay_ms)
                if delay_ms < 0:
                    raise ValueError
            except (TypeError, ValueError):
                return error("delay_ms 必须是非负整数（毫秒）")
        try:
            outcome = inspection.submit(workpiece_id, face, arr, delay_ms)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, **outcome})

    @app.get("/api/inspection/workpieces/<workpiece_id>")
    def inspection_get(workpiece_id: str):
        item = inspection.get(workpiece_id)
        if item is None:
            return error(f"工件 {workpiece_id} 不存在", 404)
        return jsonify({"ok": True, "workpiece": item})

    @app.get("/api/inspection/workpieces")
    def inspection_list():
        return jsonify(
            {
                "ok": True,
                "window_seconds": WINDOW_SECONDS,
                "active_revision": store.active_revision,
                "workpieces": inspection.list_all(),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    # 本地开发入口；容器内由 gunicorn 启动（单 worker 保证内存状态一致）。
    app.run(host="0.0.0.0", port=8000)

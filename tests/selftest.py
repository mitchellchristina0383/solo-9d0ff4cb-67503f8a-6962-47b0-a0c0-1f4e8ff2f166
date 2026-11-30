"""交付前自测：合并等价性 + 校准 HTTP 工作流 + 双面送检端到端。

用法（在仓库根目录）：
    python -I tests/selftest.py

覆盖：
  A. 统计层：不等长批次的 Welford+Chan 合并 == 拼接后一次 np.mean/np.var；
     同批号替换后的候选 == 新数据一次计算。
  B. HTTP 校准：分批录入、重传替换、试跑对照、批次变化后旧试跑发布被拒、
     无试跑发布被拒、发布成功后推理整组使用新统计量、发布失败保留现用量。
  C. HTTP 送检：收件窗口/每面一次/终判后拒收、两面合格放行、缺陷立即拦截、
     首面钉版且发布换版不影响在途工件、推理跨过收件截止仍参与判定、
     截止缺面转人工复检且迟到面拒收、一件在算时别的工件照常出结果。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.classifier import N_FEATURES, DefectClassifier  # noqa: E402
from app.stats import candidate_from_batches, stats_from_rows  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def reference(rows_list: list[np.ndarray]):
    all_rows = np.vstack(rows_list)
    return all_rows.mean(axis=0), all_rows.var(axis=0)  # ddof=0 总体方差


# ---------------- A. 纯统计层 ----------------
def test_statistics() -> dict[str, np.ndarray]:
    print("A. 统计层：不等长批次合并 / 替换")
    rng = np.random.default_rng(7)
    # 刻意不等长：13 / 29 / 7 / 41 行，再混入负偏移，覆盖不同量级。
    b1 = rng.normal(0.0, 1.0, size=(13, N_FEATURES))
    b2 = rng.normal(2.5, 0.8, size=(29, N_FEATURES))
    b3 = rng.normal(-1.7, 1.4, size=(7, N_FEATURES))
    batches = [stats_from_rows("b1", b1), stats_from_rows("b2", b2),
               stats_from_rows("b3", b3)]
    mean, var = candidate_from_batches(batches)
    ref_mean, ref_var = reference([b1, b2, b3])
    check("三批不等长合并均值 == 一次计算", np.allclose(mean, ref_mean, rtol=1e-12),
          f"max diff {np.abs(mean-ref_mean).max():.3e}")
    check("三批不等长合并总体方差 == 一次计算", np.allclose(var, ref_var, rtol=1e-10),
          f"max diff {np.abs(var-ref_var).max():.3e}")

    # 单批退化情况
    one = candidate_from_batches([batches[0]])
    check("单批候选 == 该批自身统计",
          np.allclose(one[0], b1.mean(axis=0)) and np.allclose(one[1], b1.var(axis=0)))

    # 替换：b2 换成另一批长度不同的数据
    b2_new = rng.normal(0.9, 1.1, size=(18, N_FEATURES))
    replaced = [batches[0], stats_from_rows("b2", b2_new), batches[2]]
    mean2, var2 = candidate_from_batches(replaced)
    ref_mean2, ref_var2 = reference([b1, b2_new, b3])
    check("替换 b2 后均值 == 新拼接一次计算", np.allclose(mean2, ref_mean2, rtol=1e-12))
    check("替换 b2 后方差 == 新拼接一次计算", np.allclose(var2, ref_var2, rtol=1e-10))

    # 再加入第四批，验证增量合并依然等价
    b4 = rng.normal(4.0, 0.3, size=(41, N_FEATURES))
    mean3, var3 = candidate_from_batches(replaced + [stats_from_rows("b4", b4)])
    ref_mean3, ref_var3 = reference([b1, b2_new, b3, b4])
    check("追加第四批后仍等价",
          np.allclose(mean3, ref_mean3, rtol=1e-12) and np.allclose(var3, ref_var3, rtol=1e-10))
    return {"b1": b1, "b2": b2, "b3": b3, "b2_new": b2_new}


# ---------------- B. HTTP 端到端 ----------------
def http(method: str, url: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def wait_ready(base: str, proc) -> None:
    for _ in range(50):
        if proc.poll() is not None:
            raise RuntimeError(f"服务进程提前退出，code={proc.returncode}")
        try:
            urllib.request.urlopen(base + "/api/state", timeout=2)
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("服务启动超时")


def test_http(data: dict[str, np.ndarray]) -> None:
    print("B. HTTP 端到端：录入 / 替换 / 试跑 / 发布 / 推理")
    port = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    workdir = tempfile.mkdtemp(prefix="calib-selftest-")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(
        [sys.executable, "-I", "-m", "flask", "--app", "app.server",
         "run", "--port", str(port)],
        cwd=ROOT, env={**env, "FLASK_RUN_PORT": str(port)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base, proc)

        status, payload = http("GET", base + "/api/state")
        check("初始状态 revision=0（内置基线）",
              status == 200 and payload["state"]["active_revision"] == 0)
        baseline_stats = payload["state"]["active_stats"]

        # 1. 无批次时发布应被拒绝，且现用量不变
        code, payload = http("POST", base + "/api/publish")
        check("无批次无试跑 → 发布拒绝 409", code == 409 and not payload["ok"])
        check("发布失败保留现用统计量",
              payload["active_stats"] == baseline_stats)

        # 2. 分批录入不等长批次
        for bid, key in (("B1", "b1"), ("B2", "b2"), ("B3", "b3")):
            code, payload = http("POST", base + "/api/batches",
                                 {"batch_id": bid, "rows": data[key].tolist()})
            check(f"上传批次 {bid}（n={len(data[key])}）",
                  code == 200 and payload["ok"] and payload["batch"]["n"] == len(data[key]))
            check(f"{bid} 首次上传 replaced=False", payload["replaced"] is False)

        # 3. 候选统计量 == 客户端拼接一次计算
        ref_mean, ref_var = reference([data["b1"], data["b2"], data["b3"]])
        code, payload = http("GET", base + "/api/candidate")
        check("候选均值与一次计算一致",
              np.allclose(payload["mean"], ref_mean, rtol=1e-12))
        check("候选总体方差与一次计算一致",
              np.allclose(payload["variance"], ref_var, rtol=1e-10))

        # 4. 特征数错误被拒
        bad_rows = np.zeros((3, N_FEATURES - 1)).tolist()
        code, payload = http("POST", base + "/api/batches",
                             {"batch_id": "BAD", "rows": bad_rows})
        check("特征数不符 → 400", code == 400 and not payload["ok"])

        # 5. 不试跑直接发布 → 拒绝
        code, payload = http("POST", base + "/api/publish")
        check("有批次但未试跑 → 发布拒绝 409", code == 409)
        check("拒绝后 revision 仍为 0", payload["active_revision"] == 0)

        # 6. 同一向量对照试跑
        vec = np.array([1.1, -0.4, 0.8, 2.2])
        code, payload = http("POST", base + "/api/trial", {"vector": vec.tolist()})
        check("试跑返回现用/候选两套结果",
              code == 200 and "active" in payload["trial"] and "candidate" in payload["trial"])
        check("试跑两分支使用同一向量",
              payload["trial"]["vector"] == vec.tolist())
        check("试跑后状态标记 trial_valid=true",
              payload["state"]["trial_valid"] is True)
        fp_before = payload["trial"]["fingerprint"]

        # 7. 批次一变（重传同批号替换），旧试跑失效
        code, payload = http("POST", base + "/api/batches",
                             {"batch_id": "B2", "rows": data["b2_new"].tolist()})
        check("重传 B2 → replaced=True", code == 200 and payload["replaced"] is True)
        check("替换后只剩 3 个批次且 B2 行数更新",
              len(payload["state"]["batches"]) == 3
              and next(b for b in payload["state"]["batches"] if b["batch_id"] == "B2")["n"]
              == len(data["b2_new"]))
        check("替换后 trial_valid=false（旧试跑作废）",
              payload["state"]["trial_valid"] is False)

        # 8. 用旧试跑发布 → 拒绝，现用量保留
        code, payload = http("POST", base + "/api/publish")
        check("旧试跑发布 → 409 拒绝", code == 409 and not payload["ok"])
        check("旧试跑拒绝后现用统计量仍是基线",
              payload["active_stats"] == baseline_stats
              and payload["active_revision"] == 0)

        # 9. 替换后的候选 == 新拼接一次计算
        ref_mean2, ref_var2 = reference([data["b1"], data["b2_new"], data["b3"]])
        code, payload = http("GET", base + "/api/candidate")
        check("替换后候选均值与一次计算一致",
              np.allclose(payload["mean"], ref_mean2, rtol=1e-12))
        check("替换后候选方差与一次计算一致",
              np.allclose(payload["variance"], ref_var2, rtol=1e-10))
        check("替换后指纹发生变化", payload["fingerprint"] != fp_before)

        # 10. 重新试跑 → 发布成功
        code, payload = http("POST", base + "/api/trial", {"vector": vec.tolist()})
        check("重新试跑成功", code == 200 and payload["state"]["trial_valid"] is True)
        code, payload = http("POST", base + "/api/publish")
        check("有效试跑 → 发布成功", code == 200 and payload["ok"])
        check("发布后 revision 递增到 1", payload["publish"]["revision"] == 1)
        check("发布的统计量等于候选",
              np.allclose(payload["publish"]["stats"]["mean"], ref_mean2)
              and np.allclose(payload["publish"]["stats"]["variance"], ref_var2))

        # 11. 推理整组使用新统计量：结果与分类器直接按新统计量算的一致
        code, payload = http("POST", base + "/api/infer", {"vector": vec.tolist()})
        check("推理返回 revision=1",
              code == 200 and payload["inference"]["revision"] == 1)

        # 独立复算：用发布后的统计量在进程外做同样的标准化最近质心分类
        from app.classifier import DefectClassifier
        clf = DefectClassifier()
        expected = clf.classify(vec, ref_mean2, ref_var2)
        check("推理标签与新统计量下的独立复算一致",
              payload["inference"]["label"] == expected["label"])
        check("推理距离与独立复算一致",
              np.isclose(payload["inference"]["distance"], expected["distance"]))

        # 12. 页面可访问
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        check("操作页 200 且含标题", resp.status == 200 and "归一化校准" in html)
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            out = proc.communicate()[0]
        if FAIL:
            print("---- 服务输出 ----")
            print(out)


def _start_server() -> tuple[str, subprocess.Popen]:
    port = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(
        [sys.executable, "-I", "-m", "flask", "--app", "app.server",
         "run", "--port", str(port)],
        cwd=ROOT, env={**env, "FLASK_RUN_PORT": str(port)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    wait_ready(base, proc)
    return base, proc


def _publish_revision(base: str, seed: int, rev: int) -> tuple[np.ndarray, np.ndarray]:
    """用一批可复现特征走完 录入→试跑→发布，返回该版 (mean, var)。"""
    rng = np.random.default_rng(seed)
    rows = rng.normal(loc=rev * 0.5, scale=1.0 + 0.1 * rev,
                      size=(60, N_FEATURES))
    code, payload = http("POST", base + "/api/batches",
                         {"batch_id": f"rev{rev}", "rows": rows.tolist()})
    assert code == 200 and payload["ok"], payload
    code, payload = http("POST", base + "/api/trial",
                         {"vector": [0.0] * N_FEATURES})
    assert code == 200 and payload["ok"], payload
    code, payload = http("POST", base + "/api/publish")
    assert code == 200 and payload["ok"], payload
    return rows.mean(axis=0), rows.var(axis=0)


def _wait_state(base: str, wp_id: str, states: set, timeout: float = 16.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        code, payload = http(
            "GET", base + "/api/inspection/workpieces/" + urllib.parse.quote(wp_id))
        assert code == 200, payload
        last = payload["workpiece"]
        if last["state"] in states:
            return last
        time.sleep(0.1)
    raise AssertionError(f"{wp_id} 未在 {timeout}s 内进入 {states}，最后状态 {last}")


def _classify_independent(vector, mean, var) -> str:
    """进程外独立复算标准化最近质心分类标签。"""
    from app.classifier import DefectClassifier
    return DefectClassifier().classify(np.asarray(vector, float),
                                       np.asarray(mean, float),
                                       np.asarray(var, float))["label"]


# 正物质心就在原点附近：零向量在任意版本下都判 intact（独立复算亦如此）。
INTACT_VEC = [0.0, 0.0, 0.0, 0.0]
# 缺陷向量：远离原点、贴近 scratch 簇质心 [3,1,-1,0.5]。
DEFECT_VEC = [3.0, 1.0, -1.0, 0.5]


def test_inspection() -> None:
    print("C. HTTP 双面送检端到端")
    base, proc = _start_server()
    try:
        # ---- C0. 基本校验与查询 ----
        code, payload = http("GET", base + "/api/inspection/workpieces/NOPE")
        check("查询不存在工件 → 404", code == 404 and not payload["ok"])

        code, payload = http("POST", base + "/api/inspection/submit",
                             {"workpiece_id": "BAD", "face": "top",
                              "vector": INTACT_VEC})
        check("非法面别 → 400", code == 400 and not payload["ok"])

        code, payload = http("POST", base + "/api/inspection/submit",
                             {"workpiece_id": "BAD", "face": "front",
                              "vector": [1.0, 2.0]})
        check("向量长度不符 → 400", code == 400 and not payload["ok"])

        code, payload = http("POST", base + "/api/inspection/submit",
                             {"workpiece_id": "BAD", "face": "front",
                              "vector": INTACT_VEC, "delay_ms": -3})
        check("负 delay_ms → 400", code == 400 and not payload["ok"])

        # 发布 revision 1，作为送检钉版基线。
        rev1_mean, rev1_var = _publish_revision(base, seed=101, rev=1)
        check("独立复算：零向量在 rev1 下为 intact",
              _classify_independent(INTACT_VEC, rev1_mean, rev1_var) == "intact")
        check("独立复算：缺陷向量在 rev1 下为非 intact",
              _classify_independent(DEFECT_VEC, rev1_mean, rev1_var) != "intact")

        # ---- C1. 两面合格 → 放行；每面只接收一次 ----
        code, p1 = http("POST", base + "/api/inspection/submit",
                        {"workpiece_id": "WP-PASS", "face": "front",
                         "vector": INTACT_VEC})
        check("WP-PASS 正面受理", code == 200 and p1["accepted"]
              and p1["workpiece"]["calibration_revision"] == 1)
        code, p_dup = http("POST", base + "/api/inspection/submit",
                           {"workpiece_id": "WP-PASS", "face": "front",
                            "vector": INTACT_VEC})
        check("同面重传被拒收且每面一次",
              code == 200 and not p_dup["accepted"]
              and "只接收一次" in p_dup["reason"])
        code, p2 = http("POST", base + "/api/inspection/submit",
                        {"workpiece_id": "WP-PASS", "face": "side",
                         "vector": INTACT_VEC})
        check("WP-PASS 侧面受理", code == 200 and p2["accepted"])
        wp = _wait_state(base, "WP-PASS", {"RELEASED", "REJECTED", "MANUAL_REVIEW"})
        check("两面合格 → 放行 RELEASED/PASS",
              wp["state"] == "RELEASED" and wp["verdict"] == "PASS")
        check("放行工件记录校准 revision 1", wp["calibration_revision"] == 1)
        check("两面推理均完成且标签 intact",
              all(wp["faces"][f]["status"] == "DONE"
                  and wp["faces"][f]["label"] == "intact" for f in ("front", "side")))

        # 终判后补交另一面/重传：只返回已有判定。
        code, p_late = http("POST", base + "/api/inspection/submit",
                            {"workpiece_id": "WP-PASS", "face": "side",
                             "vector": DEFECT_VEC})
        check("终判后重传 → 拒收并回现有判定",
              code == 200 and not p_late["accepted"]
              and p_late["workpiece"]["state"] == "RELEASED")
        code, payload = http("GET", base + "/api/inspection/workpieces/WP-PASS")
        check("重传不改变原判定与原向量",
              payload["workpiece"]["faces"]["side"]["vector"] == INTACT_VEC)

        # ---- C2. 任一面缺陷 → 立即拦截（无需等另一面/截止） ----
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-REJ", "face": "front", "vector": DEFECT_VEC})
        wp = _wait_state(base, "WP-REJ", {"REJECTED"})
        check("正面缺陷 → 立即 REJECTED",
              wp["state"] == "REJECTED" and wp["verdict"] == "REJECT")
        check("拦截理由点出缺陷面与标签", "缺陷" in wp["reason"])
        # 终判后另一面再送来，仍只回已有拦截判定。
        code, p_after = http("POST", base + "/api/inspection/submit",
                             {"workpiece_id": "WP-REJ", "face": "side",
                              "vector": INTACT_VEC})
        check("拦截后补交侧面 → 拒收，维持 REJECTED",
              not p_after["accepted"]
              and p_after["workpiece"]["state"] == "REJECTED")

        # ---- C3. 换版钉版：在途工件继续用首面受理时的 rev1 ----
        # 先送正面（钉住 rev1），随后发布 rev2，再送侧面；两面都必须按 rev1 推理。
        code, p_pin = http("POST", base + "/api/inspection/submit",
                           {"workpiece_id": "WP-PIN", "face": "front",
                            "vector": INTACT_VEC})
        check("WP-PIN 正面受理并钉住 revision 1",
              p_pin["accepted"] and p_pin["workpiece"]["calibration_revision"] == 1)
        rev2_mean, rev2_var = _publish_revision(base, seed=202, rev=2)
        code, state = http("GET", base + "/api/state")
        check("换版后全局现用为 revision 2",
              state["state"]["active_revision"] == 2)
        # 新工件首面此时应钉住 rev2，而在途 WP-PIN 仍是 rev1。
        code, p_new = http("POST", base + "/api/inspection/submit",
                           {"workpiece_id": "WP-NEWREV", "face": "front",
                            "vector": INTACT_VEC})
        check("换版后新工件钉住 revision 2",
              p_new["workpiece"]["calibration_revision"] == 2)
        # 第二面先补齐再等终判，避免只交一面等到截止被转人工。
        code, p_new_side = http("POST", base + "/api/inspection/submit",
                                {"workpiece_id": "WP-NEWREV", "face": "side",
                                 "vector": INTACT_VEC})
        check("WP-NEWREV 侧面受理", p_new_side["accepted"] is True)
        code, p_side = http("POST", base + "/api/inspection/submit",
                            {"workpiece_id": "WP-PIN", "face": "side",
                             "vector": INTACT_VEC})
        check("WP-PIN 侧面在换版后受理，仍属 revision 1",
              p_side["accepted"]
              and p_side["workpiece"]["calibration_revision"] == 1)
        wp = _wait_state(base, "WP-PIN", {"RELEASED", "REJECTED", "MANUAL_REVIEW"})
        check("WP-PIN 终判记录 revision 1（未被 rev2 污染）",
              wp["state"] == "RELEASED" and wp["calibration_revision"] == 1)
        # 独立复算：WP-PIN 两面距离应等于按 rev1 统计量算的值，而非 rev2。
        clf = DefectClassifier()
        for face in ("front", "side"):
            exp1 = clf.classify(np.array(INTACT_VEC), rev1_mean, rev1_var)
            exp2 = clf.classify(np.array(INTACT_VEC), rev2_mean, rev2_var)
            got = wp["faces"][face]["distance"]
            check(f"WP-PIN {face} 按 rev1 复算距离一致（且不同于 rev2）",
                  np.isclose(got, exp1["distance"])
                  and not np.isclose(got, exp2["distance"]))
        wp_new = _wait_state(base, "WP-NEWREV", {"RELEASED", "REJECTED",
                                                 "MANUAL_REVIEW"})
        check("WP-NEWREV 全程使用 revision 2",
              wp_new["calibration_revision"] == 2
              and wp_new["state"] == "RELEASED")

        # ---- C4. 推理跨过收件截止：截止前收下、截止后算完仍参与判定 ----
        t0 = time.monotonic()
        # 正面延迟 12s（窗口 10s），截止前受理、截止后才算完。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-LATE-OK", "face": "front",
              "vector": INTACT_VEC, "delay_ms": 12000})
        time.sleep(0.2)
        # 侧面快速受理并很快算完；此时窗口仍开着，不能因正面在算而误判。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-LATE-OK", "face": "side",
              "vector": INTACT_VEC, "delay_ms": 0})
        time.sleep(0.8)
        code, payload = http(
            "GET", base + "/api/inspection/workpieces/WP-LATE-OK")
        mid = payload["workpiece"]
        check("正面在算时不误判：状态仍 OPEN、侧面已 DONE",
              mid["state"] == "OPEN"
              and mid["faces"]["side"]["status"] == "DONE"
              and mid["faces"]["front"]["status"] == "PENDING")

        # 并行：一个只交正面且长推理的缺陷件，验证截止后算完仍拦截。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-LATE-DEFECT", "face": "front",
              "vector": DEFECT_VEC, "delay_ms": 12000})

        # 并行：只交一面的工件，截止且算完 → 人工复检；迟到面拒收。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-MANUAL", "face": "front",
              "vector": INTACT_VEC, "delay_ms": 0})

        # 并行：用于验证“一件在算时，别的工件也能出结果”。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-CONCURRENT", "face": "front",
              "vector": INTACT_VEC, "delay_ms": 12000})
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-CONCURRENT", "face": "side",
              "vector": INTACT_VEC, "delay_ms": 0})
        # 侧面无延迟，应在 10 秒窗口内很快完成；但因正面在算，终判需等正面。
        # 另取一个完全无延迟的工件，确认它能在长推理进行期间照常出终判。
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-FAST", "face": "front", "vector": INTACT_VEC})
        http("POST", base + "/api/inspection/submit",
             {"workpiece_id": "WP-FAST", "face": "side", "vector": INTACT_VEC})
        fast = _wait_state(base, "WP-FAST", {"RELEASED"}, timeout=5)
        check("别的工件在长推理进行期间照常出结果（WP-FAST 放行）",
              fast["state"] == "RELEASED"
              and time.monotonic() - t0 < 10)

        # 等 WP-MANUAL 自身的收件窗口关闭（它在 t0 之后才创建，不能用全局 t0 计时），
        # 再补交侧面 → 应被拒收。reaper 与请求存在竞态：可能先命中“窗口截止”分支，
        # 也可能工件已被转人工复检（终态）；两种情况下迟到的面都必须拒收。
        closed_deadline = time.monotonic() + 12
        while time.monotonic() < closed_deadline:
            _, cur = http("GET",
                          base + "/api/inspection/workpieces/WP-MANUAL")
            if cur["workpiece"]["window_closed"]:
                break
            time.sleep(0.1)
        check("WP-MANUAL 收件窗口已关闭", cur["workpiece"]["window_closed"] is True)
        code, p_cut = http("POST", base + "/api/inspection/submit",
                           {"workpiece_id": "WP-MANUAL", "face": "side",
                            "vector": INTACT_VEC})
        check("截止后到达的面被拒收（窗口截止或已终判）",
              not p_cut["accepted"]
              and ("截止" in p_cut["reason"] or "终判" in p_cut["reason"])
              and p_cut["workpiece"]["state"] in ("OPEN", "MANUAL_REVIEW"))

        manual = _wait_state(base, "WP-MANUAL", {"MANUAL_REVIEW"})
        check("截止缺面且已收面算完 → 人工复检",
              manual["state"] == "MANUAL_REVIEW"
              and manual["verdict"] == "MANUAL_REVIEW"
              and "缺少侧面" in manual["reason"])
        # 人工复检也是终态：再次补交仍只回已有判定。
        code, p_again = http("POST", base + "/api/inspection/submit",
                             {"workpiece_id": "WP-MANUAL", "face": "side",
                              "vector": INTACT_VEC})
        check("人工复检后补交 → 仍拒收且维持复检结论",
              not p_again["accepted"]
              and p_again["workpiece"]["state"] == "MANUAL_REVIEW")

        late_ok = _wait_state(base, "WP-LATE-OK", {"RELEASED"}, timeout=6)
        check("跨截止推理：截止前收下的正面算完后两面合格 → 放行",
              late_ok["state"] == "RELEASED"
              and all(late_ok["faces"][f]["status"] == "DONE"
                      for f in ("front", "side"))
              and late_ok["faces"]["front"]["finished_at"] is not None)

        late_def = _wait_state(base, "WP-LATE-DEFECT", {"REJECTED"}, timeout=6)
        check("跨截止推理：截止后算完的缺陷面仍参与判定 → 拦截",
              late_def["state"] == "REJECTED"
              and late_def["faces"]["front"]["is_defect"] is True)

        concurrent = _wait_state(base, "WP-CONCURRENT", {"RELEASED"}, timeout=6)
        check("WP-CONCURRENT 长推理正面算完后正常放行",
              concurrent["state"] == "RELEASED")

        # ---- C5. 列表页与页面可访问 ----
        code, payload = http("GET", base + "/api/inspection/workpieces")
        ids = {w["workpiece_id"] for w in payload["workpieces"]}
        check("列表接口返回全部在册工件且窗口为 10 秒",
              code == 200 and payload["window_seconds"] == 10.0
              and {"WP-PASS", "WP-REJ", "WP-PIN", "WP-MANUAL",
                   "WP-LATE-OK", "WP-LATE-DEFECT", "WP-CONCURRENT",
                   "WP-FAST", "WP-NEWREV"} <= ids)
        with urllib.request.urlopen(base + "/inspect", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        check("送检页 200 且含标题与窗口说明",
              resp.status == 200 and "双面送检" in html and "收件窗口" in html)
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            out = proc.communicate()[0]
        if FAIL:
            print("---- 服务输出 ----")
            print(out)


def main() -> int:
    data = test_statistics()
    test_http(data)
    test_inspection()
    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())

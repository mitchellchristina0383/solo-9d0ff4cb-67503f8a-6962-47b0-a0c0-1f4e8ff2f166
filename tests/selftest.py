"""交付前自测：合并等价性 + 完整 HTTP 工作流。

用法（在仓库根目录）：
    python -I tests/selftest.py

覆盖：
  A. 统计层：不等长批次的 Welford+Chan 合并 == 拼接后一次 np.mean/np.var；
     同批号替换后的候选 == 新数据一次计算。
  B. HTTP：分批录入、重传替换、试跑对照、批次变化后旧试跑发布被拒、
     无试跑发布被拒、发布成功后推理整组使用新统计量、发布失败保留现用量。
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
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.classifier import N_FEATURES  # noqa: E402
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


def main() -> int:
    data = test_statistics()
    test_http(data)
    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""批统计与并行合并。

设计约束：
- 服务端只保留每批的统计量（行数 n、逐特征均值 mean、逐特征平方偏差和 M2），
  不保留任何原始特征行。
- 单批用 Welford 在线算法收敛；多批用 Chan 并行算法合并，
  合并结果与把当前各批原始行拼成一个整体后一次计算的均值/总体方差一致
  （浮点误差在最后几位 ULP，自测用 np.allclose 核对）。
- 总体方差（population variance）= M2 / n，分母为 N 而非 N-1。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

# 防止除零的微小项；方差本身仍按 M2/n 原样给出。
VAR_EPS = 1e-12


@dataclass(frozen=True)
class BatchStats:
    """一批数据留下的全部信息（无原始行）。"""

    batch_id: str
    n: int
    mean: np.ndarray
    m2: np.ndarray  # sum((x - mean_batch)^2)，逐特征

    @property
    def variance(self) -> np.ndarray:
        return self.m2 / self.n if self.n else np.zeros_like(self.m2)

    def to_json(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "n": self.n,
            "mean": np.asarray(self.mean, dtype=float).tolist(),
            "variance": np.asarray(self.variance, dtype=float).tolist(),
        }


def stats_from_rows(batch_id: str, rows: np.ndarray) -> BatchStats:
    """对一批原始行跑 Welford，输出后原始行即可丢弃。"""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError("批次必须是至少一行的二维数组")
    n = 0
    mean = np.zeros(rows.shape[1], dtype=float)
    m2 = np.zeros(rows.shape[1], dtype=float)
    for x in rows:
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        m2 += delta * delta2
    return BatchStats(batch_id=batch_id, n=n, mean=mean, m2=m2)


def merge_stats(batches: list[BatchStats]) -> tuple[int, np.ndarray, np.ndarray]:
    """Chan 并行合并，返回 (n, mean, m2)。空列表返回零值。"""
    if not batches:
        return 0, np.zeros(0), np.zeros(0)
    n = batches[0].n
    mean = np.array(batches[0].mean, dtype=float)
    m2 = np.array(batches[0].m2, dtype=float)
    for b in batches[1:]:
        if b.n == 0:
            continue
        total = n + b.n
        delta = b.mean - mean
        mean = mean + delta * (b.n / total)
        m2 = m2 + b.m2 + delta**2 * (n * b.n / total)
        n = total
    return n, mean, m2


def candidate_from_batches(
    batches: list[BatchStats],
) -> tuple[np.ndarray, np.ndarray]:
    """当前全部批次的候选 (均值, 总体方差)，逐特征。"""
    n, mean, m2 = merge_stats(batches)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    variance = np.maximum(m2 / n, 0.0)
    return mean, variance


def batches_fingerprint(batches: list[BatchStats]) -> str:
    """当前批次集合的内容指纹；任一统计量变化即变。"""
    parts = []
    for b in sorted(batches, key=lambda x: x.batch_id):
        parts.append(
            f"{b.batch_id}|{b.n}|{b.mean.astype(float).tobytes().hex()}|"
            f"{b.m2.astype(float).tobytes().hex()}"
        )
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]

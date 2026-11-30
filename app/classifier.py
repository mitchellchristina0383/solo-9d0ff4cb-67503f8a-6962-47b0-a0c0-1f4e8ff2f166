"""内置缺陷分类器（NumPy 实现，固定种子，无外部模型文件）。

规则：最近质心分类。先用给定的 (均值, 总体方差) 把样本和各类质心一起做
z 分数归一化，再取归一化空间中欧氏距离最近的类。标准差取 sqrt(var)，
加极小项防止除零。
"""

from __future__ import annotations

import numpy as np

from .stats import VAR_EPS

CLASS_NAMES = ("intact", "scratch", "dent", "discoloration")
N_FEATURES = 4
_SEED = 20261130


def _seed_training_data() -> dict[str, np.ndarray]:
    """生成可复现的内置训练数据，每类一个高斯簇。"""
    rng = np.random.default_rng(_SEED)
    centers = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 1.0, -1.0, 0.5],
            [-2.0, 2.5, 1.5, -1.0],
            [1.0, -2.0, 2.0, 2.5],
        ]
    )
    scales = np.array([0.6, 0.8, 0.7, 0.9])
    data: dict[str, np.ndarray] = {}
    for name, center, scale in zip(CLASS_NAMES, centers, scales):
        data[name] = rng.normal(loc=center, scale=scale, size=(40, N_FEATURES))
    return data


class DefectClassifier:
    def __init__(self) -> None:
        training = _seed_training_data()
        self._centroids = np.vstack(
            [training[name].mean(axis=0) for name in CLASS_NAMES]
        )
        # 初始现用统计量：在整份训练数据上一次计算的逐特征均值/总体方差。
        all_rows = np.vstack([training[name] for name in CLASS_NAMES])
        self.active_mean = all_rows.mean(axis=0)
        self.active_var = all_rows.var(axis=0)  # ddof=0，总体方差

    @staticmethod
    def _z(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(var, 0.0) + VAR_EPS)
        return (np.asarray(x, dtype=float) - mean) / std

    def classify(
        self, x: np.ndarray, mean: np.ndarray, var: np.ndarray
    ) -> dict:
        """用给定统计量对单个向量分类。"""
        x = np.asarray(x, dtype=float)
        if x.shape != (N_FEATURES,):
            raise ValueError(f"特征向量长度必须为 {N_FEATURES}，收到 {x.shape}")
        z_x = self._z(x, mean, var)
        z_centroids = self._z(self._centroids, mean, var)
        dists = np.linalg.norm(z_centroids - z_x, axis=1)
        order = np.argsort(dists)
        best = int(order[0])
        return {
            "label": CLASS_NAMES[best],
            "distance": float(dists[best]),
            "distances": {
                CLASS_NAMES[int(i)]: float(dists[int(i)]) for i in order
            },
        }

    def compare(self, x: np.ndarray, candidate_mean, candidate_var) -> dict:
        """同一向量在现用与候选统计量下的分类对照。"""
        return {
            "vector": np.asarray(x, dtype=float).tolist(),
            "active": self.classify(x, self.active_mean, self.active_var),
            "candidate": self.classify(x, candidate_mean, candidate_var),
        }

    def stats_json(self) -> dict:
        return {
            "mean": self.active_mean.tolist(),
            "variance": self.active_var.tolist(),
        }

    def publish(self, mean: np.ndarray, var: np.ndarray) -> None:
        """原子切换现用统计量；调用方负责前置校验。"""
        self.active_mean = np.array(mean, dtype=float)
        self.active_var = np.array(var, dtype=float)

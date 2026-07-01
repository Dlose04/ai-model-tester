"""
数据漂移检测模块 —— KS 检验 + PSI 指标
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class DriftResult:
    """漂移检测结果"""

    feature_name: str
    ks_statistic: float
    ks_pvalue: float
    psi: float
    is_drifted: bool
    drift_level: str  # "none" / "moderate" / "severe"

    def summary(self) -> str:
        icon = {"none": "✅", "moderate": "⚠️", "severe": "🔴"}
        return (
            f"  {self.feature_name:<20s}  KS={self.ks_statistic:.4f} "
            f"(p={self.ks_pvalue:.4f})  PSI={self.psi:.4f}  "
            f"{icon.get(self.drift_level, '?')} {self.drift_level}"
        )


@dataclass
class DriftReport:
    """完整漂移检测报告"""

    results: List[DriftResult] = field(default_factory=list)
    n_features: int = 0
    n_drifted: int = 0

    def summary(self) -> str:
        lines = [
            f"📊 数据漂移检测报告  (特征数: {self.n_features}, 漂移: {self.n_drifted})",
            "=" * 70,
        ]
        for r in self.results:
            lines.append(r.summary())
        return "\n".join(lines)

    def to_dict(self) -> List[Dict]:
        return [
            {
                "feature": r.feature_name,
                "ks_statistic": r.ks_statistic,
                "ks_pvalue": r.ks_pvalue,
                "psi": r.psi,
                "is_drifted": r.is_drifted,
                "drift_level": r.drift_level,
            }
            for r in self.results
        ]


class DriftDetector:
    """数据漂移检测器

    支持:
    - KS 检验 (Kolmogorov-Smirnov test)
    - PSI (Population Stability Index)
    - 多特征批量检测

    用法:
        detector = DriftDetector(ks_threshold=0.05, psi_threshold=0.2)
        report = detector.detect(X_reference, X_current, feature_names=["age", "income"])
        print(report.summary())
    """

    def __init__(
        self,
        ks_threshold: float = 0.05,
        psi_threshold_moderate: float = 0.1,
        psi_threshold_severe: float = 0.25,
    ):
        """
        Args:
            ks_threshold: KS 检验 p 值阈值，低于此值认为漂移
            psi_threshold_moderate: PSI 中等漂移阈值
            psi_threshold_severe: PSI 严重漂移阈值
        """
        self.ks_threshold = ks_threshold
        self.psi_threshold_moderate = psi_threshold_moderate
        self.psi_threshold_severe = psi_threshold_severe

    @staticmethod
    def _compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
        """计算 PSI (Population Stability Index)"""
        # 使用 reference 的分位数作为分箱边界
        breakpoints = np.linspace(0, 100, n_bins + 1)
        bin_edges = np.percentile(reference, breakpoints)
        bin_edges[-1] = np.inf
        bin_edges[0] = -np.inf

        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)

        # 转为比例，避免零除
        ref_pct = (ref_counts + 1) / (len(reference) + n_bins)
        cur_pct = (cur_counts + 1) / (len(current) + n_bins)

        psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
        return float(psi)

    def _classify_psi(self, psi: float) -> Tuple[bool, str]:
        """根据 PSI 值分类漂移等级"""
        if psi < self.psi_threshold_moderate:
            return False, "none"
        elif psi < self.psi_threshold_severe:
            return True, "moderate"
        else:
            return True, "severe"

    def detect(
        self,
        X_reference: np.ndarray,
        X_current: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> DriftReport:
        """
        检测数据漂移

        Args:
            X_reference: 参考数据（如训练集），shape (n_samples, n_features)
            X_current: 当前数据（如推理集），shape (n_samples, n_features)
            feature_names: 特征名列表

        Returns:
            DriftReport
        """
        X_ref = np.atleast_2d(X_reference)
        X_cur = np.atleast_2d(X_current)

        if X_ref.shape[1] != X_cur.shape[1]:
            raise ValueError(
                f"特征维度不匹配: reference={X_ref.shape[1]}, current={X_cur.shape[1]}"
            )

        n_features = X_ref.shape[1]
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        elif len(feature_names) != n_features:
            raise ValueError("feature_names 长度与特征维度不匹配")

        results = []
        n_drifted = 0

        for i, name in enumerate(feature_names):
            ref_col = X_ref[:, i].astype(float)
            cur_col = X_cur[:, i].astype(float)

            # KS 检验
            ks_stat, ks_pval = stats.ks_2samp(ref_col, cur_col)

            # PSI
            psi = self._compute_psi(ref_col, cur_col)

            # 判定漂移
            is_drifted, drift_level = self._classify_psi(psi)
            # KS 检验也判定漂移
            if ks_pval < self.ks_threshold:
                is_drifted = True
                if drift_level == "none":
                    drift_level = "moderate"

            if is_drifted:
                n_drifted += 1

            results.append(
                DriftResult(
                    feature_name=name,
                    ks_statistic=ks_stat,
                    ks_pvalue=ks_pval,
                    psi=psi,
                    is_drifted=is_drifted,
                    drift_level=drift_level,
                )
            )

        return DriftReport(results=results, n_features=n_features, n_drifted=n_drifted)

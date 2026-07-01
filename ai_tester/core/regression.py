"""
回归检测模块 —— 对比新旧模型，自动检测性能退化
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

from ai_tester.core.benchmark import ModelTester, BenchmarkResult


@dataclass
class RegressionResult:
    """回归检测结果"""

    passed: bool                                # 是否通过（无退化）
    baseline_metrics: Dict[str, float]          # 基线模型指标
    current_metrics: Dict[str, float]           # 当前模型指标
    deltas: Dict[str, float] = field(default_factory=dict)  # 变化量
    alerts: List[str] = field(default_factory=list)          # 退化告警

    def summary(self) -> str:
        status = "✅ 通过" if self.passed else "❌ 未通过"
        lines = [
            f"🔄 回归检测: {status}",
            "=" * 50,
            f"{'指标':<20s} {'基线':>10s} {'当前':>10s} {'变化':>10s}",
            "-" * 50,
        ]
        for k in self.baseline_metrics:
            base = self.baseline_metrics[k]
            curr = self.current_metrics.get(k, float("nan"))
            delta = self.deltas.get(k, float("nan"))
            marker = " ⚠️" if delta < 0 else ""
            lines.append(f"  {k:<18s} {base:>10.4f} {curr:>10.4f} {delta:>+10.4f}{marker}")
        if self.alerts:
            lines.append("-" * 50)
            lines.append("告警:")
            for a in self.alerts:
                lines.append(f"  ⚠️ {a}")
        return "\n".join(lines)


class RegressionChecker:
    """模型回归检测器

    用法:
        checker = RegressionChecker(baseline_model=old_model)
        result = checker.compare(new_model=model, X_test=X_test, y_test=y_test)
        print(result.summary())
    """

    # 越高越好的指标（退化 = 下降）
    _HIGHER_IS_BETTER = {
        "accuracy", "precision_macro", "recall_macro", "f1_macro", "r2",
    }

    def __init__(
        self,
        baseline_model: Any,
        task: str = "classification",
        tolerance: float = 0.02,
        predict_fn: str = "predict",
    ):
        """
        Args:
            baseline_model: 基线模型（旧版本）
            task: "classification" 或 "regression"
            tolerance: 允许的最大性能下降幅度（默认 2%）
            predict_fn: 预测方法名
        """
        self.baseline_model = baseline_model
        self.task = task
        self.tolerance = tolerance
        self.predict_fn = predict_fn
        self._baseline_result: Optional[BenchmarkResult] = None

    def set_baseline_result(self, result: BenchmarkResult):
        """手动设置基线结果（避免重复计算）"""
        self._baseline_result = result

    def compare(
        self,
        new_model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> RegressionResult:
        """
        对比新模型与基线模型

        Args:
            new_model: 待检测的新模型
            X_test: 测试特征
            y_test: 测试标签

        Returns:
            RegressionResult
        """
        # 测基线
        if self._baseline_result is None:
            base_tester = ModelTester(self.baseline_model, predict_fn=self.predict_fn)
            self._baseline_result = base_tester.benchmark(X_test, y_test, task=self.task)

        # 测新模型
        new_tester = ModelTester(new_model, predict_fn=self.predict_fn)
        current_result = new_tester.benchmark(X_test, y_test, task=self.task)

        # 计算变化量
        deltas = {}
        alerts = []
        for k in self._baseline_result.metrics:
            base_val = self._baseline_result.metrics[k]
            curr_val = current_result.metrics.get(k)
            if curr_val is None:
                continue
            delta = curr_val - base_val
            deltas[k] = delta

            # 检查退化
            if k in self._HIGHER_IS_BETTER:
                if delta < -self.tolerance:
                    alerts.append(f"{k} 退化 {abs(delta):.4f}（超过阈值 {self.tolerance}）")
            else:
                # 越低越好的指标（如 MSE, RMSE, MAE）
                if delta > self.tolerance:
                    alerts.append(f"{k} 退化 {abs(delta):.4f}（超过阈值 {self.tolerance}）")

        return RegressionResult(
            passed=len(alerts) == 0,
            baseline_metrics=self._baseline_result.metrics,
            current_metrics=current_result.metrics,
            deltas=deltas,
            alerts=alerts,
        )

"""
性能基准测试模块 —— 评估模型精度、推理延迟、内存占用与吞吐量
"""

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


@dataclass
class BenchmarkResult:
    """单次基准测试结果"""

    task: str                          # classification / regression
    metrics: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0           # 单次推理平均延迟 (ms)
    latency_p95_ms: float = 0.0       # P95 延迟
    latency_p99_ms: float = 0.0       # P99 延迟
    throughput_per_sec: float = 0.0   # 吞吐量 (samples/sec)
    peak_memory_mb: float = 0.0       # 峰值内存 (MB)

    def summary(self) -> str:
        lines = [
            f"📊 基准测试报告 ({self.task})",
            "=" * 40,
        ]
        for k, v in self.metrics.items():
            lines.append(f"  {k:<25s} {v:.4f}")
        lines += [
            "-" * 40,
            f"  {'平均延迟':<25s} {self.latency_ms:.2f} ms",
            f"  {'P95 延迟':<25s} {self.latency_p95_ms:.2f} ms",
            f"  {'P99 延迟':<25s} {self.latency_p99_ms:.2f} ms",
            f"  {'吞吐量':<25s} {self.throughput_per_sec:.1f} samples/s",
            f"  {'峰值内存':<25s} {self.peak_memory_mb:.2f} MB",
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "metrics": self.metrics,
            "latency_ms": self.latency_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_p99_ms": self.latency_p99_ms,
            "throughput_per_sec": self.throughput_per_sec,
            "peak_memory_mb": self.peak_memory_mb,
        }


class BenchmarkSuite:
    """基准测试套件 —— 支持自定义指标与阈值断言"""

    def __init__(self):
        self._custom_metrics: List[Callable] = []
        self._assertions: Dict[str, tuple] = {}  # metric_name -> (op, threshold)

    def add_metric(self, name: str, fn: Callable):
        """添加自定义指标函数 fn(y_true, y_pred) -> float"""
        self._custom_metrics.append((name, fn))
        return self

    def assert_metric(self, name: str, op: str, threshold: float):
        """添加断言: assert_metric("accuracy", ">=", 0.85)"""
        self._assertions[name] = (op, threshold)
        return self

    def check_assertions(self, result: BenchmarkResult) -> Dict[str, bool]:
        """检查所有断言，返回 {metric_name: passed}"""
        checks = {}
        all_metrics = result.metrics
        for name, (op, threshold) in self._assertions.items():
            val = all_metrics.get(name)
            if val is None:
                checks[name] = False
                continue
            if op == ">=":
                checks[name] = val >= threshold
            elif op == ">":
                checks[name] = val > threshold
            elif op == "<=":
                checks[name] = val <= threshold
            elif op == "<":
                checks[name] = val < threshold
            elif op == "==":
                checks[name] = abs(val - threshold) < 1e-9
            else:
                checks[name] = False
        return checks


class ModelTester:
    """AI 模型性能基准测试器"""

    def __init__(self, model: Any, predict_fn: Optional[str] = "predict"):
        """
        Args:
            model: 任何有 .predict() 方法的模型对象
            predict_fn: 预测方法名，默认 "predict"；分类器可用 "predict_proba"
        """
        self.model = model
        self.predict_fn_name = predict_fn

    def _get_predict_fn(self) -> Callable:
        return getattr(self.model, self.predict_fn_name)

    def benchmark(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        task: str = "classification",
        n_runs: int = 5,
        warmup: int = 1,
        suite: Optional[BenchmarkSuite] = None,
    ) -> BenchmarkResult:
        """
        执行完整基准测试

        Args:
            X_test: 测试特征
            y_test: 测试标签
            task: "classification" 或 "regression"
            n_runs: 重复推理次数（取平均延迟）
            warmup: 预热轮数（不计入延迟统计）
            suite: 可选的 BenchmarkSuite（自定义指标 + 断言）

        Returns:
            BenchmarkResult
        """
        predict_fn = self._get_predict_fn()

        # ---- 预热 ----
        for _ in range(warmup):
            predict_fn(X_test[:1])

        # ---- 延迟 & 吞吐量测试 ----
        latencies = []
        tracemalloc.start()
        for _ in range(n_runs):
            t0 = time.perf_counter()
            y_pred = predict_fn(X_test)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies = np.array(latencies)
        total_samples = len(X_test)

        # ---- 精度指标 ----
        y_pred_final = predict_fn(X_test)
        metrics = self._compute_metrics(y_test, y_pred_final, task)

        # ---- 自定义指标 ----
        if suite:
            for name, fn in suite._custom_metrics:
                metrics[name] = fn(y_test, y_pred_final)

        result = BenchmarkResult(
            task=task,
            metrics=metrics,
            latency_ms=float(np.mean(latencies)),
            latency_p95_ms=float(np.percentile(latencies, 95)),
            latency_p99_ms=float(np.percentile(latencies, 99)),
            throughput_per_sec=total_samples / (np.mean(latencies) / 1000),
            peak_memory_mb=peak / 1024 / 1024,
        )

        # ---- 断言检查 ----
        if suite and suite._assertions:
            checks = suite.check_assertions(result)
            result.metrics.update(
                {f"assert_{k}": float(v) for k, v in checks.items()}
            )

        return result

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray, y_pred: np.ndarray, task: str
    ) -> Dict[str, float]:
        metrics = {}
        if task == "classification":
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision_macro"] = precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
            metrics["recall_macro"] = recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
            metrics["f1_macro"] = f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        elif task == "regression":
            metrics["mse"] = mean_squared_error(y_true, y_pred)
            metrics["rmse"] = np.sqrt(metrics["mse"])
            metrics["mae"] = mean_absolute_error(y_true, y_pred)
            metrics["r2"] = r2_score(y_true, y_pred)
        return metrics

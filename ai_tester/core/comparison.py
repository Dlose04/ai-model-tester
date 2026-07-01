"""
模型对比模块 —— 多模型横向 PK
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ai_tester.core.benchmark import ModelTester, BenchmarkResult


@dataclass
class ComparisonResult:
    """模型对比结果"""

    model_names: List[str]
    results: Dict[str, BenchmarkResult] = field(default_factory=dict)
    winner: str = ""
    rankings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "⚔️  模型对比报告",
            "=" * 70,
        ]
        # 表头
        if not self.results:
            return "无对比数据"

        first = next(iter(self.results.values()))
        metric_keys = list(first.metrics.keys())
        header = f"{'模型':<20s}"
        for k in metric_keys:
            header += f" {k:>12s}"
        header += f" {'延迟/ms':>10s} {'吞吐量':>10s}"
        lines.append(header)
        lines.append("-" * len(header))

        for name in self.model_names:
            r = self.results.get(name)
            if r is None:
                continue
            row = f"{name:<20s}"
            for k in metric_keys:
                row += f" {r.metrics.get(k, 0):>12.4f}"
            row += f" {r.latency_ms:>10.2f} {r.throughput_per_sec:>10.1f}"
            lines.append(row)

        lines.append("-" * len(header))
        lines.append(f"🏆 最优模型: {self.winner}")

        if self.rankings:
            lines.append("排名:")
            for i, name in enumerate(self.rankings, 1):
                lines.append(f"  {i}. {name}")

        return "\n".join(lines)


class ModelComparator:
    """多模型对比器

    用法:
        comparator = ModelComparator()
        comparator.add_model("RandomForest", rf_model)
        comparator.add_model("SVM", svm_model)
        comparator.add_model("LogisticRegression", lr_model)
        result = comparator.run(X_test, y_test, task="classification")
        print(result.summary())
    """

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._predict_fns: Dict[str, str] = {}

    def add_model(self, name: str, model: Any, predict_fn: str = "predict"):
        """添加待对比模型"""
        self._models[name] = model
        self._predict_fns[name] = predict_fn
        return self

    def run(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        task: str = "classification",
        primary_metric: Optional[str] = None,
    ) -> ComparisonResult:
        """
        执行对比测试

        Args:
            X_test: 测试特征
            y_test: 测试标签
            task: "classification" 或 "regression"
            primary_metric: 用于排名的主要指标

        Returns:
            ComparisonResult
        """
        # 若未指定主指标，则根据任务类型自动选择
        if primary_metric is None:
            primary_metric = "accuracy" if task == "classification" else "r2"

        results = {}
        model_names = list(self._models.keys())

        for name in model_names:
            tester = ModelTester(self._models[name], predict_fn=self._predict_fns[name])
            result = tester.benchmark(X_test, y_test, task=task)
            results[name] = result

        # 按主指标排名
        higher_is_better = task == "classification" or primary_metric == "r2"

        scored = []
        for name, r in results.items():
            score = r.metrics.get(primary_metric, 0)
            scored.append((name, score))

        scored.sort(key=lambda x: x[1], reverse=higher_is_better)
        rankings = [s[0] for s in scored]
        winner = rankings[0] if rankings else ""

        return ComparisonResult(
            model_names=model_names,
            results=results,
            winner=winner,
            rankings=rankings,
        )

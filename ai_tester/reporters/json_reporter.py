"""
JSON 报告生成器
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Any

from ai_tester.core.benchmark import BenchmarkResult
from ai_tester.core.comparison import ComparisonResult
from ai_tester.core.drift import DriftReport
from ai_tester.core.regression import RegressionResult


class JSONReporter:
    """生成结构化 JSON 测试报告"""

    @staticmethod
    def _build_report(report_type: str, data: dict) -> dict:
        return {
            "report_type": report_type,
            "generated_at": datetime.now().isoformat(),
            "data": data,
        }

    @staticmethod
    def from_benchmark(result: BenchmarkResult, output_path: str = "benchmark_report.json"):
        report = JSONReporter._build_report("benchmark", result.to_dict())
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ JSON 报告已保存: {output_path}")

    @staticmethod
    def from_regression(result: RegressionResult, output_path: str = "regression_report.json"):
        data = {
            "passed": result.passed,
            "baseline_metrics": result.baseline_metrics,
            "current_metrics": result.current_metrics,
            "deltas": result.deltas,
            "alerts": result.alerts,
        }
        report = JSONReporter._build_report("regression", data)
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ JSON 报告已保存: {output_path}")

    @staticmethod
    def from_drift(drift_report: DriftReport, output_path: str = "drift_report.json"):
        data = {
            "n_features": drift_report.n_features,
            "n_drifted": drift_report.n_drifted,
            "features": drift_report.to_dict(),
        }
        report = JSONReporter._build_report("drift", data)
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ JSON 报告已保存: {output_path}")

    @staticmethod
    def from_comparison(result: ComparisonResult, output_path: str = "comparison_report.json"):
        data = {
            "winner": result.winner,
            "rankings": result.rankings,
            "models": {name: r.to_dict() for name, r in result.results.items()},
        }
        report = JSONReporter._build_report("comparison", data)
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✅ JSON 报告已保存: {output_path}")

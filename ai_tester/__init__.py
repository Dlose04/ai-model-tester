"""
AI Model Tester — AI 模型自动化测试框架
"""

from ai_tester.core.benchmark import ModelTester, BenchmarkSuite
from ai_tester.core.regression import RegressionChecker
from ai_tester.core.drift import DriftDetector
from ai_tester.core.comparison import ModelComparator

__version__ = "1.0.0"
__all__ = [
    "ModelTester",
    "BenchmarkSuite",
    "RegressionChecker",
    "DriftDetector",
    "ModelComparator",
]

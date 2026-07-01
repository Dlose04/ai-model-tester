"""
完整示例 —— 演示 ai-model-tester 所有功能
"""

import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from ai_tester import ModelTester, BenchmarkSuite, RegressionChecker, DriftDetector, ModelComparator
from ai_tester.reporters import HTMLReporter, JSONReporter


def demo_benchmark():
    """🎯 性能基准测试"""
    print("\n" + "=" * 60)
    print("🎯 性能基准测试 Demo")
    print("=" * 60)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 基础测试
    tester = ModelTester(model)
    result = tester.benchmark(X_test, y_test, task="classification")
    print(result.summary())

    # 使用测试套件（自定义指标 + 断言）
    suite = BenchmarkSuite()
    suite.add_metric("custom_score", lambda yt, yp: np.mean(yp == yt))
    suite.assert_metric("accuracy", ">=", 0.90)
    result_with_suite = tester.benchmark(X_test, y_test, task="classification", suite=suite)
    print("\n带断言的测试结果:")
    for k, v in result_with_suite.metrics.items():
        print(f"  {k}: {v}")

    # 生成报告
    HTMLReporter.from_benchmark(result, "demo_benchmark.html")
    JSONReporter.from_benchmark(result, "demo_benchmark.json")


def demo_regression():
    """🔄 回归检测"""
    print("\n" + "=" * 60)
    print("🔄 回归检测 Demo")
    print("=" * 60)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    old_model = LogisticRegression(max_iter=200, random_state=42)
    old_model.fit(X_train, y_train)

    new_model = RandomForestClassifier(n_estimators=50, random_state=42)
    new_model.fit(X_train, y_train)

    checker = RegressionChecker(baseline_model=old_model, tolerance=0.02)
    result = checker.compare(new_model=new_model, X_test=X_test, y_test=y_test)
    print(result.summary())


def demo_drift():
    """📊 数据漂移检测"""
    print("\n" + "=" * 60)
    print("📊 数据漂移检测 Demo")
    print("=" * 60)

    np.random.seed(42)
    # 参考数据（训练分布）
    ref_data = np.column_stack([
        np.random.normal(0, 1, 1000),     # feature_0: 正常
        np.random.normal(5, 2, 1000),     # feature_1: 正常
        np.random.exponential(1, 1000),   # feature_2: 正常
    ])

    # 当前数据（轻微漂移 feature_1，严重漂移 feature_2）
    cur_data = np.column_stack([
        np.random.normal(0, 1, 800),       # feature_0: 无漂移
        np.random.normal(6, 2.5, 800),     # feature_1: 中等漂移
        np.random.exponential(3, 800),     # feature_2: 严重漂移
    ])

    detector = DriftDetector()
    report = detector.detect(
        ref_data, cur_data,
        feature_names=["age_norm", "income_norm", "score_exp"],
    )
    print(report.summary())

    HTMLReporter.from_drift(report, "demo_drift.html")
    JSONReporter.from_drift(report, "demo_drift.json")


def demo_comparison():
    """⚔️ 模型对比"""
    print("\n" + "=" * 60)
    print("⚔️ 模型对比 Demo")
    print("=" * 60)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=200, random_state=42),
    }

    comparator = ModelComparator()
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        comparator.add_model(name, mdl)

    result = comparator.run(X_test, y_test, task="classification")
    print(result.summary())

    HTMLReporter.from_comparison(result, "demo_comparison.html")
    JSONReporter.from_comparison(result, "demo_comparison.json")


if __name__ == "__main__":
    demo_benchmark()
    demo_regression()
    demo_drift()
    demo_comparison()
    print("\n✅ 所有 Demo 运行完成！")

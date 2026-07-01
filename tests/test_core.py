"""
单元测试 —— 覆盖核心功能模块
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ai_tester import ModelTester, BenchmarkSuite, RegressionChecker, DriftDetector, ModelComparator


# ---- Fixtures ----

@pytest.fixture
def iris_data():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, X_test, y_train, y_test


@pytest.fixture
def trained_rf(iris_data):
    X_train, _, y_train, _ = iris_data
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def trained_lr(iris_data):
    X_train, _, y_train, _ = iris_data
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    return model


# ---- Benchmark Tests ----

class TestBenchmark:
    def test_classification_benchmark(self, trained_rf, iris_data):
        _, X_test, _, y_test = iris_data
        tester = ModelTester(trained_rf)
        result = tester.benchmark(X_test, y_test, task="classification")
        assert result.task == "classification"
        assert "accuracy" in result.metrics
        assert result.metrics["accuracy"] > 0.8
        assert result.latency_ms > 0
        assert result.throughput_per_sec > 0

    def test_regression_benchmark(self, iris_data):
        from sklearn.linear_model import Ridge
        from sklearn.datasets import load_diabetes
        X, y = load_diabetes(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = Ridge()
        model.fit(X_train, y_train)
        tester = ModelTester(model)
        result = tester.benchmark(X_test, y_test, task="regression")
        assert result.task == "regression"
        assert "r2" in result.metrics
        assert "mse" in result.metrics

    def test_benchmark_suite_assertions(self, trained_rf, iris_data):
        _, X_test, _, y_test = iris_data
        suite = BenchmarkSuite()
        suite.assert_metric("accuracy", ">=", 0.5)
        tester = ModelTester(trained_rf)
        result = tester.benchmark(X_test, y_test, task="classification", suite=suite)
        assert "assert_accuracy" in result.metrics
        assert result.metrics["assert_accuracy"] == 1.0

    def test_custom_metric(self, trained_rf, iris_data):
        _, X_test, _, y_test = iris_data
        suite = BenchmarkSuite()
        suite.add_metric("my_metric", lambda yt, yp: float(np.mean(yp == yt)))
        tester = ModelTester(trained_rf)
        result = tester.benchmark(X_test, y_test, task="classification", suite=suite)
        assert "my_metric" in result.metrics

    def test_result_to_dict(self, trained_rf, iris_data):
        _, X_test, _, y_test = iris_data
        tester = ModelTester(trained_rf)
        result = tester.benchmark(X_test, y_test, task="classification")
        d = result.to_dict()
        assert "task" in d
        assert "metrics" in d
        assert isinstance(d["metrics"], dict)


# ---- Regression Tests ----

class TestRegression:
    def test_regression_pass(self, trained_rf, trained_lr, iris_data):
        _, X_test, _, y_test = iris_data
        checker = RegressionChecker(baseline_model=trained_lr, tolerance=0.2)
        result = checker.compare(new_model=trained_rf, X_test=X_test, y_test=y_test)
        assert isinstance(result.passed, bool)
        assert len(result.deltas) > 0

    def test_regression_with_tight_tolerance(self, trained_lr, iris_data):
        _, X_test, _, y_test = iris_data
        # 极低容差，几乎所有模型都会退化
        checker = RegressionChecker(baseline_model=trained_lr, tolerance=0.001)
        result = checker.compare(new_model=trained_lr, X_test=X_test, y_test=y_test)
        # 同模型不应退化
        assert result.passed is True


# ---- Drift Tests ----

class TestDrift:
    def test_no_drift(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, (500, 3))
        cur = np.random.normal(0, 1, (500, 3))
        detector = DriftDetector()
        report = detector.detect(ref, cur, feature_names=["a", "b", "c"])
        assert report.n_features == 3
        # 同分布应该几乎没有漂移
        assert report.n_drifted <= 1  # 允许统计波动

    def test_severe_drift(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, (500, 2))
        cur = np.random.normal(10, 5, (500, 2))
        detector = DriftDetector()
        report = detector.detect(ref, cur, feature_names=["x", "y"])
        assert report.n_drifted == 2

    def test_psi_computation(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0.5, 1.2, 1000)
        psi = DriftDetector._compute_psi(ref, cur)
        assert isinstance(psi, float)
        assert psi >= 0


# ---- Comparison Tests ----

class TestComparison:
    def test_model_comparison(self, trained_rf, trained_lr, iris_data):
        _, X_test, _, y_test = iris_data
        comparator = ModelComparator()
        comparator.add_model("RF", trained_rf)
        comparator.add_model("LR", trained_lr)
        result = comparator.run(X_test, y_test, task="classification")
        assert len(result.model_names) == 2
        assert result.winner in ["RF", "LR"]
        assert len(result.rankings) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

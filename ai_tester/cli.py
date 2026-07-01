"""
命令行接口
"""

import click
import json
import joblib
import numpy as np
import pandas as pd


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """🧪 AI Model Tester — AI 模型自动化测试框架"""
    pass


@cli.command()
@click.option("--model", required=True, help="模型文件路径 (.pkl)")
@click.option("--data", required=True, help="测试数据路径 (.csv)")
@click.option("--task", default="classification", type=click.Choice(["classification", "regression"]))
@click.option("--target", default=None, help="目标列名（默认取最后一列）")
@click.option("--output", default="benchmark_report.json", help="输出报告路径")
def benchmark(model, data, task, target, output):
    """🎯 性能基准测试"""
    from ai_tester import ModelTester
    from ai_tester.reporters import JSONReporter

    mdl = joblib.load(model)
    df = pd.read_csv(data)
    y_col = target or df.columns[-1]
    X = df.drop(columns=[y_col]).values
    y = df[y_col].values

    tester = ModelTester(mdl)
    result = tester.benchmark(X, y, task=task)
    click.echo(result.summary())
    JSONReporter.from_benchmark(result, output)


@cli.command()
@click.option("--baseline", required=True, help="基线模型路径 (.pkl)")
@click.option("--current", required=True, help="当前模型路径 (.pkl)")
@click.option("--data", required=True, help="测试数据路径 (.csv)")
@click.option("--task", default="classification", type=click.Choice(["classification", "regression"]))
@click.option("--tolerance", default=0.02, type=float, help="允许的性能下降阈值")
@click.option("--target", default=None, help="目标列名")
def regression(baseline, current, data, task, tolerance, target):
    """🔄 回归检测"""
    from ai_tester import RegressionChecker

    base_mdl = joblib.load(baseline)
    cur_mdl = joblib.load(current)
    df = pd.read_csv(data)
    y_col = target or df.columns[-1]
    X = df.drop(columns=[y_col]).values
    y = df[y_col].values

    checker = RegressionChecker(baseline_model=base_mdl, task=task, tolerance=tolerance)
    result = checker.compare(new_model=cur_mdl, X_test=X, y_test=y)
    click.echo(result.summary())


@cli.command()
@click.option("--reference", required=True, help="参考数据路径 (.csv)")
@click.option("--current", required=True, help="当前数据路径 (.csv)")
@click.option("--output", default="drift_report.json", help="输出报告路径")
def drift(reference, current, output):
    """📊 数据漂移检测"""
    from ai_tester import DriftDetector
    from ai_tester.reporters import JSONReporter

    ref_df = pd.read_csv(reference)
    cur_df = pd.read_csv(current)

    detector = DriftDetector()
    report = detector.detect(ref_df.values, cur_df.values, feature_names=list(ref_df.columns))
    click.echo(report.summary())
    JSONReporter.from_drift(report, output)


@cli.command()
@click.option("--models", required=True, multiple=True, help="模型路径列表 (.pkl)")
@click.option("--names", required=True, multiple=True, help="模型名称列表")
@click.option("--data", required=True, help="测试数据路径 (.csv)")
@click.option("--task", default="classification", type=click.Choice(["classification", "regression"]))
@click.option("--output", default="comparison_report.json", help="输出报告路径")
def compare(models, names, data, task, output):
    """⚔️ 模型对比"""
    from ai_tester import ModelComparator
    from ai_tester.reporters import JSONReporter

    if len(models) != len(names):
        raise click.BadParameter("模型数量与名称数量不匹配")

    df = pd.read_csv(data)
    y_col = df.columns[-1]
    X = df.drop(columns=[y_col]).values
    y = df[y_col].values

    comparator = ModelComparator()
    for path, name in zip(models, names):
        mdl = joblib.load(path)
        comparator.add_model(name, mdl)

    result = comparator.run(X, y, task=task)
    click.echo(result.summary())
    JSONReporter.from_comparison(result, output)


if __name__ == "__main__":
    cli()

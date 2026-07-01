"""
HTML 报告生成器
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_tester.core.benchmark import BenchmarkResult
from ai_tester.core.comparison import ComparisonResult
from ai_tester.core.drift import DriftReport
from ai_tester.core.regression import RegressionResult

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>AI Model Tester 报告</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, "Microsoft YaHei", sans-serif; background: #f5f7fa; color: #333; padding: 2rem; }}
  .container {{ max-width: 900px; margin: 0 auto; }}
  h1 {{ color: #1a56db; margin-bottom: .5rem; font-size: 1.8rem; }}
  .timestamp {{ color: #999; font-size: .85rem; margin-bottom: 2rem; }}
  .card {{ background: #fff; border-radius: 8px; padding: 1.5rem; margin-bottom: 1.2rem; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .card h2 {{ color: #1a56db; border-bottom: 2px solid #e8edf5; padding-bottom: .5rem; margin-bottom: 1rem; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: .6rem .8rem; text-align: left; border-bottom: 1px solid #eee; font-size: .9rem; }}
  th {{ background: #f0f4ff; color: #1a56db; font-weight: 600; }}
  .pass {{ color: #16a34a; font-weight: bold; }}
  .fail {{ color: #dc2626; font-weight: bold; }}
  .warn {{ color: #d97706; font-weight: bold; }}
  .badge {{ display: inline-block; padding: .15rem .5rem; border-radius: 4px; font-size: .8rem; color: #fff; }}
  .badge-green {{ background: #16a34a; }}
  .badge-red {{ background: #dc2626; }}
  .badge-yellow {{ background: #d97706; }}
  .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 1rem; }}
  .metric-box {{ background: #f0f4ff; border-radius: 6px; padding: 1rem; text-align: center; }}
  .metric-box .value {{ font-size: 1.5rem; font-weight: 700; color: #1a56db; }}
  .metric-box .label {{ font-size: .8rem; color: #666; margin-top: .3rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>🧪 AI Model Tester 报告</h1>
  <p class="timestamp">生成时间：{timestamp}</p>
  {content}
</div>
</body>
</html>"""


class HTMLReporter:
    """生成可视化 HTML 测试报告"""

    @staticmethod
    def from_benchmark(result: BenchmarkResult, output_path: str = "benchmark_report.html"):
        """从基准测试结果生成报告"""
        metrics_html = '<div class="metric-grid">'
        for k, v in result.metrics.items():
            metrics_html += f'<div class="metric-box"><div class="value">{v:.4f}</div><div class="label">{k}</div></div>'
        metrics_html += "</div>"

        perf_rows = ""
        for label, val in [
            ("平均延迟", f"{result.latency_ms:.2f} ms"),
            ("P95 延迟", f"{result.latency_p95_ms:.2f} ms"),
            ("P99 延迟", f"{result.latency_p99_ms:.2f} ms"),
            ("吞吐量", f"{result.throughput_per_sec:.1f} samples/s"),
            ("峰值内存", f"{result.peak_memory_mb:.2f} MB"),
        ]:
            perf_rows += f"<tr><td>{label}</td><td>{val}</td></tr>"

        content = f"""
        <div class="card">
          <h2>📊 精度指标（{result.task}）</h2>
          {metrics_html}
        </div>
        <div class="card">
          <h2>⚡ 性能指标</h2>
          <table><tr><th>指标</th><th>值</th></tr>{perf_rows}</table>
        </div>
        """
        html = HTML_TEMPLATE.format(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), content=content)
        Path(output_path).write_text(html, encoding="utf-8")
        print(f"✅ HTML 报告已保存: {output_path}")

    @staticmethod
    def from_regression(result: RegressionResult, output_path: str = "regression_report.html"):
        """从回归检测结果生成报告"""
        status = "通过 ✅" if result.passed else "未通过 ❌"
        badge_cls = "badge-green" if result.passed else "badge-red"

        rows = ""
        for k in result.baseline_metrics:
            base = result.baseline_metrics[k]
            curr = result.current_metrics.get(k, float("nan"))
            delta = result.deltas.get(k, float("nan"))
            delta_cls = "pass" if delta >= 0 else "fail"
            rows += f'<tr><td>{k}</td><td>{base:.4f}</td><td>{curr:.4f}</td><td class="{delta_cls}">{delta:+.4f}</td></tr>'

        alerts_html = ""
        if result.alerts:
            alerts_html = '<div class="card"><h2>⚠️ 告警</h2><ul>'
            for a in result.alerts:
                alerts_html += f'<li class="fail">{a}</li>'
            alerts_html += "</ul></div>"

        content = f"""
        <div class="card">
          <h2>🔄 回归检测结果 <span class="badge {badge_cls}">{status}</span></h2>
          <table>
            <tr><th>指标</th><th>基线</th><th>当前</th><th>变化</th></tr>
            {rows}
          </table>
        </div>
        {alerts_html}
        """
        html = HTML_TEMPLATE.format(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), content=content)
        Path(output_path).write_text(html, encoding="utf-8")
        print(f"✅ HTML 报告已保存: {output_path}")

    @staticmethod
    def from_drift(report: DriftReport, output_path: str = "drift_report.html"):
        """从漂移检测结果生成报告"""
        rows = ""
        for r in report.results:
            badge_cls = {"none": "badge-green", "moderate": "badge-yellow", "severe": "badge-red"}
            rows += (
                f'<tr><td>{r.feature_name}</td><td>{r.ks_statistic:.4f}</td>'
                f'<td>{r.ks_pvalue:.4f}</td><td>{r.psi:.4f}</td>'
                f'<td><span class="badge {badge_cls.get(r.drift_level, "")}">{r.drift_level}</span></td></tr>'
            )

        content = f"""
        <div class="card">
          <h2>📊 数据漂移检测（{report.n_drifted}/{report.n_features} 特征漂移）</h2>
          <table>
            <tr><th>特征</th><th>KS 统计量</th><th>KS p-value</th><th>PSI</th><th>漂移等级</th></tr>
            {rows}
          </table>
        </div>
        """
        html = HTML_TEMPLATE.format(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), content=content)
        Path(output_path).write_text(html, encoding="utf-8")
        print(f"✅ HTML 报告已保存: {output_path}")

    @staticmethod
    def from_comparison(result: ComparisonResult, output_path: str = "comparison_report.html"):
        """从模型对比结果生成报告"""
        if not result.results:
            return

        first = next(iter(result.results.values()))
        metric_keys = list(first.metrics.keys())

        header_cells = "<th>模型</th>" + "".join(f"<th>{k}</th>" for k in metric_keys) + "<th>延迟/ms</th><th>吞吐量</th>"
        rows = ""
        for name in result.model_names:
            r = result.results[name]
            winner_style = 'style="background:#f0fff0;font-weight:bold"' if name == result.winner else ""
            row = f"<tr {winner_style}><td>{name}</td>"
            for k in metric_keys:
                row += f"<td>{r.metrics.get(k, 0):.4f}</td>"
            row += f"<td>{r.latency_ms:.2f}</td><td>{r.throughput_per_sec:.1f}</td></tr>"
            rows += row

        content = f"""
        <div class="card">
          <h2>⚔️ 模型对比  🏆 最优: {result.winner}</h2>
          <table><tr>{header_cells}</tr>{rows}</table>
        </div>
        """
        html = HTML_TEMPLATE.format(timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), content=content)
        Path(output_path).write_text(html, encoding="utf-8")
        print(f"✅ HTML 报告已保存: {output_path}")

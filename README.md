# 🧪 AI Model Tester

> AI 模型自动化测试框架 —— 一行命令完成模型性能基准测试、回归检测、数据漂移监控与版本对比

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## ✨ 功能特性

| 功能 | 说明 |
|------|------|
| 🎯 **性能基准测试** | 一键评估模型精度、推理延迟、内存占用、吞吐量 |
| 🔄 **回归测试** | 自动对比新旧模型，检测性能退化 |
| 📊 **数据漂移检测** | KS 检验 + PSI 指标，监控训练/推理数据分布偏移 |
| ⚔️ **模型对比** | 多模型横向 PK，自动生成对比报告 |
| 📝 **自动报告** | 生成 HTML / JSON / Markdown 格式的测试报告 |
| 🖥️ **CLI 支持** | 命令行直接调用，方便集成 CI/CD |

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/shaoyixiang/ai-model-tester.git
cd ai-model-tester
pip install -e .
```

### 5 分钟上手

```python
from ai_tester import ModelTester, BenchmarkSuite, RegressionChecker
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# 准备数据
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练模型
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 🎯 性能基准测试
tester = ModelTester(model)
report = tester.benchmark(X_test, y_test, task="classification")
print(report.summary())

# 🔄 回归测试（对比新旧模型）
checker = RegressionChecker(baseline_model=old_model)
result = checker.compare(new_model=model, X_test=X_test, y_test=y_test)
print(f"回归检测: {'通过 ✅' if result.passed else '未通过 ❌'}")

# 📊 生成 HTML 报告
report.save_html("benchmark_report.html")
```

### CLI 用法

```bash
# 性能基准测试
ai-tester benchmark --model model.pkl --data test.csv --task classification

# 回归检测
ai-tester regression --baseline old_model.pkl --current new_model.pkl --data test.csv

# 数据漂移检测
ai-tester drift --reference train.csv --current inference.csv

# 模型对比
ai-tester compare --models model_a.pkl model_b.pkl --data test.csv
```

## 📁 项目结构

```
ai-model-tester/
├── ai_tester/                 # 核心包
│   ├── core/
│   │   ├── benchmark.py       # 性能基准测试
│   │   ├── regression.py      # 回归检测
│   │   ├── drift.py           # 数据漂移检测
│   │   └── comparison.py      # 模型对比
│   ├── reporters/
│   │   ├── html_reporter.py   # HTML 报告生成
│   │   └── json_reporter.py   # JSON 报告生成
│   └── cli.py                 # 命令行接口
├── examples/
│   └── demo.py                # 完整示例
├── tests/
│   └── test_core.py           # 单元测试
└── README.md
```

## 🧪 测试

```bash
pytest tests/ -v
```

## 📄 License

MIT License

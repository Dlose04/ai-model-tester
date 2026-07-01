from setuptools import setup, find_packages

setup(
    name="ai-model-tester",
    version="1.0.0",
    author="Shaoyixiang",
    description="AI 模型自动化测试框架 —— 性能基准、回归检测、数据漂移、模型对比",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "jinja2>=3.0.0",
        "click>=8.0.0",
        "joblib>=1.0.0",
    ],
    entry_points={
        "console_scripts": [
            "ai-tester=ai_tester.cli:cli",
        ],
    },
)

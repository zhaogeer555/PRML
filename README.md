# PRML 学习笔记

按周记录《Pattern Recognition and Machine Learning》相关模型的实现与实验。

## 目录

| 目录 | 内容 |
| --- | --- |
| `week01_ridge_regression/` | 岭回归（Ridge Regression）：系数路径、正则化强度 `alpha` 对系数的影响 |
| `week02_Bayesian Model/` | 贝叶斯模型比较（Bayesian Model Comparison） |

## 环境

- Python 3.x
- 依赖：`numpy`、`pandas`、`matplotlib`、`scikit-learn`

安装：

```bash
pip install numpy pandas matplotlib scikit-learn
```

## 运行

各周脚本可独立运行，例如：

```bash
python week01_ridge_regression/ridge.py
python week01_ridge_regression/ridge_regression.py
```

脚本使用的数据集（如 `sklearn.datasets.load_diabetes`）由 scikit-learn 内置，无需额外下载。

## 约定

- 数据文件、模型产物、虚拟环境等已在 `.gitignore` 中排除，只提交源码。

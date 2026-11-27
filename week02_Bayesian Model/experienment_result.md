# Week 2：Model Complexity and Bayesian Model Comparison

## 1. Nested models（嵌套模型）

若两个模型的参数空间满足：

$$
\Theta_1 \subseteq \Theta_2
$$

则有：

$$
\sup_{\theta \in \Theta_1} L(\theta)
\leq
\sup_{\theta \in \Theta_2} L(\theta)
$$

**结论：** 增加参数不会降低最大 likelihood。因为更大的参数空间包含原模型的所有可行解，因此最大似然值至少不变。

### 2. Overfitting（过拟合）

训练 likelihood 不包含模型复杂度惩罚。

复杂模型可能同时拟合真实信号与训练样本中的随机噪声，从而降低训练误差，却损害泛化能力。

随着模型复杂度增加：

- Training error 通常不增加；
- Test error 不一定持续下降；
- 模型可能逐渐拟合训练数据中的随机噪声。

### 3. Training fit versus generalization

相同训练误差不意味着相同泛化能力。

泛化表现还取决于：

- 模型复杂度；
- 参数估计的稳定性；
- 数据分布；
- Bias–variance trade-off。

训练误差衡量模型对已观测样本的拟合程度，而泛化误差衡量模型对未观测样本的预测能力。

### 4. Model selection criteria（模型选择准则）

- **AIC**

$$
\mathrm{AIC}=-2\log\hat L+2k
$$

通过固定参数惩罚估计预测 KL 风险。

- **BIC**

$$
\mathrm{BIC}=-2\log\hat L+k\log N
$$

惩罚项随样本量增长。在一定正则条件下，BIC 具有模型选择一致性。

- **Bayesian Evidence（模型证据）**

$$
p(D\mid M)
=
\int p(D\mid\theta,M)p(\theta\mid M)\,d\theta
$$

通过对参数空间积分，体现模型拟合程度与 prior 参数空间体积之间的权衡。

与最大 likelihood 不同，Evidence 不只关注最优参数点的拟合程度，还考虑模型在整个参数空间上的表现。

#### 5. Experiment result（实验结果）

在本次正弦回归实验中：

- 随着 polynomial degree 增加，训练 RMSE 总体下降，训练 log likelihood 总体改善；
- 测试误差在高阶模型中明显恶化，体现了过拟合；
- CV、AIC、BIC 和 $\alpha=1$ 下的 Evidence 均选择 3 阶模型。

Evidence 的模型排序依赖 prior precision $\alpha$。这说明 Bayesian Model Comparison 不仅由最大 likelihood 决定，也受到 prior 设定的影响。

**补充：** 当 $\alpha=100$ 时，Evidence 对 11 阶和 12 阶模型的结果几乎相同，两者的 log evidence 仅相差约 $0.0027$，不能认为 11 阶模型具有实质性优势。
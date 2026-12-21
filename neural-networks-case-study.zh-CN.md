# 实战：从线性分类器到两层网络

[英文原文](neural-networks-case-study.md) · [学习目录](学习路线.zh-CN.md)

> **本节读法**　准备 NumPy 和 Matplotlib。前半段读懂线性边界，再看隐藏层如何改变边界。

> **本节读法**　准备 NumPy 和 Matplotlib。前半段读懂线性边界，再看隐藏层如何改变边界。

**运行方法**　在同一个 Python 3 笔记本中按顺序运行代码块。需要 NumPy 和 Matplotlib。数据生成处固定随机种子，历史输出只供对照。两次训练分别重新初始化权重。

本节用二维数据完整实现一个小型神经网络。先从简单的线性分类器开始，再把它扩展成两层网络。你会看到，只要改动少量代码就可以完成这次扩展。

<a name='data'></a>

## 生成数据

先构造一组无法用直线分开的数据。三个类别分别沿三条螺旋臂分布，每个点有两个坐标。

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(231)
step_size, reg = 1.0, 1e-3
N = 100  # 每类的样本数
D = 2 # dimensionality
K = 3 # number of classes
X = np.zeros((N*K,D)) # data matrix (each row = single example)
y = np.zeros(N*K, dtype='uint8') # class labels
for j in range(K):
  ix = range(N*j,N*(j+1))
  r = np.linspace(0.0,1,N) # radius
  t = np.linspace(j*4,(j+1)*4,N) + np.random.randn(N)*0.2 # theta
  X[ix] = np.c_[r*np.sin(t), r*np.cos(t)]
  y[ix] = j
# lets visualize the data:
plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral)
plt.show()
```

<img src="assets/eg/spiral_raw.png">

通常要先对数据进行零中心化、标准化等预处理。这里两个特征的取值已大致落在 −1 到 1 之间，直接进入分类。

<a name='linear'></a>

## 训练 Softmax 线性分类器

<a name='init'></a>

### 初始化参数

先训练一个 Softmax 分类器。随机初始化权重，将偏置初始化为零。

```python
# 随机初始化参数
W = 0.01 * np.random.randn(D,K)
b = np.zeros((1,K))
```

D = 2 表示输入特征数，K = 3 表示类别数。每个类别对应一列权重和一个偏置。

<a name='scores'></a>

### 计算各类别的分数

线性分类器只需一次矩阵乘法，再加上偏置，就能同时计算整批样本的类别分数。

```python
# compute class scores for a linear classifier
scores = np.dot(X, W) + b
```

这里有 300 个二维样本。矩阵相乘得到 300×3 的分数矩阵，每行对应一个样本，每列对应一个类别。偏置利用广播加到每一行。

<a name='loss'></a>

### 计算损失

有了类别分数，还需要一个目标函数来衡量预测的好坏。将分数视为未归一化的对数概率，对单个样本使用下式计算交叉熵。

$$
L_i = -\log\left(\frac{e^{f_{y_i}}}{ \sum_j e^{f_j} }\right)
$$

Softmax 将每行分数变成总和为 1 的概率。单个样本的损失是正确类别概率的负对数。正确类别的概率越接近 1，损失就越接近 0。

完整的目标函数取所有样本损失的平均值，再加上权重的 L2 正则项。

$$
L =  \underbrace{ \frac{1}{N} \sum_i L_i }_\text{data loss} + \underbrace{ \frac{1}{2} \lambda \sum_k\sum_l W_{k,l}^2 }_\text{regularization loss}
$$

给定 scores 数组，先求每个类别的概率。取指数前减去每行最大值，避免数值溢出。这不会改变各类别的概率。

```python
num_examples = X.shape[0]
# get unnormalized probabilities
exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
# normalize them for each example
probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
```

probs 的形状为 300×3，每行是一组类别概率。用样本行号和真实类别下标成对索引，取出每个样本正确类别的概率并求负对数。

```python
correct_logprobs = -np.log(probs[range(num_examples),y])
```

correct_logprobs 是长度为 300 的数组。将其中的损失取平均，再加上正则项。

```python
# 损失为平均交叉熵加上正则项
data_loss = np.sum(correct_logprobs)/num_examples
reg_loss = 0.5*reg*np.sum(W*W)
loss = data_loss + reg_loss
```

reg 控制正则化强度。乘以 0.5 可以在求导时抵消平方项产生的系数 2。初始小随机权重使三个类别的概率都接近三分之一，因此初始损失约为 −ln(1/3) ≈ 1.1。损失下界为 0，但不一定能达到。

<a name='grad'></a>

### 用反向传播推导解析梯度

已经能评价任意一组参数的好坏。为了减小损失，还需要知道改变各个参数会产生什么影响。先考虑单个样本，记类别分数为 f，Softmax 概率为 p。

$$
p_k = \frac{e^{f_k}}{ \sum_j e^{f_j} } \hspace{1in} L_i =-\log\left(p_{y_i}\right)
$$

对每个类别的分数求损失的偏导，化简后等于预测概率减去真实类别的独热编码。

$$
\frac{\partial L_i }{ \partial f_k } = p_k - \mathbb{1}(y_i = k)
$$

例如 p = [0.2, 0.3, 0.5]，真实类别在中间，则分数梯度为 [0.2, −0.7, 0.5]。提高错误类别的分数会增大损失，提高正确类别的分数则会减小损失。

代码中对每一行的正确类别减去 1，再除以样本数，得到平均损失对分数矩阵的梯度。

```python
dscores = probs.copy()
dscores[range(num_examples),y] -= 1
dscores /= num_examples
```

回到 scores = XW + b。将梯度沿矩阵乘法和加法传回权重及偏置。

```python
dW = np.dot(X.T, dscores)
db = np.sum(dscores, axis=0, keepdims=True)
dW += reg*W # don't forget the regularization gradient
```

权重梯度为输入转置乘以分数梯度，再加 reg × W。偏置在各样本间共享，所以要沿样本轴把梯度相加。

<a name='update'></a>

### 更新参数

已知梯度后，沿负梯度方向走一步，步长由学习率控制。

```python
# 沿负梯度方向更新参数
W += -step_size * dW
b += -step_size * db
```

<a name='together'></a>

### 完整的 Softmax 分类器训练过程

把上述步骤放在一起，反复计算分数、损失和梯度，再更新参数。

```python
#Train a Linear Classifier

# 随机初始化参数
W = 0.01 * np.random.randn(D,K)
b = np.zeros((1,K))

# 设置超参数
step_size = 1e-0
reg = 1e-3 # 正则化强度

# 梯度下降循环
num_examples = X.shape[0]
for i in range(200):

  # 计算类别分数, [N x K]
  scores = np.dot(X, W) + b

  # 计算类别概率
  exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
  probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True) # [N x K]

  # 损失为平均交叉熵加上正则项
  correct_logprobs = -np.log(probs[range(num_examples),y])
  data_loss = np.sum(correct_logprobs)/num_examples
  reg_loss = 0.5*reg*np.sum(W*W)
  loss = data_loss + reg_loss
  if i % 10 == 0:
    print("iteration %d: loss %f" % (i, loss))

  # 计算损失对类别分数的梯度
  dscores = probs.copy()
  dscores[range(num_examples),y] -= 1
  dscores /= num_examples

  # 将梯度传回参数 (W,b)
  dW = np.dot(X.T, dscores)
  db = np.sum(dscores, axis=0, keepdims=True)

  dW += reg*W # regularization gradient

  # 沿负梯度方向更新参数
  W += -step_size * dW
  b += -step_size * db
```

运行后可以看到以下输出。

```
iteration 0: loss 1.096956
iteration 10: loss 0.917265
iteration 20: loss 0.851503
iteration 30: loss 0.822336
iteration 40: loss 0.807586
iteration 50: loss 0.799448
iteration 60: loss 0.794681
iteration 70: loss 0.791764
iteration 80: loss 0.789920
iteration 90: loss 0.788726
iteration 100: loss 0.787938
iteration 110: loss 0.787409
iteration 120: loss 0.787049
iteration 130: loss 0.786803
iteration 140: loss 0.786633
iteration 150: loss 0.786514
iteration 160: loss 0.786431
iteration 170: loss 0.786373
iteration 180: loss 0.786331
iteration 190: loss 0.786302
```

约 190 次迭代后，损失趋于稳定。接下来计算训练集准确率。

```python
# 计算训练集准确率
scores = np.dot(X, W) + b
predicted_class = np.argmax(scores, axis=1)
print('training accuracy: %.2f' % (np.mean(predicted_class == y)))
```

原示例的训练准确率只有 **49%**。可视化分类边界就能理解原因。直线不能沿着螺旋臂弯曲。

<img src="assets/eg/spiral_linear.png">

<a name='net'></a>

## 训练神经网络

线性分类器的表达能力有限。加入一层隐藏单元和非线性激活函数，得到两层神经网络。先初始化两层的参数。

```python
# 随机初始化参数
h = 100 # size of hidden layer
W = 0.01 * np.random.randn(D,h)
b = np.zeros((1,h))
W2 = 0.01 * np.random.randn(h,K)
b2 = np.zeros((1,K))
```

前向传播先计算隐藏层激活，再计算各类别的分数。

```python
# 计算类别分数 with a 2-layer Neural Network
hidden_layer = np.maximum(0, np.dot(X, W) + b) # note, ReLU activation
scores = np.dot(hidden_layer, W2) + b2
```

变化集中在这一行隐藏层计算。矩阵乘法加偏置后，ReLU 将所有负值置零。

Softmax 概率、数据损失和对分数的梯度计算保持不变。先向后计算第二层的权重和偏置梯度。

```python
# 隐藏层改变了分数，必须用新的分数重算梯度。
shifted = scores - scores.max(axis=1, keepdims=True)
probs = np.exp(shifted)
probs /= probs.sum(axis=1, keepdims=True)
dscores = probs.copy()
dscores[np.arange(len(y)), y] -= 1
dscores /= len(y)
# first backprop into parameters W2 and b2
dW2 = np.dot(hidden_layer.T, dscores)
db2 = np.sum(dscores, axis=0, keepdims=True)
```

第二层的输入是隐藏层的激活值。还要继续计算损失对这些激活值的梯度。

```python
dhidden = np.dot(dscores, W2.T)
```

穿过 ReLU 反向传播时，前向激活为零的位置不传递梯度。

```python
# backprop the ReLU non-linearity
dhidden[hidden_layer <= 0] = 0
```

再穿过第一层线性变换，得到第一层参数的梯度。

```python
# finally into W,b
dW = np.dot(X.T, dhidden)
db = np.sum(dhidden, axis=0, keepdims=True)
```

到这里已经得到全部梯度。加上两个权重矩阵的正则化梯度，就可以更新参数。完整训练代码如下。

```python
# 随机初始化参数
h = 100 # size of hidden layer
W = 0.01 * np.random.randn(D,h)
b = np.zeros((1,h))
W2 = 0.01 * np.random.randn(h,K)
b2 = np.zeros((1,K))

# 设置超参数
step_size = 1e-0
reg = 1e-3 # 正则化强度

# 梯度下降循环
num_examples = X.shape[0]
for i in range(10000):

  # 计算类别分数, [N x K]
  hidden_layer = np.maximum(0, np.dot(X, W) + b) # note, ReLU activation
  scores = np.dot(hidden_layer, W2) + b2

  # 计算类别概率
  exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
  probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True) # [N x K]

  # 损失为平均交叉熵加上正则项
  correct_logprobs = -np.log(probs[range(num_examples),y])
  data_loss = np.sum(correct_logprobs)/num_examples
  reg_loss = 0.5*reg*np.sum(W*W) + 0.5*reg*np.sum(W2*W2)
  loss = data_loss + reg_loss
  if i % 1000 == 0:
    print("iteration %d: loss %f" % (i, loss))

  # 计算损失对类别分数的梯度
  dscores = probs.copy()
  dscores[range(num_examples),y] -= 1
  dscores /= num_examples

  # 将梯度传回参数
  # first backprop into parameters W2 and b2
  dW2 = np.dot(hidden_layer.T, dscores)
  db2 = np.sum(dscores, axis=0, keepdims=True)
  # next backprop into hidden layer
  dhidden = np.dot(dscores, W2.T)
  # backprop the ReLU non-linearity
  dhidden[hidden_layer <= 0] = 0
  # finally into W,b
  dW = np.dot(X.T, dhidden)
  db = np.sum(dhidden, axis=0, keepdims=True)

  # add regularization gradient contribution
  dW2 += reg * W2
  dW += reg * W

  # 沿负梯度方向更新参数
  W += -step_size * dW
  b += -step_size * db
  W2 += -step_size * dW2
  b2 += -step_size * db2
```

示例输出如下。

```
iteration 0: loss 1.098744
iteration 1000: loss 0.294946
iteration 2000: loss 0.259301
iteration 3000: loss 0.248310
iteration 4000: loss 0.246170
iteration 5000: loss 0.245649
iteration 6000: loss 0.245491
iteration 7000: loss 0.245400
iteration 8000: loss 0.245335
iteration 9000: loss 0.245292
```

再次计算训练集准确率。

```python
# 计算训练集准确率
hidden_layer = np.maximum(0, np.dot(X, W) + b)
scores = np.dot(hidden_layer, W2) + b2
predicted_class = np.argmax(scores, axis=1)
print('training accuracy: %.2f' % (np.mean(predicted_class == y)))
```

原示例达到 **98%**。图中可以看到网络已经学会弯曲的分类边界。这里比较的是训练集表现。

<img src="assets/eg/spiral_net.png">

## 总结

在同一组二维数据上，我们训练了线性分类器和两层神经网络。改动主要有两处：前向计算增加隐藏层，反向计算则要继续穿过隐藏层，把梯度传给第一层。

[在线查看原笔记本](http://cs.stanford.edu/people/karpathy/cs231nfiles/minimal_net.html) · [下载原始 ipynb](http://cs.stanford.edu/people/karpathy/cs231nfiles/minimal_net.ipynb)

---

**读完自测**　比较两次训练的准确率，并说出为什么它们不能代替测试集指标。

上节 [神经网络](neural-networks-1.zh-CN.md)  ·  [打开 PyTorch 练习](pytorch.zh-CN.ipynb)  ·  下节 [初始化与正则化](neural-networks-2.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

---

**读完自测**　比较两次训练的准确率，并说出为什么它们不能代替测试集指标。

上节 [神经网络](neural-networks-1.zh-CN.md)  ·  [打开 PyTorch 练习](pytorch.zh-CN.ipynb)  ·  下节 [初始化与正则化](neural-networks-2.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

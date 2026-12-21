# 循环神经网络与长短期记忆网络

[对照英文原文](rnn.md) · [学习目录](学习路线.zh-CN.md)

> **本节读法**　先做[实验 4](numpy-to-attention.zh-CN.ipynb)，再读字符级语言模型一节。

> **本节读法**　先做[实验 4](numpy-to-attention.zh-CN.ipynb)，再读字符级语言模型一节。

[RNN 入门](#intro) · [字符级语言模型](#char) · [多层 RNN](#multi) · [LSTM](#lstm)

<a name='intro'></a>

## RNN 入门

循环神经网络（RNN）可以处理序列。下图展示了几种输入输出关系，从单个输入对应单个输出，到一个输入生成一串结果、多个输入汇总为一个结果，以及序列到序列的映射。通过递归地更新状态，每个时间步的预测都可以依赖此前多个时间步的信息。

<img src="assets/rnn/types.png" width="100%">

### 为什么前面介绍的卷积网络还不够？

视频描述任务的输入帧数和输出文本长度都可能变化。例如，10 分钟和 10 小时的视频包含的帧数差别很大。前面采用固定尺寸输入输出的图像分类网络不能直接处理这种情况。我们引入循环结构，逐步读取输入并生成输出。这里的限制针对前述固定尺寸架构，卷积运算本身并不要求所有输入长度相同。

### 循环神经网络如何工作？

把 RNN 看成一个带内部状态的模块。每步接收当前输入，结合上一步的状态得到新状态。沿时间轴展开后，循环就表现为一串使用相同参数的计算节点。

<img src="assets/rnn/rnn_blackbox.png" width="16%" > 
<img src="assets/rnn/unrolledRNN.png" width="60%" >

更准确地说，状态更新遵循递推式

$$
h_t = f_W(h_{t-1}, x_t)
$$

其中 $x_t$ 是当前输入，$h_{t-1}$ 是上一时刻的隐藏状态，$h_t$ 是新状态。所有时间步都使用同一个函数 $f_W$，共享同一组权重。

最简单的循环网络称为基础 RNN（vanilla RNN）。将前一状态和当前输入分别做线性变换，相加后逐元素应用双曲正切函数。

$$
h_t = \tanh(W_{hh}h_{t-1} + W_{xh}x_t)
$$

<img src="assets/rnn/vanilla_rnn_mformula_1.png" width="80%" >

根据隐藏状态 $h_t$ 计算预测分数。

$$
y_t = W_{hy}h_t
$$

<img src="assets/rnn/vanilla_rnn_mformula_2.png" width="40%" >

接下来给抽象的 $x,h,y$ 赋予具体含义。

<a name='char'></a>

## 实例：字符级语言模型

一个直观的任务是根据已经读过的字符预测下一个字符。假设整个训练集只有字符串“hello”，词表按顺序包含 h、e、l、o 四个字符。

<img src="assets/rnn/char_level_language_model.png" width="60%" >

每一步把一个字符编码成独热向量（one-hot）。对应字符的位置为 1，其余位置为 0。例如 h 对应

$$
\begin{bmatrix}1 \\ 0 \\ 0 \\ 0 \end{bmatrix} = \text{"h"}\ \ 
\begin{bmatrix}0 \\ 1 \\ 0 \\ 0 \end{bmatrix} = \text{"e"}\ \ 
\begin{bmatrix}0 \\ 0 \\ 1 \\ 0 \end{bmatrix} = \text{"l"}\ \ 
\begin{bmatrix}0 \\ 0 \\ 0 \\ 1 \end{bmatrix} = \text{"o"}
$$

利用递推式把上一步的隐藏状态和当前输入组合起来，得到新的隐藏状态。下图示例中的四次更新如下（隐藏状态数值取近似值）

$$
\begin{aligned}
\begin{bmatrix}0.3 \\ -0.1 \\ 0.9 \end{bmatrix} &= \tanh(W_{hh}\begin{bmatrix}0 \\ 0 \\ 0 \end{bmatrix} + W_{xh}\begin{bmatrix}1 \\ 0 \\ 0 \\ 0 \end{bmatrix}) \ \ \ \ &(1) \\
\begin{bmatrix}1.0 \\ 0.3 \\ 0.1 \end{bmatrix} &= \tanh(W_{hh}\begin{bmatrix}0.3 \\ -0.1 \\ 0.9 \end{bmatrix} + W_{xh}\begin{bmatrix}0 \\ 1 \\ 0 \\ 0 \end{bmatrix}) \ \ \ \ &(2) \\
\begin{bmatrix}0.1 \\ -0.5 \\ -0.3 \end{bmatrix} &= \tanh(W_{hh}\begin{bmatrix}1.0 \\ 0.3 \\ 0.1 \end{bmatrix} + W_{xh}\begin{bmatrix}0 \\ 0 \\ 1 \\ 0 \end{bmatrix}) \ \ \ \ &(3) \\
\begin{bmatrix}-0.3 \\ 0.9 \\ 0.7 \end{bmatrix} &= \tanh(W_{hh}\begin{bmatrix}0.1 \\ -0.5 \\ -0.3 \end{bmatrix} + W_{xh}\begin{bmatrix}0 \\ 0 \\ 1 \\ 0 \end{bmatrix}) \ \ \ \ &(4)
\end{aligned}
$$

对每个时间步重复以上操作，用共享的输出权重将隐藏状态映射成四个字符的分数。读入 h 后，第一个时间步的分数如下。

$$
\begin{bmatrix}1.0 \\ 2.2 \\ -3.0 \\ 4.1 \end{bmatrix} \rightarrow \begin{bmatrix}\text{"h"} \\ \text{"e"} \\ \text{"l"}\\ \text{"o"} \end{bmatrix}
$$

按词表顺序，h、e、l、o 的分数分别是 1.0、2.2、−3.0 和 4.1。最高分对应 o，因此当前预测错了。训练序列中 h 之后应该是 e，图里用绿色突出它的分数 2.2。希望提高正确字符的相对分数。

> 译注：原文第三个字符重复写成了 e，这里按词表修正为 l。这里列出的是原始分数，需要 softmax 才能得到概率。

训练时依次用 h、e、l、l 预测 e、l、l、o。每一步都有已知目标，可以用 softmax 和交叉熵计算损失。沿展开的网络反向传播各步误差，累加共享权重收到的梯度，再更新权重，使正确字符的预测概率提高。同样的方法可以推广到更大的训练集。

<a name='multi'></a>

## 多层 RNN

前面的网络只有一层循环结构。可以将多个循环层纵向堆叠，使模型学习更加复杂的序列表示。

<img src="assets/rnn/multilayer_rnn.png" width="40%" >

图中三层 RNN 各有一组权重。同一时刻，第一层的隐藏状态作为第二层的输入，第二层的隐藏状态再传给第三层。每层还从前一时刻接收自己的状态。各层在同一张计算图上联合训练。

<a name='lstm'></a>

## 长短期记忆网络（LSTM）

基础 RNN 在长序列上可能难以学习距离较远的依赖。先从梯度如何随时间传递来理解这一点。

### 基础 RNN 中的梯度传递与梯度消失

$$ h_t = \tanh(W_{hh}h_{t-1} + W_{xh}x_t) $$

考虑最后一个时间步的损失 $L_t$。为更新循环权重 $W_{hh}$，需要计算损失对它的导数。沿时间展开后，链式法则会引入连续多个时间步的导数乘积。把单个时间步的状态更新对前一状态的雅可比矩阵记为 $J_s$。这里采用列向量，并假设损失仅来自最后一步 $T$。

$$
J_s=\frac{\partial h_s}{\partial h_{s-1}}
=\operatorname{diag}(1-h_s^2)\,W_{hh}
$$

$$
\nabla_{h_k} L_T=J_{k+1}^{\mathsf T}J_{k+2}^{\mathsf T}\cdots J_T^{\mathsf T}\nabla_{h_T}L_T.
$$

这里 $h_s^2$ 表示逐元素平方。以三步为例，先将最后一步的梯度乘以 $J_3^{\mathsf T}$，再乘以 $J_2^{\mathsf T}$，才能将它传回 $h_1$。这是对隐藏状态求导。共享权重的梯度还包含每个时间步对损失的贡献。

**梯度消失**　双曲正切函数的导数为 $1-\tanh^2(z)$，通常小于 1。当多步雅可比矩阵的连乘不断缩小时，来自后面时间步的梯度几乎无法影响最早的状态。模型因此很难从长序列中学到远距离的关系。

**去掉非线性函数会怎样？**　即使去掉 tanh，反向传播仍需反复乘以循环权重矩阵的转置。跨越 $k$ 步的线性部分可表示为 $(W_{hh}^{\mathsf T})^k$。

- 最大奇异值大于 1 时，某些方向的梯度可能被放大，甚至造成数值溢出。
- 最大奇异值小于 1 时，沿时间反传的梯度会衰减。

> 译注：这里写的是一条路径上梯度的传播因子。共享参数的完整梯度还要累加它在各时间步的贡献。最大奇异值大于 1 并不保证梯度一定爆炸。

实际训练中可以通过梯度裁剪限制过大的梯度。梯度消失仍然存在，因此我们进一步研究 LSTM。

### LSTM 的计算公式

每个时间步接收输入 $x_t$、上一时刻的隐藏状态 $h_{t-1}$ 和记忆状态 $c_{t-1}$。先计算遗忘门、输入门、输出门以及候选记忆。下式将原稿中的上一时刻下标统一为 $t-1$。

$$
\begin{aligned}
f_t &= \sigma(W_{hf}h_{t-1} + W_{xf}x_t) \\
i_t &= \sigma(W_{hi}h_{t-1} + W_{xi}x_t) \\
o_t &= \sigma(W_{ho}h_{t-1} + W_{xo}x_t) \\
g_t &= \text{tanh}(W_{hg}h_{t-1} + W_{xg}x_t) \\
\end{aligned}
$$

<img src="assets/rnn/lstm_mformula_1.png" width="50%" >

再更新记忆状态和隐藏状态。

$$
\begin{aligned}
c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\
h_t &= o_t \odot \text{tanh}(c_t) \\
\end{aligned}
$$

<img src="assets/rnn/lstm_mformula_2.png" width="40%" >

符号 $\odot$ 表示逐元素乘法（Hadamard 积）。三个门经过 sigmoid，分量都在 0 与 1 之间。候选记忆经过 tanh，分量在 −1 与 1 之间。

- **遗忘门** $f_t$ 控制上一时刻的记忆保留多少。
- **输入门** $i_t$ 控制候选记忆 $g_t$ 写入多少。
- **输出门** $o_t$ 控制经过 tanh 的记忆有多少成为隐藏状态。

关键在于记忆状态有一条相对直接的传递路径。上一时刻的记忆经过遗忘门后，与新写入的记忆相加。沿这条直接路径反向传播时，局部梯度由遗忘门的激活值控制。训练可以调整这些门，让需要保留的信息和梯度传得更远。

<img src="assets/rnn/lstm_highway.png" width="70%" >

### LSTM 解决了梯度消失吗？

如果遗忘门取 1、输入门取 0，记忆状态就会保持不变，信息可以跨越许多时间步。基础 RNN 仅靠循环权重和非线性变换很难做到这一点。LSTM 降低了学习长程依赖的难度，但仍可能出现梯度消失或爆炸。

---

**读完自测**　用 hello 说明每个时间步看到了什么、应该预测哪个字符。

上节 [卷积网络](convolutional-networks.zh-CN.md)  ·  下节 [注意力](attention.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

---

**读完自测**　用 hello 说明每个时间步看到了什么、应该预测哪个字符。

上节 [卷积网络](convolutional-networks.zh-CN.md)  ·  下节 [注意力](attention.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

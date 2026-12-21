# 注意力机制（Attention）

[对照英文原文](attention.md) · [学习目录](学习路线.zh-CN.md)

> **本节读法**　先按一个查询看懂加权求和，再看多个查询的矩阵写法。

> **本节读法**　先按一个查询看懂加权求和，再看多个查询的矩阵写法。

[动机](#motivation) · [通用注意力](#attention) · [计算步骤](#operations) · [自注意力](#self) · [掩码](#masked) · [多头](#multihead) · [总结](#summary) · [论文](#resources)

前面介绍了卷积神经网络（CNN）和循环神经网络（RNN）。这一节从图像描述任务出发，介绍一种能按需提取信息的网络层。

<a name='motivation'></a>

### 为什么需要注意力？

给定一幅图像，要让模型生成一句描述。先看看普通 CNN 和 RNN 组合起来会遇到什么困难。

下图中，预训练的 CNN 提取并汇总图像特征，得到特征向量 $c=h_0$。循环网络以此为初始状态，每个时间步生成一个词元。经过五个时间步，得到描述“surfer riding on wave”（冲浪者正在浪上滑行）。

<img src="assets/att/captioning.png" width="80%">

问题在于，模型写整段描述时只能依赖最初压缩好的图像信息。假如要说清冲浪者上衣的颜色、波浪朝向等细节，甚至要生成几百到几千个词元，单个固定长度的向量就容易成为信息瓶颈。

人观察场景时，想看清哪一块，就会把目光移向那里。注意力层借用了这个思路，让模型在生成不同的词时关注图像的不同区域。

加入注意力后，流程中多了对齐分数矩阵和注意力权重矩阵。每个时间步都有自己的上下文向量 $c_i$。模型把当前隐藏状态 $h_i$ 与各位置的图像特征送入多层感知机，得到形状为 $H\times W$ 的分数矩阵。对所有空间位置做 softmax，得到总和为 1 的权重。将每个位置的特征乘以对应权重，再汇总，就能突出当前需要的区域。整个过程可微，因此模型能自行学习权重。

<img src="assets/att/captioning-attention.png" width="60%">

<a name='attention'></a>

### 通用注意力层

把图像描述中的计算推广到其他任务，得到下图左边的通用注意力层。右边是稍后介绍的自注意力层。

<img src="assets/att/attention.png" width="70%">

输入包括 $N$ 个输入向量组成的 $X$，形状为 $N\times D_x$，以及 $M$ 个查询向量组成的 $Q$，形状为 $M\times D_k$。前例中，图像特征是输入，循环网络的隐藏状态是查询。每个查询产生一个输出。图中输出 $Y$ 的形状为 $M\times D_k$，更一般地，若值向量的维数为 $D_v$，则输出为 $M\times D_v$。

图中央的彩色网格对应两组操作，即把输入线性映射成键和值，以及计算对齐分数并按权重汇总信息。

<a name='operations'></a>

#### 计算步骤

**键和值的线性变换**　对同一组输入 $X$ 作两次不同的线性变换。

- 键（Key）：$K=XW_k$。可学习的矩阵 $W_k$ 形状为 $D_x\times D_k$。键与查询的维数相同，便于计算匹配分数。
- 值（Value）：$V=XW_v$。矩阵 $W_v$ 形状为 $D_x\times D_v$。值向量与输出向量的维数相同。

这两层全连接变换让模型分别学习如何匹配和应该传递哪些信息。

**对齐（Alignment）**　注意力计算分为对齐和加权汇总两步。对齐函数可以很复杂，实践中常直接计算每个键与每个查询的点积。

向量的模较大时，点积可能很大，导致 softmax 后的权重过度集中。用维数平方根的倒数缩放分数，可以减轻这种影响。下式统一使用前面定义的键和值。令 $i$ 为键的位置，$j$ 为查询的位置。

$$
e_{i,j}=\frac{k_i^\top q_j}{\sqrt{D_k}},\qquad
a_{i,j}=\frac{\exp(e_{i,j})}{\sum_{r=1}^{N}\exp(e_{r,j})},\qquad
y_j=\sum_{i=1}^{N}a_{i,j}v_i.
$$

**先选定一个查询，再对所有键归一化。** 对固定的 $j$，把所有 $a_{i,j}$ 加起来等于 1。每个输出是值向量的加权平均。原稿直接使用 $x_i$ 的写法对应 $K=V=X$ 的特例。

| 排列 | 分数矩阵与形状 | softmax 沿哪一维 | 因果掩码（方阵） |
|---|---|---|---|
| 本节图示，键为行 | $KQ^\top/\sqrt{D_k}$，$N\times M$ | 每一列，沿行轴 | 严格下三角 |
| 常用代码，查询为行 | $QK^\top/\sqrt{D_k}$，$M\times N$ | 每一行，沿列轴 | 严格上三角 |

用第二种排列时，代码中 `A @ V` 的形状为 `(M, D_v)`。打开[实验 5](numpy-to-attention.zh-CN.ipynb)，将最后一个词元替换掉，观察前面两个位置的输出是否改变。

<a name='self'></a>

### 自注意力（Self-Attention）

如果查询也从同一组输入线性变换得到，即 $Q=XW_q$，其中 $W_q$ 的形状为 $D_x\times D_k$，整个注意力层只需要一组输入。这就是上图右侧的自注意力。

**置换等变性**　不加入位置信息或顺序掩码时，重新排列输入向量，输出也会按完全相同的方式重新排列。原文称其为置换不变性。严格来说，输出随输入同步重排叫作置换等变性。

<img src="assets/att/permutation.png" width="55%">

**位置编码**　仅有自注意力时，模型无法从向量在序列中的排列获知先后顺序。可以为每个位置附加编码。原文列出以下设计目标。

- 每个时间步有唯一编码。
- 任意相邻两个编码之间的距离相同。
- 编码函数可以推广到任意长度的序列。
- 同一位置每次都产生相同的编码。

满足这些要求的构造有很多。常见做法是使用不同频率的正弦和余弦函数。

$$
p_{t,2k}=\sin(t\,\omega_k),\quad
p_{t,2k+1}=\cos(t\,\omega_k),\quad
\omega_k=10000^{-2k/d}.
$$

这里假设 $d$ 为偶数，维度下标从 0 开始，$k=0,\ldots,d/2-1$。例如第一对维度的频率是 1。想理解它如何表示位置，可以先观察二进制计数时各位数字的变化。

<img src="assets/att/position-binary.png" width="50%">

二进制中不同数位上的 0 和 1 变化速度不同。类似地，不同频率的波形能表示不同尺度上的相对位置。下图把位置特征拼接到输入向量上，再送入自注意力模块。原始 Transformer 的做法是将同维的位置编码与输入嵌入相加。

<img src="assets/att/position.png" width="15%">

**通用注意力与自注意力的区别**　通用注意力允许查询和键值来自不同来源。自注意力的键、值、查询都是同一输入的线性投影。

<img src="assets/att/comparison.png" width="60%">

<a name='masked'></a>

#### 带掩码的自注意力

位置编码提供了顺序信息，但在自回归生成等任务中，还必须防止模型提前看到未来位置。按本节“行表示键、列表示查询”的约定，将对齐矩阵严格下三角的分数设为负无穷，softmax 后这些未来位置的权重就是零。若代码以查询为行，则屏蔽严格上三角。

<img src="assets/att/masked.png" width="30%">

<a name='multihead'></a>

#### 多头自注意力

可以并行使用多个自注意力头来增强模型的表达能力。为了控制总计算量，可以相应缩小每个头的键维度 $D_k$ 和值维度 $D_v$。不同头可以分别关注输入向量的不同方面。

<img src="assets/att/multihead.png" width="60%">

<a name='summary'></a>

### 总结

从图像描述中的信息瓶颈出发，我们引入注意力层，学习了键和值的投影、对齐与加权汇总。自注意力从同一输入产生查询、键和值。位置编码为模型提供顺序信息，因果掩码防止模型看到未来，多头机制让模型并行学习不同的关系。

<a name='resources'></a>

### 延伸阅读

- [Show, Attend and Tell](http://proceedings.mlr.press/v37/xuc15.pdf) 将视觉注意力用于生成图像描述。
- [Women also Snowboard](https://arxiv.org/pdf/1803.09797.pdf) 利用注意力分析图像描述模型中的性别偏差。
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/pdf/1409.0473.pdf) 将注意力用于机器翻译。
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762.pdf) 提出 Transformer，对视觉和自然语言处理产生了深远影响。

---

**读完自测**　用[实验 5](numpy-to-attention.zh-CN.ipynb)解释屏蔽哪一侧的三角区域。

上节 [循环神经网络](rnn.zh-CN.md)  ·  下节 [Transformer](transformers.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

---

**读完自测**　用[实验 5](numpy-to-attention.zh-CN.ipynb)解释屏蔽哪一侧的三角区域。

上节 [循环神经网络](rnn.zh-CN.md)  ·  下节 [Transformer](transformers.zh-CN.md)  ·  [目录](学习路线.zh-CN.md)

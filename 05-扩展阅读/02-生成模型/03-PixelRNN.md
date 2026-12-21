# PixelRNN 与像素级自回归

[英文原文](../../06-英文原版/pixelrnn.md) · [学习目录](../../00-学习入口/01-学习路线.md)

## 从语言模型迁移到图像

按行从左到右、从上到下为像素编号。四个像素的联合概率可以展开为

$$
p(x_1,x_2,x_3,x_4)=p(x_1)p(x_2\mid x_1)p(x_3\mid x_1,x_2)p(x_4\mid x_1,x_2,x_3).
$$

同一位置的 RGB 通道也可以继续按条件概率拆分。训练时输入整幅图像也要限制模型只看到已知部分。采样时从前向后生成。

**两种递归方式**　Row LSTM 按行传递状态，可以在一行内并行计算部分操作。Diagonal BiLSTM 将网格错位后沿对角线处理，两路结果要正确对齐才能避免读取未来像素。PixelCNN 则用掩码卷积限制感受野。

**自测**　预测第三个像素时，可以读取第一、第二个像素。若第四个像素变动影响了此时的输出，就出现了信息泄漏。这个测试和[实验 5](../../02-上机练习/02-从NumPy到注意力的六个实验.ipynb)相同。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

> 像素RNN QQ 维基百科中的相关条目: 克克克克克克格勒克克克克克勒克克克克勒斯克克克克克 克克克勒克勒克克克勒克格勒克克勒克克勒克勒斯克克勒克勒格勒克勒克勒克勒斯 (英语:PhelRNN)

PixelRNN
========

> 我们现在简要地概述一下PixelRNN.PixelRNNs属于一个被称作"完全可见的信仰网络"(FVBN)的有明确密度模型的家族. 我们可以用以下等式代表我们的模型: 其中左手侧$p(x)$代表整个图像的可能性$x$，而右手侧代表图像中每个像素的联想可能性.利用"链规则"，我们可以将这种可能性分解成一维分布的产物:尽可能增加训练数据的可能性， 我们获得我们的模型PixelRNN。

We now give a brief overview of PixelRNN. PixelRNNs belongs to a family
of explicit density models called **fully visible belief networks
(FVBN)**. We can represent our model with the following equation:
$$p(x) = p(x_1, x_2, \dots, x_n),$$ where the left hand side $p(x)$
represents the likelihood of an entire image $x$, and the right hand
side represents the joint likelihood of each pixel in the image. Using
the Chain Rule, we can decompose this likelihood into a product of
1-dimensional distributions:
$$p(x) = \prod_{i = 1}^n p(x_i \mid x_1, \dots, x_{i - 1}).$$ Maximizing
the likelihood of training data, we obtain our models PixelRNN.

> 导言

Introduction
============

> PixelRNN最早被引入于van der Oord等2016年，它使用RNN相似的结构，以像素一一地为模型，以最大化上述给出的可能性函数.生成模型制作中比较困难的任务之一是创建可牵引的模型，而PixelRN则寻求解决这个问题. 它通过可操作地在图像中为像素进行联合分布来进行这种制作，将像素铸成有条件分布的产品.要素化将联合模型问题转化为一个与序列相關的问题，即我们必须预测出考虑到所有先前生成的像素的下个像素. 因此，我们利用经常神经网络来完成这项任务，因为它们依次学习。同样的原理也适用在这里;更确切地说，我们从左上角生成图像像素，我们用一个 RNN(LSTM) 来模拟每个像素对前一个像素的依赖。

PixelRNN, first introduced in van der Oord et al. 2016, uses an RNN-like
structure, modeling the pixels one-by-one, to maximize the likelihood
function given above. One of the more difficult tasks in generative
modeling is to create a model that is tractable, and PixelRNN seeks to
address that. It does so by tractably modeling a joint distribution of
the pixels in the image, casting it as a product of conditional
distributions. The factorization turns the joint modeling problem into
one that relates to sequences, i.e., we have to predict the next pixel
given all the previously generated pixels. Thus, we use Recurrent Neural
Networks for this tasks as they learn sequentially. Those same
principles apply here; more precisely, we generate image pixels starting
from the top left corner, and we model each pixel’s dependency on
previous pixels using an RNN (LSTM).

<div class="fig figcenter fighighlight">
  <img src="../../assets/pixelrnn.png">
</div>

> 具体而言，PixelRN框架由十二个二维LSTM层组成，其中的进化被应用于数据的每个维. 这里有两种地层. 一是一行LSTM层，其中的分出分出分出分取分取出分取出分取分取分取出相分取出相分出相分取出.第二种类型是相相位分解(diagonal BiLSTM)层，其中相位分解被应用到图像的对角上. 此外，像素值被模拟为离散值，使用一个多鼻分布来实施，并有Softmax层. 这与之前的许多方法形成对比，这些方法将像素模型作为连续值。

Specifically, the PixelRNN framework is made up of twelve
two-dimensional LSTM layers, with convolutions applied to each dimension
of the data. There are two types of layers here. One is the Row LSTM
layer where the convolution is applied along each row. The second type
is the Diagonal BiLSTM layer where the convolution is applied to the
diagonals of the image. In addition, the pixel values are modeled as
discrete values using a multinomial distribution implemented with a
softmax layer. This is in contrast to many previous approaches, which
model pixels as continuous values.

> 型号 QQ

Model
=====

> PixelRN的取向如下.RNN 扫描每个像素， 逐行进行， 根据网络的上下文， 预测可能的像素值的有条件分布 。 如前所述，PixelRNN使用一二维的LSTM网络，开始在图像左上方进行扫描，并让其向右下走.LSTM 使用的原因之一是它能更好地捕捉到像素之间的一些较长范围的依赖性——这对于理解图像组成至关重要.之所以采用二维结构，是因为要确保信号在从左到右和从上到下的方向上传播良好。

The approach of the PixelRNN is as follows. The RNN scans the each
individual pixel, going row-wise, predicting the conditional
distribution over the possible pixel values given what context the
network has. As mentioned before, PixelRNN uses a two-dimensional LSTM
network which begins scanning at the top left of the image and makesits
way to the bottom right. One of the reasons an LSTM is used is that it
can better capture some longer range dependencies between pixels - this
is essential for understanding image composition. The reason a
two-dimensional structure is used is to ensure that the signals
propagate in the left-to-right and top-to-bottom directions well.\

> 网络的输入图像由像素值为$××1的1D向量代表. x××××××2×××××元，以一美元为单位的相片大小，其中$×××1，×××××等元代表从一行起的相片. 我们的目标是使用这些像素值来寻找每个图像的概率分布 $p(X)$ $ X$. 我们对这一概率的定义是:

The input image to the network is represented by a 1D vector of pixel
values $\{x_1,..., x_{n^2}\}$ for an $n$-by-$n$ sized image, where
$\{x_1,..., x_{n}\}$ represents the pixels from the first row. Our goal
is to use these pixel values to find a probability distribution $p(X)$
for each image $X$. We define this probability as:
$$p(x) = \prod_{i = 1}^{n^2} p(x_i \mid x_1, \dots, x_{i - 1}).$$

> 这是图像中所有像素的有条件分布的产物 - 对于像素 $x_i$， 我们有 $p( x_i )\mid x_1，\dots， x\_i - 1}$.反过来，这些有条件的分布每个由三个值决定，与图像中每个存在的颜色通道(红，绿和蓝)相接.换句话说:

This is the product of the conditional distributions across all the
pixels in the image - for pixel $x_i$, we have
$p(x_i \mid x_1, \dots, x_{i - 1})$. In turn, each of these conditional
distributions is determined by three values, associated with each of the
color channels present in the image (red, green and blue). In other
words:

$$p(x_i \mid x_1, \dots, x_{i - 1}) =  p(x_{i,R} \mid \textbf{x}_{<i}) \cdot p(x_{i,G} \mid \textbf{x}_{<i}, x_{i,R}) \cdot p(x_{i,B} \mid \textbf{x}_{<i}, x_{i,R}, x_{i,G}).$$

> 在下一节，我们将了解这些分布是如何在PixelRN提议的经常神经网络框架内计算和使用。

In the next section we will see how these distributions are calculated
and used within the Recurrent Neural Network framework proposed in
PixelRNN.

> 建筑 -- --

Architecture
------------

> 正如我们所看到的那样，“二维”LSTM有两个不同的组件，即Row LSTM和Diagonal BiLSTM。 图2说明了这两种LSTMs在应用到RGB图像时的每个操作方式。

As we have seen, there are two distinct components to the
“two-dimensional” LSTM, the Row LSTM and the Diagonal BiLSTM. Figure 2
illustrates how each of these two LSTMs operates, when applied to an RGB
image.

<div class="fig figcenter fighighlight">
  <img src="../../assets/Screen Shot 2021-06-15 at 9.41.08 AM.png">
</div>



**Row LSTM** is a unidirectional layer that processes the image row by
row from top to bottom computing features for a whole row at once using
a 1D convolution. As we can see in the image above, the Row LSTM
captures a triangle-shaped context for a given pixel. An LSTM layer has
an input-to-state component and a recurrent state-to-state component
that together determine the four gates inside the LSTM core. In the Row
LSTM, the input-to-state component is computed for the whole
two-dimensional input map with a one-dimensional convolution, row-wise.
The output of the convolution is a 4h × n × n tensor, where the first
dimension represents the four gate vectors for each position in the
input map (h here is the number of output feature maps). Below are the
computations for this state-to-state component, using the previous
hidden state ($h_{i-1}$) and previous cell state ($c_{i-1}$).
$$[o_i, f_i, i_i, g_i]  = \sigma(\textbf{K}^{ss} \circledast h_{i-1} + \textbf{K}^{is} \circledast  \textbf{x}_{i})$$
$$c_i  = f_i \odot c_{i-1} + i_i \odot g_i$$
$$h_i  = o_i \odot \tanh(c_{i})$$

> 这里，$\textbf{ x\i$ 是输入表示符的行，$\tex特bf{ K\s}$，$\textebf{ K\iis}$是内核重负，分别用于状态和输入状态。$g_i， o_i， f_i_ 美元和$_i_i$是内容、输出、忘却和输入的门。$\ sigma$代表激活函数(tanh 激活内容的功能)门，和西格莫德 其他的门。 ］

Here, $\textbf{x}_i$ is the row of the input representation and
$\textbf{K}^{ss}$, $\textbf{K}^{is}$ are the kernel weights for
state-to-state and input-to-state respectively. $g_i, o_i, f_i$ and
$i_i$ are the content, output, forget and input gates. $\sigma$
represents the activation function (tanh activation for the content
gate, and sigmoid for the rest of the gates).\



**Diagonal BiLSTM** The Diagonal BiLSTM is able to capture the entire
image context by scanning along both diagonals of the image, for each
direction of the LSTM. We first compute the input-to-state and
state-to-state components of the layer. For each of the directions, the
input-to-state component is simply a 1×1 convolution $K^{is}$,
generating a $4h × n × n$ tensor (Here again the dimension represents
the four gate vectors for each position in the input map where h is the
number of output feature maps). The state-to-state is calculated using
the $K^{ss}$ that has a kernel of size 2 × 1. This step takes the
previous hidden and cell states, combines the contribution of the
input-to-state component and produces the next hidden and cell states,
as explained in the equations for Row LSTM above. We repeat this process
for each of the two directions.

> 业绩 ______________________________

Performance
===========

> 最初介绍时，PixelRN模型的性能在计算机视觉空间中的一些最显著的数据集上进行了测试-ImageNet和CIFAR-10.在某些情况下，结果最先进。 在ImageNet数据集上，在32x32和64x64的图像尺寸上分别实现了3.86和3.63的NLL分. 在CIFAR-10上，它预示了NLL的分数为3.00，这是出道时最先进的。

When originally presented, the PixelRNN model’s performance was tested
on some of the most prominent datasets in the computer vision space -
ImageNet and CIFAR-10. The results in some cases were state-of-the-art.
On the ImageNet data set, achieved an NLL score of 3.86 and 3.63 on the
the 32x32 and 64x64 image sizes respectively. On CiFAR-10, it achievied
a NLL score of 3.00, which was state-of-the-art at the time of
publication.

> 参考文献 ______________________________

References
==========

> 1) CS231n讲座 第11回"Generative Modeling" 2回"像素"常年神经网络(Oord等) 2016

1) CS231n Lecture 11 'Generative Modeling'
2) Pixel Recurrent Neural Networks (Oord et. al.) 2016

</details>

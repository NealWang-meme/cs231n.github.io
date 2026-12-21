# 生成模型

[英文原文](generative-models.md) · [学习目录](学习路线.zh-CN.md)

## 用一个问题区分模型

给定一组图像，能否产生一个没见过、但仍符合数据分布的新样本？判别式分类器通常学习 $p(y\mid x)$。无条件生成建模关心的是数据分布 $p(x)$，或如何从它采样。

- **自回归**　对像素指定顺序，训练时预测下一个像素。可对照[字符级 RNN](rnn.zh-CN.md)理解为什么要限制可见范围。
- **自编码器**　编码后再重建输入。单纯降低重建误差，不能保证从任意噪声出发都能生成有意义的样本。
- **VAE**　学习潜变量的条件分布，通过重参数化把采样写成均值加标准差乘噪声。优化目标包括重建项和相对于先验的 KL 散度。
- **GAN**　判别器学习识别样本来源，生成器利用判别器反馈更新参数。生成时通常只需要生成器。

**检查理解**　用自己的话解释：从一个真实样本重建图像，与从随机潜变量生成图像分别需要哪些组件？

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

# Generative Modeling

> 通过生成模型，我们的目标是学习如何从同一分布的既定训练数据中产生出新的样本。具体来说，有两个主要目标:

With generative modeling, we aim to learn how to generate new samples from the same distribution of the given training data. Specifically, there are two major objectives: 



- Learn $p_{\text{model}}(x)$ that approximates true data distribution $p_{\text{data}}(x)$
- Sampling new $x$ from $p_{\text{model}}(x)$

> 前者的结构可以是学习一个特定的样本如何可能取自真实的数据分布;后者意味着模型应该能够产生出与训练样本相似但并不完全相同的新样本.判断模型是否已经了解训练数据分配的正确基本表现的一个方法是训练有素模型所生产出的新样本的质量。

The former can be structured as learning how likely a given sample is drawn from a true data distribution; the latter means the model should be able to produce new samples that are similar but not exactly the same as the training samples. One way to judge if the model has learned the correct underlying representation of the training data distribution is the quality of the new samples produced by the trained model. 

> 这些目标可被确定为密度估计问题。有两个不同的方法:

These objectives can be formulated as density estimation problems. There are two different approaches: 



- **Explicit density estimation**: explicitly define and solve for $p_{\text{model}}(x)$
- **Implicit density estimation**: learn model that can sample from $p_{\text{model}}(x)$ without explicitly define it 

> 明确的方法可能具有挑战性，因为一般很难从高维空间找到图像可能性函数的表达. 在唯一利益在于产生新样本的情况下，隐含的办法可能更为可取。 在这种情况下，我们不是找到密度函数的具体表达，而只是训练模型直接从数据分布中取出样本，而无需经过明确的模型制作过程。

The explicit approach can be challenging because it is generally difficult to find an expression for image likelihood function from a high dimensional space. The implicit approach may be preferable in situations that the only interest is to generate new samples. In this case, instead of finding the specific expression of the density function, we can simply training the model to directly sample from the data distribution without going through the process of explicit modeling. 

<img src="assets/generative-models/taxonomy.svg" width="946"></img>

> 生成模型被广泛用于各种计算机视觉任务. 例如，它们被用于超分辨率应用中，其中模型填充了低分辨率输入的细节并生成更高的分辨率图像. 它们也被用于色化，灰度图像被转换为色相。

Generative models are widely used in various computer vision tasks. For instance, they are used in super-resolution applications in which the model fills in the details of the low resolution inputs and generates higher resolution images. They are also used for colorization in which greyscale images get converted to color images. 

> 像素RNN和像素CNN

# PixelRNN and PixelCNN



PixelRNN and PixelCNN [[van den Oord et al., 2016]](https://arxiv.org/abs/1601.06759) are examples of a **fully visible belief network (FVBN)** in which data likelihood function $p(x)$ is explicitly modeled given image input $x$: 

\( p(x) = p(x_1, x_2, \cdots, x_n) \)

> 中，$x_1， x_2，\cdots$是图像中的每个像素。换句话说，图像的可能性(LHS)是图像中每个像素(RHS)的联想可能性. 然后我们用链式规则 将1-d分配的 连通可能性分解成产品:

where $x_1, x_2, \cdots$ are each pixel in the image. In other words, the likelihood of an image (LHS) is the joint likelihood of each pixel in the image (RHS). We then use chain rule to decompose the joint likelihood into product of 1-d distributions: 

\( \displaystyle p(x) = \prod_{i=1}^{n} p(x_i \mid x_1, \cdots, x_{i-1}) \)

> ，其中产品中每个分配都给出了所有前像素的美元像素值的概率.选择像素排序(即“先前”)可能会对训练和推论的计算效率产生影响。 下面是每个像素$x_i$(以红色表示)以所有先前生成的像素所剩有的和以上$x_i$为条件的排序例子(以蓝色表示):

where each distribution in the product gives the probability of $i$<sup>th</sup> pixel value given all previous pixels. Choice of pixel ordering (hence "previous") might have implications on computational efficiencies in training and inference. Following is an example of ordering in which each pixel $x_i$ (in red) is conditioned on all the previously generated pixels left and above of $x_i$ (in blue): 

<img src="assets/generative-models/ordering.svg" width="200"></img>

> 为了训练这一模式，我们可以尽量扩大训练数据确定的可能性。

To train the model, we could try to maximize the defined likelihood of the training data. 

> 像素RNN 维基月球在线解说- 维基月球链接: 维基月球上相关的原始文献: 维基月星系图

## PixelRNN



The problem with above naive approach is that the conditional distributions can be extremely complex. To mitigate the difficulty, the PixelRNN instead expresses conditional distribution of each pixel as sequence modeling problem. It uses RNNs (more specifically LSTMs) to model the joint likelihood function $p(x_i \mid x_1, \cdots, x_{i-1})$. The main idea is that we model the dependencies of one pixel on all previous pixels by the hidden state of an RNN. Then the process of feeding previous predicted pixel back to the network to get the next pixel allows us to sequentially generate all pixels of an image. 

<img src="assets/generative-models/pixelrnn.svg" width="622.02"></img>

> PixelRN模型的另一种作用是略为不同，它用相像素相位法定义了相位相位相相相相相相.这使得可以进行一定程度的平行化，这使得训练和生成速度略快.有了这个命令，生成过程从左上角开始，然后向下并右走，直到整个图像被产生。

Another thing that the PixelRNN model does slightly differently is that it defines pixel order diagonally. This allows some level of parallelization, which makes training and generation a bit faster. With this ordering, generation process starts from the top-left corner, and then makes its way down and right until the entire image is produced. 

<img src="assets/generative-models/diagonal.gif" width="200"></img>

> 像素CNN 维基百科中的相关条目: 相克星

## PixelCNN

> 由于即使这种对角定购的生成过程也基本是相继的，因此训练这种模型的费用也很高. 为了实现进一步的平行化，我们不但没有考虑所有以前的像素，反而只能在上下文区域模拟对像素的依赖. 这产生了PixelCNN模式，其中上下文区域由被遮掩的演化来定义.被蒙蔽的会演化的可接受场是围绕中央像素(darker blue square)的不完全的正方形. 这保证了每个像素只依赖于该地区已经生成的像素.论文显示，只要有足够多的被遮掩的分解层，有效的可接受场就与像素生成过程相同，它直接模型依赖于所有以前的像素(全部为蓝色平方形)，如像素RN模型。

Because the generation process even with this diagonal ordering is still largely sequential, it is expensive to train such model. To achieve further parallelization, instead of taking all previous pixels into consideration, we could instead only model dependencies on pixels in a context region. This gives rise to the PixelCNN model in which a context region is defined by a masked convolution. The receptive field of a masked convolution is an incomplete square around a central pixel (darker blue squares). This ensures that each pixel only depends on the already generated pixels in the region. The paper shows that with enough masked convolutional layers, the effective receptive field is the same as the pixel generation process that directly models dependencies on all previous pixels (all blue squares), like the PixelRNN model. 

<img src="assets/generative-models/pixelcnn.svg" width="508"></img>

> 由于上下文区域值从训练图像中可以得知，所以由于相位相位相位相相位相相位，PixelCNN在训练上的速度更快. 然而，由于这一过程本身是相继进行的，因此世代仍然缓慢。 例如，对于32美元/32美元图像，模型需要向前传递1024美元，以生成一个单一图像。

Because context region values are known from training images, PixelCNN is faster in training thanks to convolution parallelizations. However, generation is still slow as the process is inherently sequential. For instance, for a $32 \times 32$ image, the model needs to perform forward pass $1024$ times to generate a single image. 

<img src="assets/generative-models/pixelcnn_samples.png" width="700"></img>

> 从CIFAR-10和ImageNet上的生成样本中，我们看到这些模型能够在一定程度上捕捉到训练数据的分布，然而所生成的样本看起来不像是自然图像. 后来的模型如以流为主的深层生成模型，能够更好地平衡训练与生成效率，并产生出更好的质量图像。

From the generation samples on [``CIFAR-10``](https://www.cs.toronto.edu/~kriz/cifar.html) (left) and [``ImageNet``](https://www.image-net.org/) (right), we see these models are able to capture the distribution of training data to some extent, yet the generated samples do not look like natural images. Later models like flow based deep generative models are able to strike a better balance between training and generation efficiencies, and generate better quality images. 

> 简而言之，PixelRN和PixelCNN模型明确计算出概率，因此相对容易优化. 这些模型的主要缺点是相继生成的过程，这一过程耗费时间.为提高PixelCNN的性能，从建筑改造到训练技巧，一直有后续努力。

In summary, PixelRNN and PixelCNN models explicitly compute likelihood, and thus are relatively easy to optimize. The major drawback of these models is the sequential generation process which is time consuming. There have been follow-up efforts on improving PixelCNN performance, ranging from architecture changes to training tricks. 

> 变分自编码器

# Variational Autoencoder

> 我们引入了一个新的潜在可变元($z$)，使我们能够将数据可能性分解为与这一潜在可变元(US$)相关的有条件数据可能性的边缘分布:

We introduce a new latent variable $z$ that allows us to decompose the data likelihood as the marginal distribution of the conditional data likelihood with respect to this latent variable $z$: 

\( \displaystyle p_{\theta}(x) = \int p_{\theta}(z) \cdot p_{\theta}(x \mid z) ~dz \)

> 换句话说，一个图像的所有像素都是相互独立的，给定潜在的可变元$.这使得所有像素的同步生成成为可能. 然而，我们不能直接优化这种可能性表达。 相反，我们优化了这个表达式的下限， 来大致地描述我们想要实现的优化。

In other words, all pixels of an image are independent with each other given latent variable $z$. This makes simultaneous generation of all pixels possible. However, we cannot directly optimize this likelihood expression. Instead, we optimize a lower bound of this expression to approximate the optimization we'd like to perform. 

> 自动编码器

## Autoencoder

> 在高阶上，自定义编码器的目标是从无标签的训练数据中学习出下维特征的表示.自动编码器的"编码器"组件旨在将输入数据压缩为下维特性矢量$z$. 然后"解码器"组件解码出这个特性向量，并转换回原维空间中的数据。

On a high-level, the goal of an autoencoder is to learn a lower-dimensional feature representation from un-labeled training data. The "encoder" component of an autoencoder aims at compressing input data into a lower-dimensional feature vector $z$. Then the "decoder" component decodes this feature vector and converts it back to the data in the original dimensional space. 

<img src="assets/generative-models/autoencoder.svg" width="302"></img>

> 维度降低步骤的理念是，我们希望特征矢量的每个维度($z$)能够捕捉到数据变化的有意义的因素. 我们把特性向量输入到解码器网络中，并让它学会如何用一些预定义的像素-任意重建损失(L2是最常见的选择之一)来重建原始输入数据. 通过训练自动编码器模型，我们希望特性矢量美元最终编码数据可能变量的最基本信息。

The idea of the dimensionality reduction step is that we want every dimension of the feature vector $z$ captures meaningful factors of variation in data. We feed the feature vector into the decoder network and have it learn how to reconstruct the original input data with some pre-defined pixel-wise reconstruction loss (L2 is one of the most common choices). By training an autoencoder model, we hope feature vector $z$ eventually encodes the most essential information about possible variables of the data. 



Now the autoencoder gives a way to effectively represent the underlying structure of the data distribution, which is one of the objectives of generative modeling. However, since do not know the entire latent space that $z$ is in (not every latent feature in the latent space can be decoded into a meaningful image), we are unable to arbitrarily generate new images from an autoencoder. 

> 变分自编码器

## Variational Autoencoder



To be able to sample from the latent space, we take a probabilistic approach to autoencoder models. Assume training data $\big\{x^{(i)}\big\}_{i=1}^{N}$ is generated from the distribution of unobserved latent representation $z$. So $x$ follows the conditional distribution given $z$; that is, $p_{\theta^{\ast}}(x \mid z^{(i)})$. And $z^{(i)}$ follows the prior distribution $p_{\theta^{\ast}}(z)$. In other words, we assume each image $x$ is generated by first sampling a new $z$ that has a slight different factors of variation and then sampling the image conditionally on that chosen variable $z$. 

<img src="assets/generative-models/vae_assumptions.svg" width="536"></img>



With variational autoencoder [[Kingma and Welling, 2014]](https://arxiv.org/abs/1312.6114), we would like to estimate true parameters $\theta^{\ast}$ of both the prior and conditional distributions of the training data. We choose prior $p_{\theta}(z)$ to be a simple distribution (e.g. a diagonal/isotropic Gaussian distribution), and use a neural network, denoted as **decoder** network, to decode a latent sample from prior $pp_{\theta}(z)$ to a conditional distribution of the image $p_{\theta}(x \mid z)$. We have the data likelihood: 

> \ (\ 播放风格 p\\ sethata} (x) =\int p\ sethata}(z)\ cdot p\\ setha} (x\ mid z) ~ dz\ )

\(\displaystyle p_{\theta}(x) = \int p_{\theta}(z) \cdot p_{\theta}(x \mid z) ~dz \)

> 我们注意到，为了训练模型，我们需要计算一个组件，它涉及计算每可能支付一美元($p (x)\mid z)美元。 因此，直接优化可能性表达方式是不可磨灭的。 我们可以使用蒙特卡洛估计技术，但由于密度函数的高度维度性，因此会产生很大差异。 如果我们用贝叶规则来观察后发:

We note that to train the model, we need to compute the integral which involves computing $p(x \mid z)$ for every possible $z$. Hence it is intractably to directly optimize the likelihood expression. We could use Monte Carlo estimation technique but there will incur high variance because of the high dimensionality nature of the density function. If we look at the posterior distribution using the Baye's rule: 

\( p_{\theta}(z \mid x) = \dfrac{p_{\theta}(x \mid z) \cdot p_{\theta}(z)}{p_{\theta}(x)} \)



we see it is still intractable to compute because $p_{\theta}(x)$ shows up in the denominator. 



To make it tractable, we instead learn another distribution $q_{\phi}(z \mid x)$ that approximates the true posterior distribution $p_{\theta}(z \mid x)$. We denote this approximate distribution as probabilistic **encoder** because given an input image, it produces a distribution over the possible values of latent feature vector $z$ from which the image could have been sampled from. This approximate posterior distribution $q_{\phi}(z \mid x)$ allows us to derive a lower bound on the data likelihood. We then can optimize the tractable lower bound instead. The goal of the variational inference is to approximate the unknown posterior distribution $p_{\theta}(z \mid x)$ from only the observed data. 

> 下行可移动的下行

### Tractable Lower Bound

> 为了获得可拉动下限，我们从一个观察到的例子的对数可能性开始:

To derive the tractable lower bound, we start from the log likelihood of an observed example: 



\( \begin{aligned}
  \log p_{\theta}(x^{(i)}) &= \mathbb{E}_{z \sim q_{\phi}(z \mid x^{(i)})} \Big[\log p_{\theta}(x^{(i)})\Big] \quad \cdots \small\mathsf{(1)} \\
  &= \mathbb{E}_{z} \bigg[\log \frac{p_{\theta}(x^{(i)} \mid z) \cdot p_{\theta}(z)}{p_{\theta}(z \mid x^{(i)})}\bigg] \quad \cdots \small\mathsf{(2)} \\
  &= \mathbb{E}_{z} \bigg[\log \bigg(\frac{p_{\theta}(x^{(i)} \mid z) \cdot p_{\theta}(z)}{p_{\theta}(z \mid x^{(i)})} \cdot \frac{q_{\phi}(z \mid x^{(i)})}{q_{\phi}(z \mid x^{(i)})}\bigg)\bigg] \quad \cdots \small\mathsf{(3)} \\
  &= \mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big] - \mathbb{E}_{z} \bigg[\log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z)}\bigg] + \mathbb{E}_{z} \bigg[\log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z \mid x^{(i)})}\bigg] \quad \cdots \small\mathsf{(4)} \\
  &= \mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big] - D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z)\Big) + D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z \mid x^{(i)})\Big) \quad \cdots \small\mathsf{(5)}
\end{aligned} \)



- Step $\mathrm{(1)}$: the true data distribution is independent of the estimated posterior $q_{\phi}(z \mid x^{(i)})$; moreover, since $q_{\phi}(z \mid x^{(i)})$ is represented by a neural network, we are able to sample from distribution $q_{\phi}$. 

> - 步骤$\ mathrm{(2)}$: 按贝伊人的规则:

- Step $\mathrm{(2)}$: by the Baye's rule: 



\( \begin{aligned}
  & p_{\theta}(z \mid x) = \dfrac{p_{\theta}(x \mid z) \cdot p_{\theta}(z)}{p_{\theta}(x)} \\
  \Longrightarrow \quad & p_{\theta}(x) = \dfrac{p_{\theta}(x \mid z) \cdot p_{\theta}(z)}{p_{\theta}(z \mid x)}
\end{aligned} \)

> - 步骤 $\ mathrm{(3)} $: 将表达式乘以 1 =\dfrac{q}\\\\\\%\\\\\(一)} (z\\\\\ (一)}$

- Step $\mathrm{(3)}$: multiplying the expression by $1 = \dfrac{q_{\phi}(z \mid x^{(i)})}{q_{\phi}(z \mid x^{(i)})}$

> - 步骤 $\ mathrm{(4)} $: 通过对数属性和期望的线性:

- Step $\mathrm{(4)}$: by logarithm properties as well as linearity of expectation: 



\( \begin{aligned}
  &~ \mathbb{E}_{z} \bigg[\log \bigg(\frac{p_{\theta}(x^{(i)} \mid z) \cdot p_{\theta}(z)}{p_{\theta}(z \mid x^{(i)})} \cdot \frac{q_{\phi}(z \mid x^{(i)})}{q_{\phi}(z \mid x^{(i)})}\bigg)\bigg] \\
  =&~ \mathbb{E}_{z} \bigg[\log \bigg(p_{\theta}(x^{(i)} \mid z) \cdot \frac{p_{\theta}(z)}{q_{\phi}(z \mid x^{(i)})} \cdot \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z \mid x^{(i)})}\bigg)\bigg] \\
  =&~ \mathbb{E}_{z} \bigg[\log p_{\theta}(x^{(i)} \mid z) + \log \frac{p_{\theta}(z)}{q_{\phi}(z \mid x^{(i)})} + \log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z \mid x^{(i)})}\bigg] \\
  =&~ \mathbb{E}_{z} \bigg[\log p_{\theta}(x^{(i)} \mid z) - \log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z)} + \log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z \mid x^{(i)})}\bigg] \\
  =&~ \mathbb{E}_{z} \bigg[\log p_{\theta}(x^{(i)} \mid z)\bigg] - \mathbb{E}_{z}\bigg[\log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z)}\bigg] + \mathbb{E}_{z}\bigg[\log \frac{q_{\phi}(z \mid x^{(i)})}{p_{\theta}(z \mid x^{(i)})}\bigg] \\
\end{aligned} \)



- Step $\mathrm{(5)}$: by definition of the [Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). The KL divergence gives a measure of the “distance” between two distributions. 



We see the first term $\mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big]$ involves $p_{\theta}(x^{(i)} \mid z)$ that is given by the decoder network. With some tricks, this term can be estimated through sampling. 

> 第二个术语是KL的相近后相和前相相(高斯分布)相去甚远.假设大致后后后后后后方呈高斯式并有对角共变矩阵，那么KL相差就有一个分析闭合形式溶液。

The second term is the KL divergence between the approximate posterior and the prior (a Gaussian distribution). Assuming the approximate posterior posterior takes on a Gaussian form with diagonal covariance matrix, the KL divergence then has an analytical closed form solution. 

> 第三个术语是KL在相近后与相近后相去甚远. 尽管我们计算机很难理解，但通过KL差异的非否定性，我们知道这个术语并非否定的。

The third term is the KL divergence between between the approximate posterior and the true posterior. Even though we it is intractable to computer, by non-negativity of KL divergence, we know this term is non-negative. 

> 因此，我们获得可携带的较低范围的数据对数可能性:

Therefore we obtain the tractable lower bound of log likelihood of the data: 



\( \log p_{\theta}(x^{(i)}) = \underbrace{\mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big] - D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z)\Big)}_{\mathcal{L}(x^{(i)}; \theta, \phi)} + \underbrace{D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z \mid x^{(i)})\Big)}_{\geqslant 0} \)



We note that $\mathcal{L}(x^{(i)}; \theta, \phi)$, as known as the **evidence lower bound (ELBO)**, is differentiable, hence we can apply gradient descent methods to optimize the lower bound. 



The lower bound can also be interpreted as encoder component $D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z)\Big)$ that seeks to approximate posterior distribution close to prior; and decoder component $\mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big]$ that concerns with reconstructing the original input data. 

> 训练

### Training

<img src="assets/generative-models/vae_training.svg" width="702"></img>



For a given input, we first use the encoder network to to generate the mean $\mu_{z \mid x}$ and variance $\Sigma_{z \mid x}$ of the approximate posterior Gaussian distribution. Notice that here $\Sigma_{z \mid x}$ is represented by a vector instead of a matrix because the approximate posterior is assumed to have a diagonal covariance matrix. Then we can compute the gradient of the KL divergence term $D_{\mathrm{KL}} \Big(q_{\phi}(z \mid x^{(i)}) \parallel p_{\theta}(z)\Big)$ as it has an analytical solution. 



Next we compute the gradient of the expectation term $\mathbb{E}_{z} \Big[\log p_{\theta}(x^{(i)} \mid z) \Big]$. Since $p_{\theta}(x^{(i)} \mid z)$ is represented by the decoder network, we need to sample $z$ from the approximate posterior $\mathcal{N}(\mu_{z \mid x}, \Sigma_{z \mid x})$. However, since $z$ is not part of the computation graph, we won't be able to find the gradient of the expression that entails the sampling process. To solve this problem, we perform **reparameterization**. Specifically, we take advantage of the Gaussian distribution assumption, and sample $\varepsilon \sim \mathcal{N}(0, I)$. Then we represent $z$ as $z = \mu_{z \mid x} + \varepsilon \Sigma_{z \mid x}$. This way $z$ has the same Gaussian distribution as before; moreover, since $\varepsilon$ is seen as an input to the computation graph, and both $\mu_{z \mid x}$ and $\Sigma_{z \mid x}$ are part of the computation graph, the sampling process now becomes differentiable. 



Lastly, we use the decoder network to produce the pixel-wise conditional distribution $p_{\theta}(x \mid z)$. We are now able to perform the maximum likelihood of the original input. In practice, L2 distance between the predicted image and the actual input image is commonly used. 

> 每一小批输入数据，我们都会计算出前传，然后进行后传。

For every minibatch of input data, we compute the forward pass and then perform the back-propagation. 

> 推论

### Inference

<img src="assets/generative-models/vae_inference.svg" width="647"></img>



We take a sample $z$ from the prior distribution $p_{\theta}(z)$ (e.g. a Gaussian distribution), then feed the sample into the trained decoder network to obtain the conditional distributions $p_{\theta}(x \mid z)$. Lastly we sample a new image from the conditional distribution. 

> 生成样本

### Generated Samples

> 由于我们假定先对角对角对角对面美元，潜在变量的成分是独立的。 这意味着可解释的可变因素的不同维度为$z$。

Since we assumed diagonal prior for $z$, components of latent variable are independent of each other. This means different dimensions of $z$ encode interpretable factors of variation. 

<img src="assets/generative-models/vae_interpretations_mnist.png" height="320"></img>



After training the model using a $2$-dimensional latent variable $z$ on [``MNIST``](https://yann.lecun.com/exdb/mnist/), we discover that varying the samples of $z$ would induce interpretable variations in the image space. For instance, one possible interpretation would be that $z_1$ morphs digit ``6`` to ``9`` through ``7``, and $z_2$ is related to the orientation of digits. 

<img src="assets/generative-models/vae_interpretations_face.png" height="320"></img>

> 同样，我们发现，在对模型进行头部数据组合训练后，潜在可变元的维度是可以解释的。 例如，它看起来是$z_1美元 的编码度微笑，$z_2美元编码头部呈现方向。

Similarly, we also find that dimensions of latent variable $z$ can be interpretable after training the model on head pose dataset. For instance, it appears $z_1$ encodes degree of smile and $z_2$ encodes head pose orientation. 

<img src="assets/generative-models/vae_samples.png" width="750"></img>

> 从CIFAR-10上的上一代样本和被标记为面相图像(正)，我们看到新生成的图像与原始图像相似. 然而，这些生成的图像仍然模糊不清，生成出高质量的图像是研究的一个活性领域。

From above generation samples on [``CIFAR-10``](https://www.cs.toronto.edu/~kriz/cifar.html) (left) and labeled face images (right), we see newly generated images are similar to the original ones. However, these generated images are still blurry and generating high quality images is an active area for research. 

> 遗传性横向网络(GANs)

# Generative Adversarial Networks (GANs)



We would like to train a model to directly generate high quality samples without modeling any explicit density function $p(x)$. With GAN [[Goodfellow et al., 2014]](https://arxiv.org/abs/1406.2661), our goal is to train a **generator network** to learn transformation from a simple distribution (e.g. random noise) that we can easily sample from to the high-dimensional training distribution followed by the data. The challenge is that because we do not model any data distribution, we don't have the mapping between random sample $z$ to a training image $x$. This means we cannot directly train the model with supervised reconstruction loss. 

> 为了克服这一挑战，我们认识到一个总的目标，即从潜在空间美元所产生的所有图像都应表现出“真实性”。换句话说，所有生成的图像都应该看起来像属于原始的训练数据. 为了将这一总目标发展成学习目标，我们引入了另一个判别器网络，以了解某一图像是否来自训练数据分配。具体地说，判别器网络执行一个分为两等的分类任务，其中输入图像输入网络，并有一个标签，表明输入图像是来自训练数据分发还是由生成的网络生成。

To overcome this challenge, we recognize the general objective that all the images generated from the latent space of $z$ should exhibit "realness". In other words, all the generated images should look like they belong to the original training data. To formulate this general objective into a learning objective, we introduce another **discriminator network** that learns to identify whether an image is from the training data distribution or not. Specifically, the discriminator network performs a two-class classification task in which an input image feeds into the network and a label indicating if the input image is from the training data distribution or is produced by the generated network. 

> 然后，我们可以利用歧义网络的输出来计算梯度，并进行回向向生成器网络的传播，以逐步改进图像生成过程.加班，从判别器那里学习信号会告知生成者如何生产出更"现实"的样本. 同样，随着生成器生成的图像越来越接近真正的训练数据，判别器调整其决定界限，以更好地适应训练数据的分布。判别器在没有明确定义的情况下有效地学习模拟数据分布。

We then can use the output from the discriminator network to compute gradient and perform back-propagation to the generator network to gradually improve the image generation process. Overtime, learning signal from the discriminator will inform the generator on how to produce more "realistic" samples. Similarly, as generated images from the generator become more and more close to the real training data, the discriminator adapt its decision boundary to fit the training data distribution better. The discriminator effectively learns to model the data distribution without explicitly defining it. 

<img src="assets/generative-models/gan.svg" width="553"></img>

> 简而言之:

In summary: 

> - 判别器网络:尝试区分真实和假图像 - 生成者网络:尝试通过生成真实图像来愚弄判别器

- **discriminator network**: try to distinguish between real and fake images
- **generator network**: try to fool the discriminator by generating real-looking images

> 训练加纳语

## Training GANs

> 训练GAN可以被制定为双打对手游戏的微型优化.假设判别器以美元(0，1美元)输出出真实图像的可能性，客观功能如下:

Training GAN can be formulated as the minimax optimization of a two-player adversarial game. Assume that the discriminator outputs likelihood in $(0,1)$ of real image, the objective function is the following: 



\( \displaystyle \min_{\theta_g} \max_{\theta_d} \Big\{\mathbb{E}_{x \sim p_{\mathrm{data}}}\big[\log \underbrace{D_{\theta_d}(x)}_{\mathsf{(1)}}\big] + \mathbb{E}_{z \sim p(z)}\big[\log\big(1 - \underbrace{D_{\theta_d}(G_{\theta_g}(z))\big)}_{\mathsf{(2)}}\big]\Big\} \)


> - $\ mathsf{(1)} $: $\\theta_d} (x) $是真实数据 $\ x - $\ massf{(2)} $: USD\thetha_d} (G\theta_g}(z)\ big) $是生成的假数据 $G(z) $的 歧义输出 (分)

- $\mathsf{(1)}$: $D_{\theta_d}(x)$ is the discriminator output (score) for real data $x$
- $\mathsf{(2)}$: $D_{\theta_d}(G_{\theta_g}(z))\big)$ is the discriminator output (score) for generated fake data $G(z)$

> 内至相取是相取相取相取相相取相取相.判别器的目标是找到最大数额的$\theta_g$，这样，实际数据$(x)$接近$(实际)$(1美元)而产生的假数据$(G(z)$(假)$(0美元)。

The inner maximization is the discriminator objective. The discriminator aims to find maximizer $\theta_g$ such that real data $D(x)$ is close to $1$ (real) while generated fake data $D(G(z))$ is close to $0$ (fake). 

> 外在最小化是生成目标.生成器旨在找到最小化的$\theta_g$，这样生成的假数据$D(G(z)$)接近$1美元(正值). 这意味着生成者试图欺骗判别器，以为生成的假数据$D(G(z)$)是真实的。

The outer minimization is the generator objective. The generator aims to find minimizer $\theta_g$ such that generated fake data $D(G(z))$ is close to $1$ (real). This means the generator seeks to fool discriminator into thinking that generated fake data $D(G(z))$ is real. 

> 自然，我们可以在最大化和最小化之间取而代之，通过对判别器进行梯度提升:

Naively, we could alternate between maximization and minimization by performing **gradient ascent on discriminator**: 

\( \displaystyle \max_{\theta_d} \Big\{\mathbb{E}_{x \sim p_{\mathrm{data}}}\big[\log D_{\theta_d}(x)\big] + \mathbb{E}_{z \sim p(z)}\big[\log \big(1 - D_{\theta_d}(G_{\theta_g}(z))\big)\big]\Big\} \)

> 和生成器上梯度下降:

and **gradient descent on generator**: 



\( \displaystyle \min_{\theta_g} \Big\{\mathbb{E}_{z \sim p(z)}\big[\log \big(1 - D_{\theta_d}(G_{\theta_g}(z))\big)\big]\Big\} \)



However, we note that when a sample is likely fake—hence $D(G(z))$ is small, expression $\log \big(1 - D_{\theta_d}(G_{\theta_g}(z))\big)$ in the generator objective function has small derivative with respect to $D(G(z))$. This means in the beginning of the training, the gradient of the generator objective function is small; that is updates to parameters $\theta_g$ are small. Conversely, the updates are large (strong gradient signal) when samples are already realistic ($D(G(z))$ is large). This creates an unfavorable situation as ideally we would hope the generator is able to learn fast when the discriminator outsmarts the generator. 

<img src="assets/generative-models/gan_training.svg" width="498"></img>

> 为了纠正这一问题，我们现在尽可能扩大判别器的错误可能性，而不是尽量降低其正确性的可能性:

To remedy this problem, we now maximize likelihood of the discriminator being wrong, as opposed to minimizing the likelihood of it being correct: 

> \ (\ 显示样式\ max\theta_ g}\ GBXMathbb{ EXX\ sim p(z) {相相相相相相同相相相相相通相相相相相接相相相相相近相相相相相合相相相相相取相相相相相去相相相相相分相相相相相可相相相相相并相相相相相克相相相相相为相相相相相 相相相相相好相相相相相交相相相相相(相相相相相干相相相相相出相相相相相正相相相相相等相相相相相异相相相相相. 相相相相取取相相

\( \displaystyle \max{\theta_g} \Big\{\mathbb{E}_{z \sim p(z)}\big[\log D_{\theta_d}\big(G_{\theta_g}(z)\big)\big]\Big\} \)

> 目标保持不变，但对于不切实际的样本(判别器认为)，会给生成者发出更高的梯度信号，从而改进训练工作。

The objective remains unchanged, yet there will be higher gradient signal to the generator for unrealistic samples (in the eyes of the discriminator), which improves training performance. 



> **for** number of training iterations **do**:  
> &nbsp;&nbsp; **for** $k$ steps **do**:  
> &nbsp;&nbsp;&nbsp;&nbsp; - Sample minibatch of $m$ noise samples $\{z^{(1)}, \cdots, z^{(m)}\}$ from noise prior $p(z)$  
> &nbsp;&nbsp;&nbsp;&nbsp; - Sample minibatch of $m$ samples $\{x^{(1)}, \cdots, x^{(m)}\}$ from data generating distribution $p_{\mathrm{data}}(x)$  
> &nbsp;&nbsp;&nbsp;&nbsp; - Update the discriminator by ascending its stochastic gradient: 



> \( \displaystyle \nabla_{\theta_d} \frac{1}{m} \sum_{i=1}^{m} \Big[\log D_{\theta_d}(x^{(i)}) + \log \big(1 - D_{\theta_d}(G_{\theta_g}(z^{(i)}))\big)\Big] \)  
> &nbsp;&nbsp; **end for**  
> &nbsp;&nbsp; - Sample minibatch of $m$ samples $\{x^{(1)}, \cdots, x^{(m)}\}$ from data generating distribution $p_{\mathrm{data}}(x)$  
> &nbsp;&nbsp; - Update the generator by ascending its stochastic gradient of the improved objective: 



> \( \displaystyle \nabla_{\theta_g} \frac{1}{m} \sum_{i=1}^{m} \log D_{\theta_d}(G_{\theta_g}(z^{(i)})) \)   
> **end for**  



Here $k \geqslant 1$ is the hyper-parameter and there is not best rule as to the value of $k$. In general, GANs are difficult to train, and followup work like Wasserstein GAN [[Arjovsky et al., 2017]](https://arxiv.org/abs/1701.07875) and BEGAN [[Berthelot et al., 2017]](https://arxiv.org/abs/1703.10717) sets out to achieve better training stability. 

> 推论

## Inference

> 经过训练后，我们利用生成器网络生成图像.具体地说，我们首先从噪音中提取美元样本，先取出美元p(z)美元;然后将所提取美元样本输入生成器网络。网络的输出给我们一个类似于训练图像的图像。

After training, we use the generator network to generate images. Specifically, we first draw a sample $z$ from noise prior $p(z)$; then we feed the sampled $z$ into the generator network. The output from the network gives us an image that is similar to the training images. 

> 生成样本

## Generated Samples

<img src="assets/generative-models/gan_samples.png" width="900"></img>



From the generated samples, we see GAN can generate high quality samples, indicating the model does not simply memorize exact images from the training data. Training sets from left to right: [``MNIST``](https://yann.lecun.com/exdb/mnist/), ``Toronto Face Dataset (TFD)``, [``CIFAR-10``](https://www.cs.toronto.edu/~kriz/cifar.html). The highlighted columns show the nearest training example of the neighboring generated sample. 



There have been numerous followup studies on improving sample quality, training stability, and other aspects of GANs. The ICLR 2016 paper [[Radford et al., 2015]](https://arxiv.org/abs/1511.06434) proposed deep convolutional networks and other architecture features (deep convolutional generative adversarial networks, or DCGANs) to achieve better image quality and training stability: 

> 将任何集合层替换为分层相接相接相接相通相通相通相接相通相接相接相相通相通相相通相通互通相通相通互相通相通相连接相通相通相交相通相通相合相通相通相互通相通相接互通相通相相接相通相连接相接相通相相通互通相接相通互通相连接相通互通相相通相连接相连接相通相连接相相通相通的相通相通相机相通相通相集相通相通相密相通相通相串相通相通相( 歧相通相通相联相通相通相隔相通相通相 相通相通相切使用LeakyReLU激活器 在所有层次上使用

- Replace any pooling layers with strided convolutions (discriminator) and fractional-strided convolutions (generator).
- Use batchnorm in both the generator and the discriminator.
- Remove fully connected hidden layers for deeper architectures.
- Use ReLU activation in generator for all layers except for the output, which uses Tanh.
- Use LeakyReLU activation in the discriminator for all layers.

<img src="assets/generative-models/dcgan_examples.png" width="621"></img>

> DCGANs制作的样本，训练了LSUN训练实例。

Generated samples from DCGANs trained on [``LSUN``](https://www.yf.io/p/lsun) bedrooms dataset show promising improvements as the model can produce high resolution and high quality images without memorizing (overfitting) training examples. 

> 与VAE类似，我们也能够在潜入空间中找到结构，并有意义地将潜入空间中的随机点相插. 这意味着我们沿着多相体的任何方向观察到图像代的平滑语义变化，这表明模型已经学会了相关的表达(而不是被记起)。

Similar to VAE, we are also able to find structures in the latent space and meaningfully interpolate random points in the latent space. This means we observe smooth semantic changes to the image generations along any direction of the manifold, which suggests that model has learned relevant  representations (as opposed to memorization). 

<img src="assets/generative-models/dcgan_transitions.png" width="621"></img>

> 上图显示，在潜在空间中一系列9美元随机点之间的平稳过渡。插图中的每个图像都合理看起来像卧室. 例如，在6美元一行产生的样品显示，从没有窗户的房间过渡到有大窗户的房间;在10美元一行，一个类似电视的物体会变成窗户。

The above figure shows smooth transitions between a series of $9$ random points in the latent space. Every image in the interpolation reasonably looks like a bedroom. For instance, generated samples in the $6$<sup>th</sup> row exhibit transition from a room without a window to a room with a large window; in the $10$<sup>th</sup>, an TV-alike object morphs into a window. 

> 此外，我们还可以在潜在空间对美元矢量进行算术。平均三个不同视觉概念的样本的美元矢量，我们看到了一致而稳定的世代，这些世代都完全服从了算术。

Additionally, we can also perform arithmetic on $z$ vectors in the latent space. By averaging the $z$ vector for three exemplary generated samples of different visual concepts, we see consistent and stable generations that semantically obeyed the arithmetic. 

<img src="assets/generative-models/dcgan_interpretations_latent_1.png" width="649"></img>

<img src="assets/generative-models/dcgan_interpretations_latent_2.png" width="649"></img>



Arithmetic is performed on the mean vectors and the resulting vector feeds into the generator to produce the center sample on the right hand side. The remaining samples around the center are produced by adding uniform noise in $[-0.25, 0.25]$ to the vector. 

<img src="assets/generative-models/dcgan_interpretations_image_1.png" width="399"></img>

<img src="assets/generative-models/dcgan_interpretations_image_2.png" width="399"></img>

> 我们注意到，在图像空间中，同样的算术按像素进行，其行为并不相似，因为由于错配，它只会产生噪音重叠。 因此，模型和相关矢量算术所学出的潜在表示可能使复杂图像分布的有条件基因过程形成紧凑的模型。

We note that same arithmetic performed pixel-wise in the image space does not behave similarly, as it
only yields in noise overlap due to misalignment. Therefore latent representations learned by the model and associated vector arithmetic have the potential to compactly model conditional generative process of complex image distributions.

> 其他备选案文

## Other Variants



- new loss function (LSGAN): [Mao et al., Least Squares Generative Adversarial Networks, 2016](https://arxiv.org/abs/1611.04076)
- new training methods: 
    - Wasserstein GAN: [Arjovsky et al., Wasserstein GAN, 2017](https://arxiv.org/abs/1701.07875)
    - Improved Wasserstein GAN: [Gulrajani et al., Improved Training of Wasserstein GANs, 2017](https://arxiv.org/abs/1704.00028)
    - Progressive GAN: [Karras et al., Progressive Growing of GANs for Improved Quality, Stability, and Variation, 2017](https://arxiv.org/abs/1710.10196)
- source-to-target domain transfer (CycleGAN): [Zhu et al., Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks, 2017](https://arxiv.org/abs/1703.10593)
- text-to-image synthesis: [Reed et al., Generative Adversarial Text to Image Synthesis, 2016](https://arxiv.org/abs/1605.05396)
- image-to-image translation (Pix2pix): [Isola et al., Image-to-Image Translation with Conditional Adversarial Networks, 2016](https://arxiv.org/abs/1611.07004)
- high-resolution and high-quality generations (BigGAN): [Brock et al., Large Scale GAN Training for High Fidelity Natural Image Synthesis, 2018](https://arxiv.org/abs/1809.11096)
- scene graphs to GANs: [Johnson et al., Image Generation from Scene Graphs, 2018](https://arxiv.org/abs/1804.01622)
- benchmark for generative models: [Zhou, Gordon, Krishna et al., HYPE: Human eYe Perceptual Evaluations, 2019](https://arxiv.org/abs/1904.01121)
- many more: ["the GAN zoo"](https://github.com/hindupuravinash/the-gan-zoo)

</details>

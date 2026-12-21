# 生成式建模

[英文原文](generative-modeling.md) · [学习目录](学习路线.zh-CN.md)

## 三条建模路线

| 方法 | 模型学什么 | 生成与训练的取舍 |
|---|---|---|
| PixelRNN / PixelCNN | 把联合概率分解为条件概率的乘积。 | 能计算显式似然。逐像素采样通常较慢。 |
| 变分自编码器（VAE） | 编码器给出近似后验，解码器从潜变量重建样本。 | 可以从先验采样，训练时在重建与正则项间权衡。 |
| 生成对抗网络（GAN） | 生成器产生样本，判别器学习区分真实和生成的样本。 | 无须显式计算数据似然，但两者的训练可能不平衡。 |

**如何评价**　看清晰度的同时也要看多样性。若模型不断生成同一类逼真的样本，就可能发生模式坍塌。查看训练集近邻能帮助检查是否在复制样本，但不能仅靠几张示例下结论。

**选读顺序**　先看 PixelCNN 的掩码，再比较 VAE 和 GAN。最后看 DCGAN、CycleGAN、StyleGAN 如何分别利用卷积、循环一致性和分层风格控制。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

Table of Contents
- [Motivation and Overview](#motivation-and-overview)
- [Pixel RNN/CNN](#pixel-rnncnn)
    - [Explicit density model](#explicit-density-model)
    - [Pixel RNN](#pixel-rnn)
    - [Pixel CNN](#pixel-cnn)
- [Variational Autoencoder](#variational-autoencoder)
    - [Overview of Variational Autoencoder](#overview-of-variational-autoencoder)
    - [Autoencoders v.s. Variational Autoencoders](#autoencoders-vs-variational-autoencoders)
    - [VAE Mathematical Explanation](#vae-mathematical-explanation)
    - [VAE training process](#vae-training-process)
- [Generative Adversarial Networks](#generative-adversarial-networks)
    - [Overview of Generative Adversarial Networks](#overview-of-generative-adversarial-networks) 
    - [Generative Adversarial Nets - 2014 original version](#generative-adversarial-nets---2014-original-version)
        - [Discriminator network](#discriminator-network)
        - [Generator network](#generator-network)
    - [GAN Mathematical explanation](#gan-mathematical-explanation)
    - [Evaluation](#evaluation)
        - [Inception Scores](#inception-scores)
        - [Nearest Neighbours](#nearest-neighbours)
        - [HYPE - Human eye perceptual Evaluation](#hype---human-eye-perceptual-evaluation)
    - [Challenges](#challenges)
        - [Optimization](#optimization)
        - [Mode Collapse](#mode-collapse)
    - [Case Studies](#case-studies)
        - [DCGAN](#dcgan)
        - [CycleGAN](#cyclegan)
        - [StyleGAN](#stylegan)
    - [Summary](#summary)

<a name='intro'></a>

> 动机与概览 在上半个季度，我们研究了几种监督学习方法，这些方法学习函数将输入图像映射到标签上. 然而，给训练数据贴上标签可能很昂贵，因为它需要大量的时间和精力。 因此，我们正在采用不受监督的学习方法。 在不受监督的学习方法中，训练数据相对便宜，因为这些方法不需要从庞大的数据集中取出标签.目标是直接从原始数据中学习潜在的隐藏结构或特征表述。

## Motivation and Overview
In the first half of the quarter, we studied several supervised learning methods, which learn functions to map input images to labels. However, labeling the training data may be expensive because it requires much time and effort. Thus, we are introducing unsupervised learning methods. In unsupervised learning methods, training data is relatively cheaper because the methods don't need labeling from the huge dataset. The goal is to learn the underlying hidden structures or feature representations from raw data directly.



This table compares supervised and unsupervised learning: 
|          | Supervised Learning | Unsupervised Learning |
| -------- | -------- | -------- |
| Data         | has label y         |    no labels      |
| Goal         |  input data -> output label        |    Learn some underlying hidden strcture of the data      |
| Examples     | Classification, regression, object detection, semantic segmentation, image captioning, etc     |   Clustering, dimensionality reduction, feature learning, density estimation, etc.   |




**Generative modeling** is in the class of unsupervised learning. The goal of generative modeling is to generate new samples from the same distribution. In the application of image generation, we want to make sure that the quality of generated images aligns with the raw data image distributions. Thus, during the training process, there are two objectives:
1. Learn $p_{model} (x)$ that **approximates** $p_{data}(x)$ 
2. Sampling new data $x$ from $p_{model}(x)$ 




Within the first objective (how $p_{model} (x)$ approximates $p_{data}(x)$), we can categorize generative model into two types: 
1. Explicit density estimation
2. Implicit density estimation

![](https://i.imgur.com/L6l6qLn.png)



> 在本文件中，我们将讨论最受欢迎的三种类型:1.Pixel RNN/CNN - 明确密度估计 2.变分自编码器 - 相近密度 3.遗传性横向网络 - 隐形密度

In this document, we will talk about 3 most popular types: 
1. Pixel RNN/CNN - Explicit density estimation
2. Variational Autoencoder - Approximate density
3. Generative Adversarial Networks - Implicit density

> 像素RNN/CNN 维基月球在线解说-维基月球在线在线解说-维克多克环形山。

## Pixel RNN/CNN




### Explicit density model
**Pixel RNN/CNN** is an explicit density estimation method, which means that we explicitly define and solve for $p_{model}(x)$. For example, given an input image $x$, we can calculate the joint likelihood of each pixel in the image, in order to predict the of the pixel values of the image $x$. Being able to explicitly calculate the joint likelihood is why we called it explicitly defined method. 

> 然而，直接估计像素的联想可能性可能很困难. 从概率中借出的一个把法是将相机可能性重写为前像素上有条件可能性的产物. 这使用链规则来分解一幅图像$x$的可能性，形成一维密度的产品. 我们的目标是尽可能扩大训练数据的可能性。

However, estimating the joint likelihood of pixels directly can be difficult. A trick borrowed from probability is to rewrite the joint likelihood as a product of the conditional likelihoods on the previous pixels. This uses the chain rule to decompose the likelihood of an image $x$ into products of 1-dimensional densities. Our objective is then to maximize the likelihood of training data.


$$
\begin{aligned}
p(x) = p(x_1, x_2, ..., x_n)
     &= \prod_{i=1}^n p(x_i | x_1, ..., x_{i - 1}).
\end{aligned}
$$


> Pixel RNN 您可能注意到，$p(x)$的分布非常复杂，因为每个像素都以几十万像素为条件，使得计算非常昂贵. 我们如何解决这个问题?

### Pixel RNN
You may notice that the distribution of $p(x)$ is very complex because each pixel is conditioned on hundreds of thousands of pixels, making the computation very expensive. How can we resolve this problem? 

> 记得我们在前一次讲座中学到的RNN.区域网有一个“内部状态”，它随着顺序的处理而更新，并允许将以前的输出作为投入。 我们可以将每个像素的有条件分布作为数据的序列，并应用RNN来模拟共通概率函数.更具体地说，我们可以通过保持所有先前输入的隐藏状态，模拟一个像素对所有前像素的依赖. 我们使用隐藏状态来表达从上一个像素生成出新像素的依赖性.开头，我们有默认的隐藏状态，第一个像素$x_1美元，以及我们希望生成的图像. 我们将使用第一个像素生成第二个像素并重复.后成为相继生成过程:将先前预测的像素回馈到网络上以生成下一个像素。

Recall RNN that we learn in the previous lecture. RNN has an “internal state” that is updated as a sequence is processed and allows previous outputs to be used as inputs. We can treat the conditional distribution of each pixel as a sequence of data, and apply RNN to model the joint likelihood function. More specifically, we can *model the dependency of one pixel on all the previous pixels by keeping the hidden state of all the previous inputs*. We use the hidden state to express the dependency of generating a new pixel from the previous pixel. In the beginning, we have the default hidden state,  first pixel $x_1$, and the image we want to generate. We will use the first pixel to generate the second pixel and repeat. Then it becomes a sequential generating process: feeding the previously predicted pixel back to the network to generate the next pixel.


> Pixel RNN纸所描述的过程如下: 从角落开始，每个像素都以左出像素和上出像素为条件.重复相继生成过程，直到生成整个图像。

The process described in the Pixel RNN paper is as follows: Starting from the corner, each pixel is conditional on the pixel from the left and the pixel above. Repeat the sequential generating process until the whole image is generated.

> 像素 RNN 序列生成进程

![](https://i.imgur.com/6ajn4Pe.gif)
<figcaption> Pixel RNN Sequential Generating Process </figcaption>


> Pixel CNN One的缺点是相继生成速度缓慢，我们需要一次处理一个像素.是否有办法一次处理更多的像素?在同一篇论文中，作者提出了另一种方法——Pixel CNN，允许像素之间平行地相接.具体来说，像素CNN使用一个蒙面的演化来超越上下文区域.不同于平地平地平地平面平地平地平分，被蒙住地平地平地上平地平地平相去相去相去相出，而蒙住地平地就不必是平地平地平了。

### Pixel CNN
One drawback of Pixel RNN is that the sequential generation is slow and we need to process the pixels one at a time. Is there a way to process more pixels at a time? In the same paper, the authors proposed another method, **Pixel CNN**, which allows parallelizaton among pixels. Specifically, Pixel CNN uses a *masked convolution over context region*. Different from regular square receptive field in the convolutional layer, the receptive field of masked convolution need not be a square. 

> 你可能会问:我们是否能够用蒙面的演化来产生整个图像? 事实上，如果我们堆放足够的层层这种被遮住的会演化，我们就能实现与像素生成一样的有效可接受场，以所有以前的像素(像素RNN)为条件。

You may wonder: are we able to generate the whole image with masked convolution? In fact, if we stack enough layers of this kind of masked convolution, we can achieve the same effective receptive field as the pixel generation that conditional on all of the previous pixels (pixel RNN).

> 像素有线电视新闻网生成示例

![](https://i.imgur.com/2eSJZ2Y.png)
<figcaption> Pixel CNN Generating Example </figcaption>



> 变分自编码器

## Variational Autoencoder

> 变分自编码器概览

### Overview of Variational Autoencoder

> Pixel RNN的建模程序仍然很慢，因为它是一个相继生成的过程. 如果我们能做出点权衡，但我们可以同时生成所有像素，并模拟一个更简单的数据分布?与其直接优化昂贵可拉动密度功能，不如从概率上推导出并优化下限. 这叫做近似密度估计。

The modeling procedure of Pixel RNN is still slow because it's a sequential generation process. What if we make a little bit of trade-off but we can generate all pixels at the same time and model a simpler data distribution? Instead of optimizing the expensive tractable density function directly, we can *derive and optimize the lower bound on likelihood* instead. This is called Approximate density estimation.



We can re-write the probability density function as $p_{\theta}(x) = \int p_{\theta}(z)p_{\theta}(x|z)dz$. We introduce a new latent variable $z$ to *decompose the data likelihood as the marginal distribution of the conditional likelihood w.r.t this latent variable*. The latent variable $z$ represents *the underlying structure of the data distribution*. 



This method is called **Variational Autoencoders** (VAE). There is no dependency among the pixels. All pixels are conditional on this variable z. We can generate all pixels at the same time. The drawback is we need to integrate all possible values of z. In reality, $p_\theta(z)$ is low dimensional and $p_\theta(x|z)$ is often times complex, making it impossible to integrate $p_\theta(x)$ with an analytical solution. Thus, we cannot directly optimize this function as a result. We will discuss how to resolve this issue by approximating the unknown posterior distribution from only the observed data $x$ in the following section. 

> 自动编码器 v.s.变分自编码器

### Autoencoders v.s. Variational Autoencoders

> 潜入Variational Autoencoders前，让我们看看Autoencoder，这个模型通过重建输入本身来编码输入.Autoencoder包含一个编码器和解码器，目标是从输入(未标记)训练数据中学习出一个低维特征的表示.编码器将输入数据压缩为低维特性向量z，而解码器将$z$分解为与输入数据相同的形状。

**Autoencoder** Before diving into Variational Autoencoders, let's take a look at **Autoencoder**, a model that encodes input by reconstructing the input itself. An Autoencoder contains an encoder and a decoder, with the goal of learning a low-dimensional feature representation from the input (unlabeled) training data. The encoder compresses the input data to low-dimensional feature vector z, while the decoder decomposes $z$ to the same shape as the input data.

> 自动编码器的理念是压缩输入图像，这样z中的每个矢量都包含有意义的数据变化因素. 例如，如果输入是不同的面相，z中的维度可以是面部表情，姿势，不同的微笑程度等。

The idea of Autoencoder is to *compress input images such that each vector in z contains meaningful factors of variation in data*. For example, if the inputs are different faces, the dimensions in z could be facial expressions, poses, different degrees of smile, etc.


> 然而，我们无法从自定义器生成出新的图像，因为我们不知道z的分布空间.VAE使自动编码器具有基因化，并允许我们从模型中取样生成数据.VAE估计潜在的z表示，这样我们就可以从取样中产生出更现实的图像.直觉为z空间，必须反映变化的因素.假设每个图像x都是由一个新z的取样生成，其变化因子略有不同.总体来说，z用于有条件地生成x。

However, we cannot generate new images from an autoencoder because we don't know the distributional space of z. VAE makes Autoencoders generative and allows us to sample from the model to generate data. VAE estimates the latent z representation so that we can generate more realistic images from the sampling. The intuition is z space shall reflect the factors of the variations. Assume that each image x is generated by sampling a new z with a slightly different factor of variations. Overall, z is used to conditionally generate the x.


> VAE 数学解释

### VAE Mathematical Explanation



We need two things to represent the model:
1. choose a proper $p(z)$:
Gaussian distribution is a reasonable choice for latent attributes. We can interpret every expression as a variation of the average neutral expression.
2. conditional distribution $p(x|z)$ is represented with the neural network:
We want to be able to generate a high-dimensional image from the simple low-dimension Gaussian distribution.



**Intractability** To train the model, we can learn model parameters to maximize likelihood of training data: $p_{\theta}(x) = \int p_{\theta}(z)p_{\theta}(x|z)dz$. However, this likelihood expression is intractable to evaluate or to optimize because we cannot compute $p(x|z)$ for every z in the intergral. We may also try to estimate posterior density $p_{\theta}(z|x) = p_{\theta}(x|z)p_{\theta}(z)/p_{\theta}(x)$ but it's also intractable due to the $p_{\theta}(x)$ term. Alternatively, in the paper, the authors proposed that we can approximate the true posterior $p_{\theta}(z|x)$ with $q_{\phi}(z|x)$, which is a lower bound on the data likelihood and can be optimized. 



The goal is to maximize the log-likelihood of $p_{\theta} (x^{(i)})$. Since $p_{\theta} (x^{(i)})$ does not depend on z, we can re-write as the expectation of z w.r.t $q_{\phi}(z|x^{(i)})$ and further derive (from lecture 12 slide):
$$
\begin{aligned}
\log p_{\theta} (x^{(i)}) &= \mathbb{E}_{z \sim q_{\phi}(z|x^{(i)})} [\log p_{\theta}(x^{(i)})] \\
&= \mathbb{E}_z [\log \frac{p_{\theta}(x^{(i)} | z)p_{\theta}(z)}{p_{\theta}(z | x^{(i)})}] \\
&= \mathbb{E}_{z} [\log \frac{p_{\theta}(x^{(i)} | z)p_{\theta}(z) q_{\phi}(z | x^{(i)}) }{p_{\theta}(z | x^{(i)}) q_{\phi}(z | x^{(i)}) }] \\
&= \mathbb{E}_z [\log p_{\theta} (x^{(i)} | z)] - \mathbb{E}_z [\log \frac{q_{\phi}(z | x^{(i)})}{p_{\theta}(z)}] + \mathbb{E}_z [\log \frac{q_{\phi}(z | x^{(i)})}{p_{\theta}(z | x_{(i)})}] \\
&=  \mathbb{E}_z [\log p_{\theta} (x^{(i)} | z)] - D_{KL}(q_{\phi}(z | x^{(i)}) || p_{\theta}(z)) + D_{KL}(q_{\phi}(z | x^{(i)})|| p_{\theta}(z | x^{(i)}))
\end{aligned}
$$



The estimate of $\mathbb{E}_z [\log p_{\theta} (x^{(i)} | z)]$ can be computed through sampling. $D_{KL}(q_{\phi}(z | x^{(i)}) || p_{\theta}(z))$ has closed-form solution. $D_{KL}(q_{\phi}(z | x^{(i)})|| p_{\theta}(z | x^{(i)}))$ would be always larger than or equal to zero. Thus, we have tractable lower bound. 

> 职业安全和教育训练进程

### VAE training process
![](https://i.imgur.com/IK8laIh.png)




$q_{\phi}(z | x^{(i)})$ is the encoder network in this process. The goal of $D_{KL}(q_{\phi}(z | x^{(i)}) || p_{\theta}(z))$ is to estimate a posterior distribution close to prior distribution. On the other hand, $p_{\theta} (x^{(i)} | z)$ is the decoder network and reconstruct the input data. We compute them in the forward pass for every minibatch of input data and then perform back-propagation. 


> 遗传性横向网络

## Generative Adversarial Networks

> 基因横向网络概览 虽然隐含模型在生成数据时被证明是有用的，但它有需要估计概率分布的缺点. 如果我们放弃了 明确的模型化密度， 并且只是想要 样本的能力? 对于基因Aversarial Networks，我们完全不模拟概率函数$p(x)$，而只关心生成高品质相片。

### Overview of Generative Adversarial Networks
While implicit modeling is proven useful in generating data, it has the drawback of needing to estimate a probability distribution. What if we give up on explicitly modeling density, and just want the ability to sample? For **Generative Adversarial Networks**, we don't model the likelihood function $p(x)$ at all but only care about generating high-quality pictures.


> 从VAE中，我们得知我们可以将简单的高斯分布图映射到复杂的图像分布图. 我们可以利用同样的想法， 通过将低维噪声映射到高维图像分布。 我们可以把解码器网络视为基因网络.基因辅助网络的目标是直接从高维度训练分布中生成样本。

From VAE, we learn that we can map a simple Gaussian distribution to a complex image distribution. We could leverage the same idea by mapping low dimensional noise to high dimensional image distribution. We can think of the decoder network as a generative network. The goal of Generative Adversarial Networks is to directly generate samples from a high-dimensional training distribution.


> 基因Aversarial Nets - 2014 原始版本 你可能好奇:如果我们不模拟 z 的分布，不知道 z 的样本地图是哪个训练图像，我们如何通过重建训练图像来学习?

### Generative Adversarial Nets - 2014 original version
You may be curious: if we don't model z's distribution and don't know which sample z maps to which training image, how can we learn by reconstructing training images?

> 总体目标是生成应该外观"真实"的图像. 为了实现这一目标，Generative Adversarial Net训练了另一个网络，这些网络学习分辨真假相片的区别，以及生成者网络生成的相片是否与真实分布相片相像。

The general objective is to *generate images that should look "real"*. To achieve that, Generative Adversarial Net trains another network that learns to tell the difference between real and fake images and whether the generated image from a generator network looks like the one coming from the real distribution.


> 歧义网 讲述画面真实还是假的网络称为"歧义网". 我们把训练分发的图像称为真实的，把生成器网络产生的图像称为假的.判别器网络基本上正在履行一项监督的二进制分类任务。歧义者使用真/假信息来计算梯度和后向生成网络的后向道口，使基因例子更"真实"。

#### Discriminator network
The network that tells whether the image is real or fake is called the **Discriminator network**. We refer to images from the training distribution as real and the generated images from the generator network as fake. The discriminator network is essentially performing a supervised binary-class classification task. The discriminator uses the real/fake information to compute the gradient and backpropagate to the generation network, to make the generative examples more 'real'.

> 歧义者在开头可以分辨出一个图像是真实的输入图像还是生成的图像是容易的. 随着时间推移，随着生成器网络的改善，图像变得越来越现实.判别器必须逐步改变决定界限，以更好和更好地适应新的分配。

In the beginning, the discriminator can tell whether an image is a real input image or a generated image easily. Over time, as the generator network improves, images become more and more realistic. The discriminator has to change the decision boundary gradually to fit the new distribution better and better.

> Python 代码示例 :

Python code example: 
```python
logits_real = D(real_data)

random_noise = sample_noise(batch_size, noise_size)
fake_images = G(random_noise)
logits_fake = D(fake_images.view(batch_size, 1, size, size))

d_total_error = discriminator_loss(logits_real, logits_fake)
```


> 生成器网络在另一边，将低维噪声映射到高维图像分布的网络称为"生成器".生成者的目标是通过生成真实的图像来愚弄判别器.最初，生成器会生成一些不似真实图像的随机收发器. 然而，判别器的信号将告知生成者，它应如何改进生成的图像，使其看起来更真实。随着时间的推移，生成器将学会产生越来越多的更现实的样本。

#### Generator network
On the other side, the network that maps low dimensional noise to high dimensional image distribution is called the **Generator**. The goal of the generator is to fool the discriminator by generating real-looking images. In the beginning, the generator will generate random tensors that don't look like real images at all. However, the signal from the discriminator would inform the generator how it should improve the generated image to look more real. Over time, the generator would learn to generate more and more realistic samples.

> python 代码示例 :

python code example: 
```python
random_noise = sample_noise(batch_size, noise_size)
fake_images = G(random_noise)

gen_logits_fake = D(fake_images.view(batch_size, 1, size, size))
g_error = generator_loss(gen_logits_fake)
```

> GAN数学解释 由于两个网络共存，GAN是一款双玩家/min-max游戏，平衡了生成者与判别器网络之间的优化。

#### GAN Mathematical explanation 
Due to the coexistence of two networks, GAN is a two-player/min-max game that balances the optimization between Generator and Discriminator network. 

> 客观职能:

**Objective function**: 
$$
\begin{aligned}
\min_{\theta_g} \max_{\theta_d} [\mathbb{E}_{x \sim p_{data}} \log D_{\theta_d} (x) + \mathbb{E}_{z \sim p(z)} \log(1 - D_{\theta_d}(G_{\theta_g}(z)))]
\end{aligned}
$$

> 生成目标:$\ min\theta_g}$ 找到能将这一目标最小化的权重. $\ mathbb{ E\\\ sim p\\\ s_data\log D\\theta_d} (x)$ 是判别器在训练集中预言的分数预期值.生成者会尝试最大化这个术语，因为生成者试图通过生成更现实的图像来愚弄判别器。

**Generator Objective**: $\min_{\theta_g}$ find weights that minimize this objective. $\mathbb{E}_{x \sim p_{data}} \log D_{\theta_d} (x)$ is the expectation of score predicted by discriminator, given on the training set. The generator would try to maximize this term because the generator tries to fool the discriminator by generating more realistic images.

> 目标:$\max_theta_d}$ 找到能最大限度地实现这一目标的权重。

**Discriminator Objective**: $\max_{\theta_d}$ find weights that maximize this objective.



During the training, generator transforms noise z to tensor and then the generated image is fed to the discriminator. Thus, $D_{\theta_d}(G_{\theta_g}(z))$ is the generated image score predicted by discriminator. Discriminator tries to tell the difference between real and fake images by moving this term to 0 and maximizing $1 - D_{\theta_d}(G_{\theta_g}(z))$. 


> 训练过程在1个之间交替进行。逐步提升到判别器身上。生成器的渐变下降

The training process is to alternate between 
1. Gradient ascent on discriminator 
2. Gradient descent on generator

> 2号问题在于，以区域样本为主的梯度已经很好。训练在一开始非常缓慢和不稳定.一种解决办法是改变在生成器上使用梯度升起并修改不同的目标。

Problem of 2 is the gradient dominated by the region sample is already good. Training is very slow and unstable at the beginning. One solution is to change to use gradient ascent on generator and modify the different objective.

> 传统上网训练流程

![](https://i.imgur.com/zvAex6j.png) 
<figcaption> Generative Adversaial Nets training flow </figcaption>


> 评价

### Evaluation



Recall that there are two objectives in Generative Modeling: 
1. Learn $p_{model} (x)$ that approximates $p_{data}(x)$
2. Sampling new data $x$ from $p_{model}(x)$ 

> 在评价GAN产出时，我们希望确保这两个目标都得到考虑。

When evaluating the GAN output, we want to make sure the two objectives are taken care of.




#### Inception Scores
Inception score was a popular evaluation metric, which evaluates the quality of generated images. Inception Score uses the Inception V3 pre-trained model on ImageNet to observe the distribution of generated images. If the generated image is easily recognized by the discriminator, the classification score (i.e. $p(y|x)$) would be large, which leads to $p(y|x)$ having low entropy. Meanwhile, we also want the marginal distribution $p(y)$ to have high entropy. The inception score can be calculated as follows:
$$
\begin{aligned}
IS(x) &= \exp(\mathbb{E}_{x \sim p_g}[D_{KL}[p(y|x) || p(y)]]) \\
&= \exp(\mathbb{E}_{x \sim p_g, y \sim p(y | x)} [\log p(y | x) - \log p(y)]) \\
&= \exp(H(y) - H(y | x))
\end{aligned}
$$
where a high inception score indicates better-quality generated images. However, the inception score has some drawbacks and is fooled over the years. Thus, people started using measurements such as FID in recent years. 

> 更简单的评价方法是将生成的图像样本直观化，以说明生成的图像是多么现实。 我们还可以利用最近的邻居来比较真实的图像和生成的图像.其理念是从训练集中取出一些真实的图像并计算被取出被取出图像之间的距离. 如果生成的图像是真实的，那么距离应该是很小的。

#### Nearest Neighbours
A simpler evaluation method is to visualize a sample of generated images to tell how realistic the generated images are. We can also leverage Nearest Neighbours to compare real images and generated images. The idea is to sample some real images from the training set and calculate the distance between the sampled generated images. If the generated images are real-looking, the distances should be small.

> HYPE-人眼感知评价HYPE是2019年推出的一种新的评价方法. 它通过社会计算方法来评价GAN:网站邀请用户评价GAN，并尝试在它上方建立测量.目标是在评价不同类型的全球网络时，确保评价的一致性。

#### HYPE - Human eye perceptual Evaluation 
HYPE is a new evaluation method introduced in 2019. It evaluates GAN by a social computing method: the website invites users to evaluate GAN and try to build metrics on top of it. The goal is to ensure the evaluation is consistent while evaluating different types of GANs.


> 挑战

### Challenges

> 优化 训练GAN不容易，因为这个过程有许多挑战.生成器和歧视性损失往往在GAN训练期间不断出现。在实践中也没有停止标准。 另外，当判别器非常自信地将假样品分类时，由于梯度消失，生成器训练可能失败。

#### Optimization 
It's not easy to train GAN because the process has many challenges. Often times, the generator and discriminator loss keeps oscillating during GAN training. There is also no stopping criterion in practice. Also, when the discriminator is very confidently classifying fake samples, the generator training may fail due to vanishing gradients.  



> 模式崩溃

#### Mode collapse

> 模式崩溃发生时，当生成器通过从整个训练数据集中产生一个单一的课来学习欺骗判别器.训练数据集往往具有多模式，这意味着概率密度分布在特征上有多个峰. 如果数据不平衡，或者在训练过程中发生一些其他问题，生成的图像可能会崩溃为一种模式或少数模式而其他模式正在消失. 例如，判别器将许多生成的图像分类不正确.生成器取回反馈，只生成与愚弄判别器者相同或相近的图像.最终，所生成的图像会倒塌为单模或更小的模式。

Mode collapse happens when the generator learns to fool the discriminator by producing a single class from the whole training dataset. Often time the training dataset is multi-modal, which means the probability density distribution over features has multiple peaks. If data is imbalanced or some other problems happen during the training process, the generating image may collapse into one mode or few modes while other modes are disappearing. For example, the discriminator classifies a lot of generated images incorrectly. The generator takes the feedback and only generates images that are the same or similar to the ones that fool the discriminator. Eventually, the generated images collapse into single-mode or fewer modes.

> 个案研究

### Case Studies

> DCGAN的理念是使用GAN的进化神经网络. 以下是DCGAN在论文中给出的一些架构指南: &gt; 1. 用分层相接相接相接相相接相接相取而代之。 &gt; 2. 在生成器和歧义器中都使用批量规范。 &gt; 3. 删除全连接的隐藏层以进行更深的架构 &gt; 4 。 在生成器中使用 ReLU 激活，除输出外，所有层都使用 Tanh. &gt; 5.在所有层中使用LeakyReLU激活。

#### DCGAN
The idea of DCGAN is to use a convolutional neural network in GAN. Here are some architecture guidelines DCGAN gave in their paper:
> 1. Replace any pooling layers with strided convolutions (discriminator) and fractional-strided convolutions (generator).
> 2. Use batch norm in both the generator and the discriminator.
> 3. Remove fully connected hidden layers for deeper architectures
> 4. Use ReLU activation in generator for all layers except for the output, which uses Tanh.
> 5. Use LeakyReLU activation in the discriminator for all layers.


> CycleGAN图像到图像翻译是一类问题，目标是将图像映射到同对内的另一张图像. 例如，人们可能希望将春季赛季一个地点的图像映射到同一个地点，但在秋季赛季则映射出一个地点. 然而，配对图像并不总是有用的。 然后CycleGAN的目标是学习一个美元分布图，使发行的美元与尽可能的美元分布相类似，其中美元和美元分别是输入和输出的图像。

#### CycleGAN
Image-to-image translation is a class of problems where the goal is to map an image to another image within the same pair. For example, one may wish to map an image of a location during the Spring season to an image of the same location but during the Fall season. However, paired images are not always availabe. The goal of CycleGAN is then to learn a mapping $G$ such that the distribution $G(X)$ is as similar to the distribution of $Y$ as possible, where $X$ and $Y$ are the input and output images respectively. 

> StyleGAN StyleGAN是GAN的扩展，旨在提高生成者生成更广阔的图像的能力.GAN生成器架构的主要修改是有两个随机性来源(而不是一个):一个控制输出图像风格的映射网络，另一个增加图像可变性的噪音.StyleGAN的应用包括人相相代，动画人物相代，新字体等。

#### StyleGAN
StyleGAN is an extension of GAN that aims to improve the generator's ability to generate a wider variety of images. The main modifications to the architecture of GAN's generator is by having two sources of randomness (instead of one): a mapping network that controls the style of the output image, and an additional noise that adds variability to the image. Applications of StyleGAN include human-face generation, anime character generations, new fonts, etc. 


> 内 容 提 要

### Summary

> 方法之间的比较

Comparision between the methods




|  |  Pixel RNN/CNN   | Variational AutoEncoders | Generative Adversial Modeling |
| -------- | --- | -------- | -------- |
|    Pros      | <ul><li>Can explicitly compute likelihood p(x) </li> <li> Easy to optimize </li> <li>Good samples </li></ul>| <ul><li>principled approach to generative models </li> <li>interpretable latent space </li> <li> allows inference of q(z\|x) </li> <li>can be useful feature representation for other tasks  </li></ul>    | Beautiful, state-of-the-art samples!         |
|    Cons     | slow sequential generation    | <ul><li>Maximizes lower bound of likelihood which is not as good evaluation as PixelRNN/PixelCNN </li> <li> Samples blurrier and lower quality compared to state-of-the-art (GANs) </li></ul>    | <ul><li>Trickier/more unstable to train </li> <li> cannot solve inference queries such as p(x) p(z\|x)  </li></ul>   |


> 取取取取取取读这些读取是可选的，并包含有感兴趣的指针. &gt; PixelRN/CN: &gt; Variational Auto-Encoders: &gt; Generative Adversial Net: &gt; DCGAN: &gt; CycleGAN: &gt; StyleGAN: &gt; 模式崩溃: &gt; HYPE:

### Further Reading
These readings are optional and contain pointers of interest. 
> PixelRNN/CNN: https://arxiv.org/pdf/1601.06759.pdf
> Variational Auto-Encoders: https://arxiv.org/pdf/1312.6114.pdf
> Generative Adversial Net: https://arxiv.org/pdf/1406.2661.pdf
> DCGAN: https://arxiv.org/pdf/1511.06434.pdf
> CycleGAN: https://arxiv.org/pdf/1703.10593.pdf
> StyleGAN: https://arxiv.org/pdf/1812.04948.pdf
> Mode collapse: https://www.coursera.org/lecture/build-basic-generative-adversarial-networks-gans/mode-collapse-Terkm
> HYPE: https://arxiv.org/pdf/1904.01121.pdf

</details>

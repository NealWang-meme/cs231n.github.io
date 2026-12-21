# 理解与可视化卷积网络

[英文原文](understanding-cnn.md) · [学习目录](学习路线.zh-CN.md)

## 读图时先问想解释什么

| 想知道什么 | 方法 | 容易误解之处 |
|---|---|---|
| 哪些区域激活了通道？ | 展示各层激活图，检查第一层卷积核。 | 激活强不等于该区域对预测必不可少。 |
| 某个单元偏好什么图案？ | 在不同图片中查找使它响应最强的区域。 | 背景也可能与目标类别相关。 |
| 特征是否把相似图片放在一起？ | 查找特征近邻，用 t-SNE 展示局部结构。 | 二维图上远处簇间的距离通常不能直接解释。 |
| 遮住哪里会改变分数？ | 移动遮挡窗口，记录目标类别分数变化。 | 遮挡块也会改变输入本身的分布。 |

输入梯度反映局部敏感性。引导反向传播改变了经过 ReLU 的反传规则，不能直接当作模型的真实梯度。进一步可研究从特征重建图像、保留了多少空间信息，以及人工与模型在同一批图像上各自容易犯哪些错。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

<a name='vis'></a>

> (本页目前为草稿)

(this page is currently in draft form)

> 视觉ConvNets学到了什么

## Visualizing what ConvNets learn

> 文献中已经发展出几种理解和可视化卷积网络的方法，部分是为了回应共同的批评，即神经网络中所学的特征是无法被解释的. 在本节中，我们简要地概述了其中一些办法和相关工作。

Several approaches for understanding and visualizing Convolutional Networks have been developed in the literature, partly as a response the common criticism that the learned features in a Neural Network are not interpretable. In this section we briefly survey some of these approaches and related work.

> 可见激活和一等重物

### Visualizing the activations and first-layer weights

> 层活化. 最直向可视化技术是显示在前行行走期间网络的活化. 对于RELU网络，激活通常开始看起来相对地被打出布比和密集的外表，但随着训练的进行，激活通常会变得更稀少并更局部. 通过这种可视化可以容易地被注意的一个危险的陷阱是，一些活化地图对于许多不同的输入来说可能都是零，这可以表示已死滤波器，并且可能是高学习率的症状。

**Layer Activations**. The most straight-forward visualization technique is to show the activations of the network during the forward pass. For ReLU networks, the activations usually start out looking relatively blobby and dense, but as the training progresses the activations usually become more sparse and localized. One dangerous pitfall that can be easily noticed with this visualization is that some activation maps may be all zero for many different inputs, which can indicate *dead* filters, and can be a symptom of high learning rates.

<div class="fig figcenter fighighlight">
  <img src="assets/cnnvis/act1.jpeg" width="49%">
  <img src="assets/cnnvis/act2.jpeg" width="49%">
  <div class="figcaption">
    Typical-looking activations on the first CONV layer (left), and the 5th CONV layer (right) of a trained AlexNet looking at a picture of a cat. Every box shows an activation map corresponding to some filter. Notice that the activations are sparse (most values are zero, in this visualization shown in black) and mostly local.
  </div>
</div>

> 康通/FC滤镜.第二种共同策略是将权重直观化. 这些通常在直接查看原始像素数据的首个CONV层上最可解释，但也可能显示网络中更深的滤波器权重.权重对可视化很有用，因为训练有素的网络通常会显示优美而平滑的过滤器，而没有任何吵闹的图案.噪音模式可以是一个网络训练时间不够长的指标，也可能是一个非常低的规范化强度，可能导致过度适应。

**Conv/FC Filters.** The second common strategy is to visualize the weights. These are usually most interpretable on the first CONV layer which is looking directly at the raw pixel data, but it is possible to also show the filter weights deeper in the network. The weights are useful to visualize because well-trained networks usually display nice and smooth filters without any noisy patterns. Noisy patterns can be an indicator of a network that hasn't been trained for long enough, or possibly a very low regularization strength that may have led to overfitting.

<div class="fig figcenter fighighlight">
  <img src="assets/cnnvis/filt1.jpeg" width="49%">
  <img src="assets/cnnvis/filt2.jpeg" width="49%">
  <div class="figcaption">
    Typical-looking filters on the first CONV layer (left), and the 2nd CONV layer (right) of a trained AlexNet. Notice that the first-layer weights are very nice and smooth, indicating nicely converged network. The color/grayscale features are clustered because the AlexNet contains two separate streams of processing, and an apparent consequence of this architecture is that one stream develops high-frequency grayscale features and the other low-frequency color features. The 2nd CONV layer weights are not as interpretable, but it is apparent that they are still smooth, well-formed, and absent of noisy patterns.
  </div>
</div>

> 获取最能激活神经元的图像

### Retrieving images that maximally activate a neuron



Another visualization technique is to take a large dataset of images, feed them through the network and keep track of which images maximally activate some neuron. We can then visualize the images to get an understanding of what the neuron is looking for in its receptive field. One such visualization (among others) is shown in [Rich feature hierarchies for accurate object detection and semantic segmentation](http://arxiv.org/abs/1311.2524) by Ross Girshick et al.:

<div class="fig figcenter fighighlight">
  <img src="assets/cnnvis/pool5max.jpeg" width="100%">
  <div class="figcaption">
    Maximally activating images for some POOL5 (5th pool layer) neurons of an AlexNet. The activation values and the receptive field of the particular neuron are shown in white. (In particular, note that the POOL5 neurons are a function of a relatively large portion of the input image!) It can be seen that some neurons are responsive to upper bodies, text, or specular highlights.
  </div>
</div>



One problem with this approach is that ReLU neurons do not necessarily have any semantic meaning by themselves. Rather, it is more appropriate to think of multiple ReLU neurons as the basis vectors of some space that represents in image patches. In other words, the visualization is showing the patches at the edge of the cloud of representations, along the (arbitrary) axes that correspond to the filter weights. This can also be seen by the fact that neurons in a ConvNet operate linearly over the input space, so any arbitrary rotation of that space is a no-op. This point was further argued in [Intriguing properties of neural networks](http://arxiv.org/abs/1312.6199) by Szegedy et al., where they perform a similar visualization along arbitrary directions in the representation space.

> 嵌入带有 t- SNE 的代码

### Embedding the codes with t-SNE 



ConvNets can be interpreted as gradually transforming the images into a representation in which the classes are separable by a linear classifier. We can get a rough idea about the topology of this space by embedding images into two dimensions so that their low-dimensional representation has approximately equal distances than their high-dimensional representation. There are many embedding methods that have been developed with the intuition of embedding high-dimensional vectors in a low-dimensional space while preserving the pairwise distances of the points. Among these, [t-SNE](http://lvdmaaten.github.io/tsne/) is one of the best-known methods that consistently produces visually-pleasing results.

> 为了制作嵌入，我们可以取出一组图像，并利用ConvNet来取出CNN代码(例如，在分类器前的AlexNet中，4096维向量，关键是包括ReLU非线性). 然后我们就可以把这些插入T-SNE，并获得每个图像的二维向量.相应的图像可以在网格中被可视化:

To produce an embedding, we can take a set of images and use the ConvNet to extract the CNN codes (e.g. in AlexNet the 4096-dimensional vector right before the classifier, and crucially, including the ReLU non-linearity). We can then plug these into t-SNE and get 2-dimensional vector for each image. The corresponding images can them be visualized in a grid:

<div class="fig figcenter fighighlight">
  <img src="assets/cnnvis/tsne.jpeg" width="100%">
  <div class="figcaption">
    t-SNE embedding of a set of images based on their CNN codes. Images that are nearby each other are also close in the CNN representation space, which implies that the CNN "sees" them as being very similar. Notice that the similarities are more often class-based and semantic rather than pixel and color-based. For more details on how this visualization was produced the associated code, and more related visualizations at different scales refer to <a href="http://cs.stanford.edu/people/karpathy/cnnembed/">t-SNE visualization of CNN codes</a>.
  </div>
</div>

> 图像的嵌入部分

### Occluding parts of the image

> 假设一个ConvNet将一幅图像归类为狗. 我们如何确定它是否真的在图像中取到狗上，而不是从背景中取出一些背景提示或者其他的杂物?调查图像中哪一部分某种分类预测来自一种方法，就是通过将兴趣类(如狗类)的概率作为占卜对象位置的函数来图出.也就是说，我们通过图像区域来排列， 设定一个图像的补丁为零， 并查看类的概率。 我们可以将概率想象成二维热图.这种方法被用在了马修·泽勒的"视觉与理解卷积网络"("The Cournsional Networks")中。

Suppose that a ConvNet classifies an image as a dog. How can we be certain that it's actually picking up on the dog in the image as opposed to some contextual cues from the background or some other miscellaneous object? One way of investigating which part of the image some classification prediction is coming from is by plotting the probability of the class of interest (e.g. dog class) as a function of the position of an occluder object. That is, we iterate over regions of the image, set a patch of the image to be all zero, and look at the probability of the class. We can visualize the probability as a 2-dimensional heat map. This approach has been used in Matthew Zeiler's [Visualizing and Understanding Convolutional Networks](http://arxiv.org/abs/1311.2901):

<div class="fig figcenter fighighlight">
  <img src="assets/cnnvis/occlude.jpeg" width="100%">
  <div class="figcaption">
    Three input images (top). Notice that the occluder region is shown in grey. As we slide the occluder over the image we record the probability of the correct class and then visualize it as a heatmap (shown below each image). For instance, in the left-most image we see that the probability of Pomeranian plummets when the occluder covers the face of the dog, giving us some level of confidence that the dog's face is primarily responsible for the high classification score. Conversely, zeroing out other parts of the image is seen to have relatively negligible impact.
  </div>
</div>

> 图像化数据梯度和朋友

### Visualizing the data gradient and friends

> 数据渐入。

**Data Gradient**.



[Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps](http://arxiv.org/abs/1312.6034)

> 德康活佛网。

**DeconvNet**.



[Visualizing and Understanding Convolutional Networks](http://arxiv.org/abs/1311.2901)

> 向后传播。

**Guided Backpropagation**.



[Striving for Simplicity: The All Convolutional Net](http://arxiv.org/abs/1412.6806)

> 根据CNN 代码重建原始图像

### Reconstructing original images based on CNN Codes



[Understanding Deep Image Representations by Inverting Them](http://arxiv.org/abs/1412.0035)

> 空间信息保存了多少?

### How much spatial information is preserved?

> ConvNets学习函授吗?

[Do ConvNets Learn Correspondence?](http://papers.nips.cc/paper/5420-do-convnets-learn-correspondence.pdf) (tldr: yes)

> 将性能绘制为图像属性的函数

### Plotting performance as a function of image attributes



[ImageNet Large Scale Visual Recognition Challenge](http://arxiv.org/abs/1409.0575)

> 欺骗网络

## Fooling ConvNets



[Explaining and Harnessing Adversarial Examples](http://arxiv.org/abs/1412.6572)

> 将ConvNets与人类标签进行比较

## Comparing ConvNets to Human labelers



[What I learned from competing against a ConvNet on ImageNet](http://karpathy.github.io/2014/09/02/what-i-learned-from-competing-against-a-convnet-on-imagenet/)

</details>

# 神经辐射场与新视角合成

[英文原文](../../06-英文原版/nerf.md) · [学习目录](../../00-学习入口/01-学习路线.md)

## 从多张照片合成新视角

给定同一场景的若干张照片和对应的相机参数，目标是预测从另一个位置拍到的画面。经典 NeRF 用连续函数表示场景。输入为三维坐标和两个方向角，输出为体密度与 RGB 颜色。密度只依赖位置，颜色可以随观察方向变化。

1. 从相机中心穿过目标像素发出一条射线，在近、远边界之间取样。
2. 查询每个采样点的密度与颜色。位置编码引入不同频率的成分，帮助 MLP 表示精细变化。
3. 用体渲染累积各点的贡献。靠前的不透明区域会减小后方样本对像素的影响。
4. 将合成颜色与照片中对应像素比较，通过反向传播更新网络。渲染新视角时，只需改变相机和射线。

**区分术语**　光栅化通常从几何图元映射到屏幕像素。这里从像素发射射线，并沿射线积分。它和 Transformer 的正弦位置编码都使用多频函数，但要编码的坐标和训练目标不同。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

Tl;dr What is NeRF and what does it do
======================================



NeRF stands for Neural Radiance Fields. It solves for view
interpolation, which is taking a set of input views (in this case a
sparse set) and synthesizing novel views of the same scene. Current RGB
volume rendering models are great for optimization, but require
extensive storage space (1-10GB). One side benefit of NeRF is the
weights generated from the neural network are $\sim$6000 less in size
than the original images.

> 帮助性术语 ______________________________

Helpful Terminology
===================

> rasterization:计算机图形学使用这一技术在2D屏幕上显示一个3D对象.屏幕上的对象由虚拟三角形/多面形来创建对象的3D模型.计算机将这些三角形转换为像素，它们被分配出一种颜色.总的来说，这是一个计算密集型的过程。\ 雷·追踪:在现实世界中，我们看到的3D物体被光照亮。光可能被阻断、反射或反射。 雷追踪捕捉到这些效果。计算上也具有密集性，但会产生更现实的效果。 雷:一线由相机中心连接，由相机位置参数决定，在相机角度决定的特定方向上.\ NERF对其模型使用射线跟踪而不是光栅化.\ Neural Rendering As 2020/2021，当神经网络是一个黑匣子，可以进行模型化时，使用这个术语.地球几何学和图形引擎 使它成为现实。 其他常用的术语有场景表示，而较少见的隐含表示. 在这种情况下，神经网络只是一种灵活的函数近似器，而渲染机根本无法学习。

**Rasterization**: Computer graphics use this technique to display a 3D
object on a 2D screen. Objects on the screen are created from virtual
triangles/polygons to create 3D models of the objects. Computers convert
these triangles into pixels, which are assigned a color. Overall, this
is a computationally intensive process.\
**Ray Tracing**: In the real world, the 3D objects we see are
illuminated by light. Light may be blocked, reflected, or refracted. Ray
tracing captures those effects. It is also computationally intensive,
but creates more realistic effects. **Ray**: A ray is a line connected
from the camera center, determined by camera position parameters, in a
particular direction determined by the camera angle.\
**NeRF uses ray tracing rather than rasterization for its models.**\
**Neural Rendering** As of 2020/2021, this terminology is used when a
neural network is a black box that models the geometry of the world and
a graphics engine renders it. Other terms commonly used are *scene
representations*, and less frequently, *implicit representations*. In
this case, the neural network is just a flexible function approximator
and the rendering machine does not learn at all.

> 方针

Approach
========

> 连续的场景表现为3D位置 x = (x， y， z)和2D视角方向 $ (\theta，\phi)$，其输出为已放出色 C = (r， g， b) 和体积密度 $\ sigma $. 每个点的密度都起到像分分不透明的作用，控制了X点所经过的射线所积累出多少光度.换句话说，不透明的表面的密度为$\fty$，而透明的表面的密度为 $\sigma=0$.神经网络是一个黑匣子，它会反复问这个点的颜色和密度是什么，它会提供诸如“红，稠”之类的反应。\ 这个神经网络被包裹在体积射线追踪中，从射线后部开始(从你身上最宽处)走近你，查询颜色和密度。相机射线(t)=o + td 的预期颜色为 $C (r) 元的等式，其中近和远方的限值为 $_n 元和 $_f 元，计算公式如下:

A continuous scene is represented as a 3D location *x* = (x, y, z) and
2D viewing direction $(\theta,\phi)$ whose output is an emitted color c
= (r, g, b) and volume density $\sigma$. The density at each point acts
like a differential opacity controlling how much radiance is accumulated
in a ray passing through point *x*. In other words, an opaque surface
will have a density of $\infty$ while a transparent surface would have
$\sigma = 0$. In layman terms, the neural network is a black box that
will repeatedly ask what is the color and what is the density at this
point, and it will provide responses such as “red, dense.”\
This neural network is wrapped into volumetric ray tracing where you
start with the back of the ray (furthest from you) and walk closer to
you, querying the color and density. The equation for expected color
$C(r)$ of a camera ray $r(t) = o + td$ with near and far bounds $t_n$
and $t_f$ is calculated using the following:



$C(r) = \[ \int_{t_n}^{t_f} T(t)\sigma(r(t))c(r(t),d) \,dt \]
where
    \[T(t) = exp(-\int_{t_n}^{t}\sigma(r(s))\, ds)\]$



\
To actually calculate this, the authors used a stratified sampling
approach where they partition $[t_n, t_f]$ into N evenly spaced bins and
then drew one sample uniformly from each bin:

$$\hat{C}(r) = \sum_{i = 1}^{N}T_{i}(1-exp(-\sigma_{i}\delta_{i}))c_{i}, where T_{i} = exp(-\sum_{j=1}^{i-1}\sigma_{j}\delta_{j})$$



Where $\delta_{i} = t_{i+1} - t_{i}$ is the distance between adjacent
samples. The volume rendering is differentiable. You can then train the
model by minimizing rendering loss.

$$min_{\theta}\sum_{i}\left\| render_{i}(F_{\Theta}-I_{i}\right\|^{2}$$



![In this illustration taken from the paper, the five variables are fed
into the MLP to produce color and volume density. $F_\Theta$ has 9
layers, 256 channels](../../assets/raydiagram.png"fig:") [fig:Figure 1]

> \ 在实践中，笛卡尔坐标以矢量d表示。 您可以通过 MLP 来将这种代表形式与 $F = (x， d)\ 右 (c，\sigma) $ 相近 。\ 为什么 NERF 使用 MLP 而不是 CNN ? 多层受体(MLP)是一个向上神经网络的种子.也不需要保留每一个特征，

\
In practice, the Cartesian coordinates are expressed as vector d. You
can approximate this representation through MLP with
$F_\Theta = (x, d) \rightarrow (c, \sigma)$.\
**Why does NeRF use MLP rather than CNN?** Multilayer perceptron (MLP)
is a feed forward neural network. The model doesn’t need to conserve
every feature, therefore a CNN is not necessary.\

> 共同问题和缓解问题

Common issues and mitigation
============================



The naive implementation of a neural radiance field creates blurry
results. To fix this, the 5D coordinates are transformed into positional
encoding (terminology borrowed from transformer literature). $F_\Theta$
is a composition of two formulas: $F_\Theta = F'_\Theta \cdot \gamma$
which significantly improves performance.

$$\gamma(p) = (sin(2^{0}\pi p), cos(2^{0}\pi p),...,sin(2^{L-1}\pi p), cos(2^{L-1} \pi p)$$

> L确定位置编码中有多少个级别，用于NERF的正则化(低L=平滑). 这又被称作"Fourier"功能，它将你的MLP变成了插入工具.另一种方式是 你的Fourier功能神经网络 只是一个微小的表观， 极高的分辨率。 以下是在您的代码中应用 Fourier 特性的例子 :\

L determines how many levels there are in the positional encoding and it
is used for regularizing NeRF (low L = smooth). This is also known as a
Fourier feature, and it turns your MLP into an interpolation tool.
Another way of looking at this is your Fourier feature based neural
network is just a tiny look up table with extremely high resolution.
Here is an example of applying Fourier feature to your code:\



    B = SCALE * np.random.normal(shape = (input_dims, NUM_FEATURES))
    x = np.concatenate([np.sin(x @ B), np.cos(x @ B)], axis = -1)
    x = nn.Dense(x, features = 256)



![Mapping how Fourier features are related to NeRF’s positional
encoding. Taken from Jon Barron’s CS 231n talk in Spring
2021](../../assets/fourier.png"fig:") [fig:Figure 2]



NeRF also uses hierarchical volume sampling: coarse sampling and the
fine network. This allows NeRF to more efficiently run their model and
deprioritize areas of the camera ray where there is free space and
occlusion. The coarse network uses $N_{c}$ sample points to evaluate the
expected color of the ray with the stratified sampling. Based on these
results, they bias the samples towards more relevant parts of the
volume.

$$\hat{C}_c(r) = \sum_{i=1}^{N_{c}}w_{i}c_{i}, w_{i}=T_{i}(1-exp(-\sigma_{i}\delta_{i}))$$

> 利用反向变换取样从这种分布中抽取第二组$NQQf}美元位置。这种方法将更多的样本分配给我们期望视觉内容的区域。

A second set of $N_{f}$ locations are sampled from this distribution
using inverse transform sampling. This method allocates more samples to
regions where we expect visual content.

> 成果 ______________________________

Results
=======

> 该文件深入探讨了成果的量化计量，NERF的效绩超过了现有的模型.视觉评估如下:

The paper goes in depth on quantitative measures of the results, which
NeRF outperforms existing models. A visual assessment is shared below:



![Example of NeRF results versus existing SOTA
results](../../assets/NeRFresults.png"fig:") [fig:Figure 3]

> 补充参考资料

Additional references
=====================



[What’s the difference between ray tracing and
rasterization?](https://blogs.nvidia.com/blog/2018/03/19/whats-difference-between-ray-tracing-rasterization/)
Self explanatory title, excellent write-up helping reader differentiate
between two concepts.\
[Matthew Tancik NeRF ECCV 2020 Oral](https://www.matthewtancik.com/nerf)
Videos showcasing NeRF produced images.\
[NeRF: Representing Scenes as Neural Radiance Fields for View
Synthesis](https://towardsdatascience.com/nerf-representing-scenes-as-neural-radiance-fields-for-view-synthesis-ef1e8cebace4)
Simple and alternative explanation for NeRF.\
[NeRF: Representing Scenes as Neural Radiance Fields for View
Synthesis](https://arxiv.org/pdf/2003.08934.pdf) arxiv paper\
[CS 231n Spring 2021 Jon Barron Guest
Lecture](https://stanford-pilot.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=66a23f12-764c-4787-a48a-ad330173e4b5)

</details>

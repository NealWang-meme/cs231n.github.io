# 对抗样本与防御

[英文原文](adversary-attacks.md) · [学习目录](学习路线.zh-CN.md)

## 用三个问题读懂对抗鲁棒性

1. **问题发生在哪个阶段？** 数据投毒影响训练过程，逃逸问题发生在推理阶段。
2. **模型有哪些信息可见？** 白盒与黑盒描述对模型内部信息的不同了解程度。比较评测结果时，先核对双方假设是否一致。
3. **如何定义错误？** 非定向目标只关心是否分错，定向目标还规定了特定的错误类别。

对抗训练、蒸馏与去噪采取不同的防御思路。评价时需要同时报告正常样本表现与给定条件下的鲁棒性。单个防御在某个实验有效，不能说明它对所有输入都可靠。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

Table of contents:



##### Adversarial Attacks
- Poisoning Attack vs. Evasion Attack
- White-box Attack vs. Black-box Attack
- Adversarial Goals



##### Adversarial Examples
- Fast Gradient Sign Method (FGSM)
- One-Pixel Attack



##### Defense Strategies against Adversarial Examples
- Adversarial Training
- Defensive Distillation
- Denoising

> 反常攻击 在课堂上，我们看到了 图像分类模型可以用对抗性的例子来愚弄的例子。 通过给图像添加出小而常被无法察觉的扰动，这些对抗性攻击可以欺骗深层学习模型来将被修改后的形象标注为完全不同的类. 在本说明中，我们将概述对机器学习模式的各种对抗性攻击，讨论产生对抗性例子的几种代表性方法，以及一些针对这种对抗性攻击的可能防御方法和缓解战略。

## Adversarial Attacks
In class, we have seen examples where image classification models can be fooled with adversarial examples. By adding small and often imperceptible perturbations to images, these adversarial attacks can deceive a deep learning model to label the modified image as a completely different class. In this note, we will give an overview of the various types of adversarial attacks on machine learning models, discuss several representative methods for generating adversarial examples, as well as some possible defense methods and mitigation strategies against such adversarial attacks.

> 常相相违. 在计算机安全方面，“反常”一词是指试图渗透或腐蚀计算机网络或系统的人或机器。 在机器学习和深层学习的背景下，对手可以使用各种攻击方法来破坏机器学习模式，并导致其行为不规则(例如将狗的形象误作猫的形象).一般来说，攻击既可能在模型训练期间(被称作"偷窥"攻击)发生，也可能在模型训练完成后发生(被称作"避去"攻击)。

**Adversary**. In computer security, the term “adversary” refers to people or machines that attempt to penetrate or corrupt a computer network or system. In the context of machine learning and deep learning, adversaries can use a variety of attack methods to disrupt a machine learning model, and cause it to behave erratically (e.g. to misclassify a dog image as a cat image). In general, attacks can happen either during model training (known as a “poisoning” attack) or after the model has finished training (an “evasion” attack).

> 毒杀对决.逃逸攻击 投毒攻击中毒事件涉及污染机器学习模型的训练数据。 这种攻击发生在机器学习模型的训练期间，当对手提出故意错误地贴入模型的数据，从而灌输误导性的知识，最终会使模型在测试时作出不准确的预测.毒害攻击要求对手能够获取模型的训练数据，并能向训练集注入误导性数据。 为了减少攻击的能见度，对手可能决定缓慢地在较长的时间内引进恶意样品。

### Poisoning Attack vs. Evasion Attack
**Poisoning attack**. A poisoning attack involves polluting a machine learning model's training data. Such attacks take place during the training time of the machine learning model, when an adversary presents data that is intentionally mislabeled to the model, therefore instilling misleading knowledge, and will eventually cause the model to make inaccurate predictions at test time. Poisoning attacks require that an adversary has access to the model’s training data, and is able to inject misleading data into the training set. To make the attacks less noticeable, the adversary may decide to slowly introduce ill-intentioned samples over an extended period of time.

> 2016年发生了一起中毒袭击的事例，微软推出Twitter聊天员Tay.Tay旨在模仿美国18至24岁老人的语言模式，以娱乐为目的，通过“偶然和玩弄性的对话”与人们接触，并从Twitter上与人类用户的对话中学习。 然而，在Tay的推出后不久，一些对手就利用了这一脆弱处境，他们用污蔑和冒犯性的语言与Tay互动。此次袭击使聊天机器人学习并内部化了不适当的语言.Tay与对抗性用户接触越多，Tay的推特就越是令人不快. 因此，Tay被微软迅速关闭，在出道后仅16小时。

An example of a poisoning attack took place in 2016, when Microsoft launched a Twitter chatbot, Tay. Tay was designed to mimic the language patterns of a 18- to 24- year-old in the U.S. for entertainment purposes, to engage people through “casual and playful conversation”, and to learn from its conversations with human users on Twitter. However, soon after its launch, a vulnerability in Tay was exploited by some adversaries, who interacted with Tay using profane and offensive language. The attack caused the chatbot to learn and internalize inappropriate language. The more Tay engaged with adversarial users, the more offensive Tay’s tweets became. As a result, Tay was quickly shut down by Microsoft, only 16 hours after its launch.

> 出击 在躲避攻击时，对手试图在测试阶段通过调整恶意样本来逃避或欺骗系统.与中毒攻击相比，逃避攻击更为常见，更容易进行.其中一个主要原因是， 敌人在躲避攻击时， 不一定需要获取训练数据， 也不需要将不良数据输入模型的训练过程。

**Evasion attack**. In evasion attacks, the adversary tries to evade or fool the system by adjusting malicious samples during the testing phase. Compared with poisoning attacks, evasion attacks are more common, and easier to conduct. One main reason is that with evasion attacks, adversaries don’t necessarily need to access the training data, nor inject bad data into the training process of the model.

> 白盒对.上面讨论的逃避攻击发生在模型的测试阶段。 这种攻击的效能取决于对手掌握的关于模型的信息量. 在进入各种产生对抗性例子的方法之前，让我们首先简要地讨论白盒攻击和黑盒攻击之间的区别，并了解各种对抗性目标。

### White-box vs. Black-box Attacks
The evasion attacks discussed above occur during the testing phase of the model. The effectiveness of such attacks depends on the amount of information available to the adversary about the model. Before we dive into the various methods for generating adversarial examples, let’s first briefly discuss the differences between white-box attacks and black-box attacks, and understand the various adversarial goals.

> 白盒相袭. 在白盒攻击中，假定对手对模型有完全的了解，如模型架构，层数，最终被训练出模型的权重等.对手还掌握了模型的训练过程的知识，如优化算法(例如.使用Adam， RMSProp等)，该模型所训练的数据，训练数据的分布，以及模型在训练数据上的性能. 如果对手能够识别出模型有高出错率的地物空间，并利用该信息构建出对抗性的例子并利用模型，那就可能非常危险.敌人越知道，攻击就越严重，后果也就越严重。

**White-box attack**. In a white-box attack, the adversary is assumed to have total knowledge about the model, such as the model architecture, number of layers, the weights of the final trained model, etc. The adversary also has knowledge on the model’s training process, such as the optimization algorithm (e.g. Adam, RMSProp etc.) that is used, the data that the model is trained on, the distribution of the training data, and the model’s performance on the training data. It can be very dangerous if the adversary is able to identify the feature space where the model has a high error rate, and use that information to construct adversarial examples and exploit the model. The more the adversary knows, the more severe the attacks can be, and so are the consequences.

> 黑盒攻击。 相反，在黑盒攻击中，对手假设对模型一无所知.对手不以先前的知识为基础树立对抗性的例子，而是利用一种模式，提供一系列精心制作的投入并观察产出。 通过试想和出错，攻击最终可能成功误导了模型，从而作出错误的预测。

**Black-box attack**. On the contrary, in black-box attacks, the adversary assumes no knowledge about the model. Instead of constructing adversarial examples based on prior knowledge, the adversary exploits a model by providing a series of carefully crafted inputs and observing outputs. Through trial and error, the attacks may eventually be successful in misleading the model to make the wrong predictions.

> 对抗性攻击的目标大致可分为以下几类: 降低信心。对手的目的是降低模型对其预测的信心，这并不一定会导致错误的类输出. 例如，由于对抗攻击，一种最初将高概率的猫的图像分类的模式最终输出出一个较低的概率，用于同一图像和类对. - 无目标错分类.对手试图误导模型来预测任何不正确的类别. 例如，当呈现出猫的形象时，模型输出出任何非猫类(如狗，飞机，计算机等). - 有针对性地进行错分类.对手试图误导模型输出一个除真类以外的特定类. 例如，当呈现出一头猫的图像时，模型被迫将其归类为狗的形象，其中狗的输出类由对手指定。

### Adversarial Goals
The goals of the adversarial attacks can be broadly categorized as follows:
- **Confidence Reduction**. The adversary aims to reduce the model’s confidence in its predictions, which does not necessarily lead to the wrong class output. For example, due to the adversarial attack, a model which originally classifies an image of a cat with high probability ends up outputting a lower probability for the same image and class pair.
- **Untargeted Misclassification**. The adversary tries to misguide the model to predict any of the incorrect classes. For example, when presented with an image of a cat, the model outputs any class that is non-cat (e.g. dog, airplane, computer, etc.).
- **Targeted Misclassification**. The adversary tries to misguide the model to output a particular class other than the true class. For example, when presented with an image of a cat, the model is forced to classify it as a dog image, where the output class of dog is specified by the adversary.

> 一般而言，目标明确的攻击比非目标攻击更复杂，而非目标攻击则比减少信任更困难。

Generally speaking, targeted attacks are more sophisticated than untargeted attacks, which are in turn more difficult than confidence reduction.

> 在CS231n中，我们主要关注在图像分类背景下对抗图像的例子. 在对抗攻击中，对手试图通过添加一些精心设计的扰动来修改原始输入图像，这可能导致图像分类模型产生误测.通常情况下，所生成的扰动要么太小而无法被人的眼睛所视辨识出，要么小到人类认为它们无害，随机出声. 然而，这些干扰可能“有意义”并误导图像分类模型。 下面我们讨论两种产生对抗性例子的方法。

## Adversarial Examples
In CS231n, we mainly focus on examples of adversarial images in the context of image classification. In an adversarial attack, the adversary attempts to modify the original input image by adding some carefully crafted perturbations, which can cause the image classification model to yield mispredictions. Oftentimes, the generated perturbations are either too small to be visually identified by human eyes, or small enough that humans consider them to be harmless, random noise. And yet, these perturbations can be “meaningful” and misleading to the image classification model. Below, we discuss two methods to generate adversarial examples.

<p align="center">
  <img src="assets/adversary-1.png" width="450">
  <div class="figcaption">An example of adversarial attack, in which a tiny amount of carefully crafted perturbations leads to misclassification. Here the perturbations are so small that they only become visible to humans after being magnified for about 30 times.</div>
</p>


> Fast Gradient Sign Method (FGSM) 最简单而高效的生成对抗性实例的算法被称为"快梯度Sign Method"(FGSM)，这是对图像的单步攻击.Goodfellow等在2014年提出，密克罗尼西亚联邦将白箱法与错误分类目标相结合.使用FGSM，首先会从输入图像上梯度符号的方向产生出小扰动.接下来，所生成的扰动被添加到原相上，从而形成相对抗相.使用密克罗尼西亚非目标攻击的方程式如下:

### Fast Gradient Sign Method (FGSM)
The simplest yet highly efficient algorithm for generating adversarial examples is known as the Fast Gradient Sign Method (FGSM), which is a single step attack on images. Proposed by Goodfellow et al. in 2014, FGSM combines a white box approach with a misclassification goal. Using FGSM, a small perturbation is first generated in the direction of the sign of the gradients with respect to the input image. Next, the generated perturbations are added to the original image, resulting in an adversarial image. The equation for untargeted attack using FGSM is given by:

$$ adv\_x = x + \epsilon*\text{sign}(\nabla_xJ(\theta, x, y)) $$



Here, $$ J $$ is the cost function (e.g. cross-entropy cost) of the trained model, $$ \nabla_x $$ denotes the gradient of the model’s loss function with respect to the original image $$ x $$. The thing to note here is we are calculating the gradient with respect to the pixels of the image. From the gradient of the model’s loss function, we take the sign of each term in the gradient, reducing it to a matrix of 1s, 0s and -1s. The intuition here is that we nudge the pixels of the image in the direction that maximizes the loss. In other words, we perform **gradient ascent** instead of gradient descent, since the goal is to increase the error and let the model output the incorrect results.

> 获得梯度的标志后，我们再以微小的数值乘以结果，即 QQ，它控制了要加的扰动量(即扰动振幅).epsilon的价值越大，扰动对人类就越明显.提醒大家，从对手的角度看，目标是确保腐败到原始图像是无法察觉的，同时能够愚弄分类模型。 QQ是一个需要选择的超参数。

Having obtained the sign of the gradient, we then multiply the result with a tiny value, ϵ, which controls the amount of perturbations (i.e. the perturbation’s amplitude) to be added. The larger the value of epsilon, the more noticeable the perturbations are to humans. Recall that from the adversary’s perspective, the goal is to ensure the corruption to the original image is imperceptible, while being able to fool the classification model. ϵ is a hyper-parameter to be chosen.

> 密克罗尼西亚联邦也可被指用于定向错误分类攻击. 在这种情况下，对手的目标是使某些特定目标类的概率最大化，这不太可能是原始图像的真实类。

FGSM can also be used for targeted misclassification attacks. In this case, the adversary aims to maximize the probability of some specific target class, which is unlikely to be the true class of the original image $$ x $$:

$$ adv\_x = x - \epsilon*\text{sign}(\nabla_xJ(\theta, x, y_{target})) $$

> 区别在于目标攻击，我们尽可能减少模型预测的类与目标类之间的损失，而如果非目标攻击，我们尽量扩大损失，而不是尽量减少损失。

The difference is in case of targeted attacks, we minimize the loss between the model’s predicted class and the target class, whereas in case of untargeted attack we maximize the loss instead of minimize it.

> 除了只应用一次FGSM等式外，一个直截了当的扩展是开发一个迭接程序，并多次运行FGSM. 以下是使用"FGSM"进行非目标攻击的迭接程序，

In addition to only applying the FGSM equation once, a straightforward extension is to develop an iterative procedure, and run FGSM multiple times. Here is what the iterative procedure might look like for untargeted attacks using FGSM, when implemented with TensorFlow:

```
import tensorflow as tf
import keras.backend as K

# Get the true label of the iamge
correct_label = get_correct_label()
total_class_count = N

# Initialize adversarial example with original input image
x_adv = original_img
x_adv = tf.convert_to_tensor(x_adv, dtype=tf.float32)

# Initialize the perturbations
noise = np.zeros_like(original_img)

# Epsilon is a hyper-parameter
epsilon = 0.01
epochs = 100

for i in range(epochs):
    target = K.one_hot(correct_label, total_class_count)

    with tf.GradientTape() as tape:
        tape.watch(x_adv)
        prediction = model(x_adv)
        loss = K.categorical_crossentropy(target, prediction[0])

    # Calculate the gradient
    grads = tape.gradient(loss, x_adv)

    # Get the sign of the gradient
    delta = K.sign(grads[0])
    noise = noise + delta

    # Generate an adversarial example with FGSM
    x_adv = x_adv + epsilon*delta

    # Get the latest model output
    preds = model.predict(x_adv, steps=1).squeeze()
    pred = np.argmax(preds, axis=-1)

    # Exit the procedure if model is fooled
    if pred != correct_label:
      break
```

> 在以上例子的执行中，我们还采用早期停止和一旦模型被愚弄后退出迭接程序.这有助于将增加的扰动量降到最低，并可能通过减少骗取模型所需的时间来提高效率. 通过迭接方法，我们还可以在程序运行时获得更多的对抗性实例来进行更多的迭接。

In the example implementation above, we also employ early-stopping and exit the iterative procedure once the model is fooled. This helps minimize the amount of perturbations added, and may also improve the efficiency by reducing the time needed to fool the model. With the iterative approach, we can also obtain additional adversarial examples when the procedure is run for more iterations.

<p align="center">
  <img src="assets/adversary-2.png" width="550">
  <div class="figcaption">An example of a “successful” adversarial attack in which the image classifier recognized a watermelon as a tomato. In this case, although the goal of misclassification is achieved, the unmagnified perturbations are large enough to be perceived by human eyes.</div>
</p>

> 实际上，对有利于线性性的网络架构，例如物流回归，最大出网，LSTM，使用ReLU活化功能的网络，FGSM攻击特别有效. 虽然ReLU是非线性，但当QQ足够小时，ReLU活化不会改变与原始图像相比的梯度标志，因此不会阻止图像的像素被向最大损失的方向被打压.密克罗尼西亚联邦的作者说，向非线性模式家庭如罗汉-波斯-波斯-波克罗汉-波克罗汉联邦网络的转变，大大降低了模型对对抗性实例的脆弱性。

In practice, FGSM attacks work particularly well for network architectures that favor linearity, such as logistic regression, maxout networks, LSTMs, networks that use the ReLU activation function, etc. While ReLU is non-linear, when ϵ is sufficiently small, the ReLU activation does not change the sign of the gradient with respect to the original image, and thus will not prevent the pixels of the image to be nudged in the direction that maximizes the loss. The authors of FGSM stated that changing to nonlinear model families such as RBF networks confer a significant reduction in a model’s vulnerability to adversarial examples.

> 单像素攻击 为了愚弄机器学习模型，上面讨论的快梯子标记方法需要改变许多原始图像的像素，如果只是稍有改变的话. 如上例图像所示，有时修改可能过分(即修改后像素的量相当大)，以至于在人眼中可以视同识别.可能有人会怀疑， 修改像素是否还可能，答曰是则.2019年，提出了生成一相像素对抗扰动的方法，其中仅修改一相像素即可生成一个对抗性实例。

### One-Pixel Attack
In order to fool a machine learning model, the Fast Gradient Sign Method discussed above requires many pixels of the original image to be changed, if only by a little. As shown in the example image above, sometimes the modifications might be excessive (i.e. the amount of modified pixels are fairly large) such that they become visually identifiable to human eyes. One may then wonder if it’s possible to modify fewer pixels, while still keeping the model fooled? The answer is yes. In 2019, a method for generating one-pixel adversarial perturbations was proposed, in which an adversarial example can be generated by modifying just one pixel.

> One-像素攻击使用分化进化来找出要改变的像素，以及如何改变.分化演化(DE)是演化算法(EA)的一种. 这是一个基于人口的优化算法，用于解决复杂的优化问题。具体地说，在每次循环期间，根据目前的人口(父母)产生一套候选解决方案(儿童)。 然后将候选人解决方案与相应的父母进行比较，如果按照某种标准，这些解决方案是更好的解决方案，则可以生存。这一过程重复进行，直到达到某种停止标准。

The One-pixel attack uses differential evolution to find out which pixel is to be changed, and how. Differential evolution (DE) is a type of evolutionary algorithm (EA). It is a population based optimization algorithm for solving complex optimization problems. In specific, during each iteration, a set of candidate solutions (children) is generated according to the current population (parents). The candidate solutions are then compared with their corresponding parents, surviving if they are better candidate solutions according to some criterion. The process repeats until some stopping criterion are met.

> 在一像素攻击中，每个候选溶液会编码出一像素修改并被以五元素的向量来表示:x和y坐标，和像素的红，绿和蓝色(RGB)等值.搜索工作首先从400个初步候选解决方案入手. 在每次重复中，使用以下公式生成另外400个候选解决方案(儿童):

In one-pixel attack, each candidate solution encodes a pixel modification and is represented by a vector of five elements: the x and y coordinates, and the red, green and blue (RGB) values of the pixel. The search starts with 400 initial candidate solutions. In each iteration, another 400 candidate solutions (children) are generated using the following formula:

$$ x_{i}(g+1) = x_{r1}(g) + F(x_{r2}(g) - x_{r3}(g)), $$

$$ r1 \neq r2 \neq r3 $$

> 地点是一个候选解决方案的要素，即今世的世代， 是比例参数集为 0.5，并且随机数不同。 当其中一个候选解决方案是成功愚弄模型的对抗性例子，或者如果指定的重复次数达到最高时，搜索就会停止。

where $$ x_{i} $$ is an element of the candidate solution, $$ g $$ is the current generation, $$ F $$ is the scale parameter set to be 0.5, and $$ r1 $$, $$ r2 $$, $$ r3 $$ are different random numbers. The search stops when one of the candidate solutions is an adversarial example that fools the model successfully, or if the maximum number of iterations specified has been reached.

> 通过使用分化进化，一像素攻击具有若干优点. 由于DE不使用梯度信息来优化，所以客观函数不需要不同，如梯度回落等经典优化方法就不需要不同.计算梯度需要更多关于拟被开发的模型的信息，因此不需要梯度信息，使得进行攻击更为可行. 最后，值得注意的是一像素攻击是黑盒攻击的一种，它假设没有分类模型的信息;只要观察模型的输出概率就足够了。

By using differential evolution, one-pixel attack has several advantages. Since DE doesn’t use gradient information for optimization, it’s not required for the objective function to be differentiable, as is the case with classical optimization methods such as gradient descent. Calculating the gradient requires much more information about the model to be exploited, therefore not needing gradient information makes conducting the attack more feasible. Finally, it’s worth noting that one-pixel attack is a type of black-box attack, which assumes no information about the classification model; it is sufficient to just observe the model’s output probabilities.

> 防御战略 对抗典型 在讨论过一些产生对抗性例子的方法后 我们现在把注意力转向 可能的防御战略 对抗性攻击值得记住的是，没有一个反措施能够成为应对所有挑战的灵丹妙药。 此外，实施这种防御战略可能带来额外的执行费用。

## Defense Strategies against Adversarial Examples
Having discussed some techniques for generating adversarial examples, we now turn our attention to possible defense strategies against such adversarial attacks. While we go through each of the countermeasures, it’s worth keeping in mind that none of them can act as a panacea for all challenges. Moreover, implementing such defense strategies may incur extra performance costs.

> 对抗性训练是对抗性攻击最直观和最有效的防御手段之一。对抗性训练的理念是将对抗性样品纳入示范性训练阶段，从而增强模型的坚固性.换言之，由于我们知道最初的训练过程导致一些模式容易成为对抗性实例，我们只是对对抗性实例进行训练，以便这些模式在对抗性实例上有一些“豁免”。

### Adversarial Training
One of the most intuitive and effective defenses against adversarial attacks is adversarial training. The idea of adversarial training is to incorporate adversarial samples into the model training stage, and thus increase model robustness. In other words, since we know that the original training process leads to models that are vulnerable to adversarial examples, we just also train on adversarial examples so that the models have some “immunity” over the adversarial examples.

> 为了进行对抗性训练，辩护人只是产生出许多对抗性的例子，并把它们纳入训练数据. 在训练时，该模型被训练，将对抗性实例与原始实例的标签划为同一标签. 例如，在看到一个对抗性的扰动训练图像，其原标签为猫后，模型应该学习扰动图像的正确标签仍然是猫。

To perform adversarial training, the defender simply generates a lot of adversarial examples and include them in the training data. At training time, the model is trained to assign the same label to the adversarial example as to the original example. For example, upon seeing an adversarially perturbed training image, whose original label is cat, the model should learn the correct label for the perturbed image is still cat.

> 对抗训练的问题在于，它只能有效地为模型辩护，防止用来制作最初列入训练库的事例的同一种攻击。 在黑盒攻击中，对手只需要在系统防御中找到一个裂缝即可进行攻击.辩护人在进行模式训练时可能没有预料到对手采用的攻击方法，因此，受过对抗训练的模型很容易被看不见的攻击所伤害。

The problem with adversarial training is that it is only effective in defending the models against the same attacks used to craft the examples originally included in the training pool. In black-box attacks, adversaries only need to find one crack in a system’s defenses for an attack to go through. It can be likely that the attack method employed by the adversary is not anticipated by the defender at the time of model training, therefore leaving the adversarially trained model vulnerable to the unseen attacks.

> 由Papernot等于2015年推出的防御性分馏法，防御分馏法采用分馏法和知识转移法来降低对抗性样品在深神经网络上的有效性.蒸馏一词最初被提出，作为将知识从一个大型神经网络转移到一个更小网络的方法.这样做可以帮助降低深层神经网络的计算复杂性，并有利于在资源受限设备中部署深层学习模型. 在防御分馏中，该知识不是在不同建筑模型之间传递知识，而是从模型中取出，然后提高自身对对抗性实例的适应力。

### Defensive Distillation
Introduced in 2015 by Papernot et al., defensive distillation uses the idea of distillation and knowledge transfer to reduce the effectiveness of adversarial samples on deep neural networks. The term distillation was originally proposed as a way to transfer knowledge from a large neural network to a smaller one. Doing so can help reduce the computational complexity of deep neural networks, and facilitate the deployment of deep learning models in resource constrained devices. In defensive distillation, instead of transferring knowledge between models of different architectures, the knowledge is extracted from a model to then improve its own resilience to adversarial examples.

> 我们假设我们是在训练一个神经网络 用于图像分类任务， 而这个网络是用软马克斯层设计成的，作为输出层。蒸馏的关键点是将温度参数T加入软马克斯操作中:

Let's assume we are training a neural network for image classification tasks, and the network is designed with a softmax layer as the output layer. The key point in distillation is the addition of a **temperature parameter T** to the softmax operation:

$$ F(X) = \left[ \frac{e^{z_i(x)/T}}{\sum_{l=0}^{N-1} e^{z_l(x)/T}} \right]_{i \in 0 ... N-1} $$

> 作者们表明，在实验上，T的高经验值能提供更好的分馏性能. 在测试期间，T被设定为1，使上述等式相当于标准软马克斯操作。

The authors showed that experimentally, a high empirical value of T gives a better distillation performance. During test time, T is set to 1, making the above equation equivalent to standard softmax operation.



Defensive distillation is a two-step process. First, we train an initial network $$F$$ on data $$X$$. In this step, instead of letting the network output hard class labels, we take the probability vectors produced by the softmax layer. The benefit of using class probabilities (i.e. soft labels) instead of hard labels is that in addition to merely providing a sample’s correct class, probabilities also encode the relative differences between classes. Next, we then use the probability vectors from the initial network as the labels to train another distilled network $$F’$$ with the same architecture on the same training data $$X$$. During training, it is important to set the temperature parameter $$T$$ for both networks to a value larger than 1. After training is completed, we will use the distilled network $$F’$$ with $$T$$ set to 1 to make predictions at test time.

<p align="center">
  <img src="assets/defensive-distillation.png" width="600">
  <div class="figcaption">Defense mechanism based on a transfer of knowledge contained in probability vectors through distillation.</div>
</p>

> 为什么防御分馏是好主意? 第一，一个大值其作用是将由此产生的概率分布更接近于统一。这有助于改进模型在训练数据集之外进行概括的能力，避免出现模型被迫在一个类别中作出过度自信的预测的情况，因为样本包括两个或两个以上类别的特点。作者还争论说高温下蒸馏会降低模型对小输入变异的敏感性，这些常被取自对抗性的例子. 该模型对输入变异的敏感性通过它的雅各比亚语量化:

Why is defensive distillation a good idea? First, a large value of $$T$$ has the effect of pushing the resulting probability distribution closer to uniform. This helps improve the model’s ability to generalize outside of its training dataset, by avoiding situations where the model is forced to make an overly confident prediction in one class when a sample includes characteristics of two or more classes. The authors also argue that distillation at high temperatures reduces a model’s sensitivity to small input variations, which are often found in adversarial examples. The model’s sensitivity to input variation is quantified by its Jacobian:

$$ \frac{\partial F_i(X)}{\partial X_j} = \frac{\partial}{\partial X_j}  \left( \frac{e^{z_i/T}}{\sum_{l=0}^{N-1} e^{z_l/T}} \right) \\
= \frac{1}{T} \frac{e^{z_i/T}}{g^2(X)} \left( \sum_{l=0}^{N-1} \left(\frac{\partial z_i}{\partial X_j} - \frac{\partial z_l}{\partial X_j} \right) e^{z_l/T} \right) $$

> 地点

where

$$ g(X) = \sum_{l=0}^{N-1} e^{z_l(X)/T} $$

> 从上述表达法可以看出，雅各比人振幅与温度值成反比. 在测试期间，虽然其价值相对较低，为1， 模型对小变化和扰动的敏感性不会受到影响，因为训练时所学的权重保持不变，而温度的下降只会使班级概率矢量更加离散，而不会改变班级的相对顺序。

From the above expression, it can be observed that the amplitude of the Jacobian is inversely proportional to the temperature value. During test time, although $$T$$ is set to a relatively small value of 1, the model’s sensitivity to small variations and perturbations will not be affected, since the weights learned at training time remain unchanged, and decreasing temperature only makes the class probability vector more discrete without changing the relative ordering of the classes.

> 由于对抗性的例子是带有加扰动(即噪音)的图像，因此一个直接的防御策略是有一些机制来掩盖对抗性样品。取名可以有两种方法:输入取名取名取名取出和特征取名取名取用.输入去意想从输入图像中部分或全部去除对抗性扰动，而特征去意则旨在减轻对抗性扰动对高层次特征的影响。

### Denoising
Since adversarial examples are images with added perturbations (i.e. noise), one straightforward defense strategy is to have some mechanisms to denoise the adversarial samples. There can be two approaches to denoising: input denoising and feature denoising. Input denoising attempts to partially or fully remove the adversarial perturbations from the input images, whereas feature denoising aims to alleviate the effects of adversarial perturbations on high-level features.

> 在他们的研究中，Chow等提出了用德诺瓦斯克克克克克克格(英语:Chun等)的克克克克克来克克克克克(英语:Chou等)来进行输入去诺瓦克克克克克.使用综艺节目来打点的直觉是，对手可以有各种方式生成并增加图象的扰动，任何单一的调取者都无法保证在所有数据腐败方法中有效，而这种能消除某些类型噪音的调取者可能对其他方法产生不良效果。 因此，使用各种词人组合，而不是只依靠一个词人，往往是有益的。

In their study, Chow et al. proposed a method for input denoising with ensembles of denoisers. The intuition of using ensembles for denoising is that there are various ways for adversaries to generate and add perturbations to images, and no single denoiser is guaranteed to be effective across all data corruption methods - a denoiser that excels at removing some types of noise may perform poorly on others. Therefore, it is often helpful to employ an ensemble of diverse denoisers, instead of relying only on a single denoiser.

> 自动编码器用于训练德诺瓦人。 首先，去诺化自编码器取出干净的输入图像，并增加一些扰动来将它转化为对抗性的例子.接下来，吵闹的图像被输入到汽车编码器中，目的是重建原始的干净而未被腐蚀的图像.以N训练为例， 自动编码器通过反向传播来训练， 以尽量减少重建损失:

Autoencoders are used for training the denoisers. First, the denoising autoencoder takes a clean input image and transforms it into an adversarial example by adding some perturbations. Next, the noisy image is fed into the auto encoder, with a goal of reconstructing the original clean, uncorrupted image. Given N training examples, the denoising autoencoder is trained by backpropagation to minimize the reconstruction loss:

$$ Loss = \frac{1}{N}\sum_{i=1}^{N}d(x_i, g_{\theta'}(f_{\theta}(x'_i))) + \frac{\lambda}{2}(\|\theta \|_\text{F}^2 + \|\theta' \|_\text{F}^2) $$

> d是一种距离函数，而 QQ是一种规范化的超参数，惩罚了 和 的 Frobenius 规范。是在有权重的i-th解码层操作

where d is a distance function and λ is a regularization hyperparameter penalizing the Frobenius norm of θ and θ’. $$ g^i $$ is the operation at the i-th decoding layer with weights $$ \theta_i^' $$.

> 关于将特征去诺能作为防御策略，谢等进行了一项研究，其中作者在进化神经网络的中间层中加入了去诺能块.作者认为，随着图像通过网络传播，对特征的对抗性干扰逐渐增加，导致模型最终做出错误的预测. 因此，在网络的中间层增加去诺能块可以帮助对抗地物噪声。

For feature denoising as a defense strategy, one study was conducted by Xie et al, in which the authors incorporated denoising blocks at intermediate layers of a convolutional neural network. The authors argued that the adversarial perturbation of the features gradually increases as an image is propagated through the network, causing the model to eventually make the wrong predictions. Therefore, it can be helpful to add denoising blocks at intermediate layers of the network to combat feature noise.

<p align="center">
  <img src="assets/denoising-block.png" width="300">
  <div class="figcaption">Defense mechanism based on a transfer of knowledge contained in probability vectors through distillation.</div>
</p>

> 向去诺音块输入可以是进化神经网络中的任何特征层. 在研究中，每个去诺能区块都进行以下一种去诺能操作:非局部方式，双边过滤器，正中过滤器，中位过滤器. 这些是计算机视觉任务中常用的技术，如图像处理和去诺.取消提名的区块与网络的所有层一起，通过对抗性训练，进行端到端联合训练. 在他们的实验中，去诺能区块被添加到ResNet模型的变体中.结果显示，在对ImageNet的白盒攻击下，拟议的去名方法的准确度达到了55.7%，而以前的技术水平只有27.9%。

The input to a denoising block can be any feature layer in the convolutional neural network. In the study, each denoising blocks performs one type of the following denoising operations: nonlocal means, bilateral filter, mean filter, and median filter. These are the techniques commonly used in computer vision tasks such as image processing and denoising. The denoising blocks are trained jointly with all layers of the network in an end-to-end manner using adversarial training. In their experiments, denoising blocks were added to the variants of ResNet models. The results showed that the proposed denoising method achieved 55.7 percent accuracy under white-box attacks on ImageNet, whereas previous state of the art was only 27.9 percent accuracy.



## References
[Explaining and harnessing adversarial examples](https://arxiv.org/abs/1412.6572)  
[One pixel attack for fooling deep neural networks](https://arxiv.org/abs/1710.08864)  
[Distillation as a Defense to Adversarial Perturbations against Deep Neural Networks](https://arxiv.org/abs/1511.04508)  
[Denoising and Verification Cross-Layer Ensemble Against Black-box Adversarial Attacks](https://arxiv.org/abs/1908.07667)  
[Feature Denoising for Improving Adversarial Robustness](https://arxiv.org/abs/1812.03411)  
[Adversarial Attacks and Defences: A Survey](https://arxiv.org/abs/1810.00069)



## Additional Resources
[Adversarial Robustness - Theory and Practice (NeurIPS 2018 tutorial)](https://adversarial-ml-tutorial.org/)  
[CleverHans - An Python Library on Adversarial Example](https://github.com/cleverhans-lab/cleverhans)

</details>

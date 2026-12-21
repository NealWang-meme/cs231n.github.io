# CS231n 2026 作业 2

[学习目录](../00-学习入口/01-学习路线.md) · [英文说明](../assignments/2026/assignment2.md) · [本地作业包](../assignments/2026/assignment2.zip)

**自学建议**　第 1、4、5 题与主线联系最紧。先在小批量上验证形状，再扩大训练规模。 需要复习时打开[PyTorch](../02-上机练习/04-PyTorch入门.ipynb)。点击上方“本地作业包”，将压缩包解压到自己选择的练习目录，再从解压目录运行英文笔记本。

原课程截止时间为 2026 年 5 月 8 日 美国太平洋时间 23:59。以下为当期课程流程，自学可跳过提交。

## 准备

参考[课程配置](../00-学习入口/02-CodeBuddy环境与排错.md)与 [Colab 操作视频](https://www.youtube.com/watch?v=DsGd2e9JNH4)。使用“文件 → 保存”定期保存笔记本，防止运行时断开后丢失进度。先完成除 `collect_submission.ipynb` 以外的练习。

## 学习目标

练习编写反向传播代码，训练深层神经网络和卷积网络，学习正则化、PyTorch 和序列建模。

### 第 1 题 · BatchNormalization.ipynb

批归一化：实现批归一化与层归一化，用于深层全连接网络。

### 第 2 题 · Dropout.ipynb

实现随机失活，研究它对模型泛化能力的影响。

### 第 3 题 · ConvolutionalNetworks.ipynb

卷积神经网络：实现卷积网络中常用的层。

### 第 4 题 · PyTorch.ipynb

学习 PyTorch 的工作方式，自行设计一个卷积网络，在 CIFAR-10 上训练并提高性能。

### 第 5 题 · RNN_Captioning_pytorch.ipynb

实现基础 RNN，结合 CNN 在 COCO 上生成图像描述。

## 提交作业

确保所有代码已补全，笔记本已运行，单元格输出可见。在 Colab 中运行 `collect_submission.ipynb` 的全部单元格。它会将 Python 源文件和笔记本打包为 `a2_code_submission.zip`，并将笔记本合并成 `a2_inline_submission.pdf`。出现 Done 提示后，先把两份文件下载到本机。当期选课学生按[原提交说明](../assignments/2026/assignment2.md#submitting-your-work)将两份文件提交至 Gradescope。

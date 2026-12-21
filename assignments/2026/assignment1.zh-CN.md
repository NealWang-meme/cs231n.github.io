# CS231n 2026 作业 1

[学习目录](../../学习路线.zh-CN.md) · [英文说明](assignment1.md) · [本地作业包](assignment1.zip)

**自学建议**　先做第 1～3 题。先写最直观的版本，再用小数组检查向量化结果一致。 需要复习时打开[线性分类](../../linear-classify.zh-CN.md)。先解压本地作业包，在解压目录内运行英文笔记本。

原课程截止时间为 2026 年 4 月 16 日 美国太平洋时间 23:59。以下为当期课程流程，自学可跳过提交。

## 准备

参考[课程配置](../../setup.zh-CN.md)与 [Colab 操作视频](https://www.youtube.com/watch?v=DsGd2e9JNH4)。使用“文件 → 保存”定期保存笔记本，防止运行时断开后丢失进度。先完成除 `collect_submission.ipynb` 以外的练习。

为支持会话中编辑文件，原课程要求每次打开新笔记本时，在运行任何单元格之前选择“运行时 → 更改运行时类型”，将版本从 Latest 改为 2025.07。若已启动运行时，先保存工作，再按原课程流程断开并删除运行时。

## 学习目标

搭建数据驱动的图像分类流程。理解训练集、验证集与测试集的分工，使用验证集调参，练习 NumPy 向量化，比较 kNN、SVM、Softmax 和神经网络的优缺点。

### 第 1 题 · knn.ipynb

k 近邻分类器：实现 kNN，理解训练与预测阶段，使用验证集选择超参数。

### 第 2 题 · softmax.ipynb

Softmax 分类器：用向量化的 NumPy 运算实现分类器。

### 第 3 题 · two_layer_net.ipynb

两层神经网络：实现分类网络，比较非线性模型与线性模型。

### 第 4 题 · features.ipynb

图像特征：比较原始像素、颜色直方图和方向梯度直方图（HOG）等表示。

### 第 5 题 · FullyConnectedNets.ipynb

全连接网络：实现并训练全连接分类器。

## 提交作业

确保所有代码已补全，笔记本已运行，单元格输出可见。在 Colab 中运行 `collect_submission.ipynb` 的全部单元格。它会将 Python 源文件和笔记本打包为 `a1_code_submission.zip`，并将笔记本合并成 `a1_inline_submission.pdf`。出现 Done 提示后，先把两份文件下载到本机。当期选课学生按[原提交说明](assignment1.md#submitting-your-work)将两份文件提交至 Gradescope。

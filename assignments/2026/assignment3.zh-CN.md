# CS231n 2026 作业 3

[学习目录](../../学习路线.zh-CN.md) · [英文说明](assignment3.md) · [本地作业包](assignment3.zip)

**自学建议**　先做第 1 题。先画清楚图像特征和词元序列分别流入哪里，再开始写代码。 需要复习时打开[Transformer](../../transformers.zh-CN.md)。先解压本地作业包，在解压目录内运行英文笔记本。

原课程截止时间为 2026 年 5 月 28 日 美国太平洋时间 23:59。以下为当期课程流程，自学可跳过提交。

## 准备

参考[课程配置](../../setup.zh-CN.md)与 [Colab 操作视频](https://www.youtube.com/watch?v=DsGd2e9JNH4)。使用“文件 → 保存”定期保存笔记本，防止运行时断开后丢失进度。先完成除 `collect_submission.ipynb` 以外的练习。

## 学习目标

主要使用 PyTorch，实践图像描述、自监督表示学习和图像生成。

### 第 1 题 · Transformer_Captioning.ipynb

实现 Transformer 并结合 CNN，在 COCO 上生成图像描述。

### 第 2 题 · Self_Supervised_Learning.ipynb

探索如何用自监督预训练改善图像分类效果。首次打开时在运行时设置中将硬件加速器设置为 GPU。

### 第 3 题 · DDPM.ipynb

实现去噪扩散概率模型，并用它生成图像。

### 第 4 题 · CLIP_DINO.ipynb

实现 CLIP 和 DINO，理解如何利用大规模数据学习视觉表示。补充说明：CLIP 使用图文配对监督，DINO 属于自监督学习。

## 提交作业

确保所有代码已补全，笔记本已运行，单元格输出可见。在 Colab 中运行 `collect_submission.ipynb` 的全部单元格。它会将 Python 源文件和笔记本打包为 `a3_code_submission.zip`，并将笔记本合并成 `a3_inline_submission.pdf`。出现 Done 提示后，先把两份文件下载到本机。当期选课学生按[原提交说明](assignment3.md#submitting-your-work)将两份文件提交至 Gradescope。

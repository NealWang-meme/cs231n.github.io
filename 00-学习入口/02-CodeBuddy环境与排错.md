# 在 CodeBuddy 中运行课程笔记本

[返回学习路线](01-学习路线.md) · [查看英文原文](../06-英文原版/setup.md)

## 首次打开

1. 用 CodeBuddy 打开包含 `00-学习入口` 和 `assets` 文件夹的仓库根目录。选择[本地中文版](../02-上机练习/01-Python与NumPy入门.ipynb)。
2. 在笔记本右上角选择 Python 内核。内核是实际执行代码的 Python 进程。保存在文件里的结果可能来自另一个环境。
3. 新建一个代码单元格，按 **Shift + Enter** 运行下面的检查。它不会安装软件，也不会修改文件。

```python
import sys
from importlib.util import find_spec

print("当前解释器", sys.executable)
print("Python 版本", sys.version.split()[0])
for name in ["numpy", "matplotlib", "PIL", "scipy", "sklearn", "ipywidgets", "torch", "torchvision"]:
    print(name, "可找到" if find_spec(name) else "未找到")
```

能找到模块表示它在当前搜索路径里。能否正常加载还要看导入结果。今天练列表、循环和字典，只需要 Python 内核。

## 用到哪个包，再装哪个

在笔记本中新建一个代码单元格，按需输入下表中的命令。`%pip` 使用当前 IPython 内核的环境。安装完成后，如提示重启内核，重启并从上到下执行定义变量的单元格。

| 学习任务 | 缺包时在笔记本中执行 |
|---|---|
| NumPy、六个小实验 | `%pip install numpy` |
| 本地笔记本最后的绘图 | `%pip install matplotlib` |
| 文字讲义里的图像操作与点间距离 | `%pip install pillow scipy matplotlib` |
| 反向传播与同心圆数据 | `%pip install numpy matplotlib scikit-learn` |
| Colab 版的滑块和示例图片 | `%pip install ipywidgets scikit-learn matplotlib numpy` |
| PyTorch 第 2.1 节独立示例 | `%pip install autograd`，可跳过 |

PyTorch 第 1～3 节需要 NumPy 和 torch，第 4 节起还用到 torchvision 和 Matplotlib。优先检查已有环境。需要安装时，按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择系统与计算平台。CPU 足以完成入门练习。真实数据和预训练权重可能需要额外联网。

## 常见情况

| 看到什么 | 先做什么 |
|---|---|
| 打开后只有一大段 JSON | 确认文件后缀为 `.ipynb`，启用 Jupyter 扩展，选择用笔记本编辑器重新打开。 |
| 找不到内核 | 确认对应解释器安装了 ipykernel。在该环境的终端运行 `python -m pip install ipykernel`，再重新选择内核。 |
| 终端可以导入，笔记本导入失败 | 在终端运行 `python -c "import sys; print(sys.executable)"`，对比上面的路径。 |
| `NameError` | 先运行定义变量的单元格。若变量被后续示例覆盖，重启内核后从头执行。 |
| 找不到 `assets/cat.jpg` | 在笔记本中运行 `from pathlib import Path; print(Path.cwd())`，确认当前目录或上级目录里有 `assets`。 |
| 出现 `KeyError` 或 `TypeError` 的文字，但没有中断 | 入门本演示了缺失键和不可修改的元组。留意代码里的 try/except，它会捕获这两个预期异常。 |
| 不确定输出是不是本次运行的 | 保存后重启内核，重新执行本节。不要把以前保存的输出当作刚刚运行的结果。 |

更多操作见 [Jupyter 与 Colab 使用说明](03-Jupyter与Colab操作.md)。

---

<details><summary>附录 · 旧课程环境说明（仅用于历史对照，不需要降级到 Python 3.7）</summary>

> 本地整理自 [eanyang7 的中文讲义](https://github.com/eanyang7/cs231n/blob/master/docs/courses/preparation/setup.md)，参考[杜客等人的课程译本](https://zhuanlan.zhihu.com/p/21930884)。该译本与仓库英文版的修订时间可能不同。

> 注意：这是旧版配置说明，文中 Python 3.7 等版本只用于复现当期环境。你当前的 CodeBuddy 入门练习无需降级。2026 年作业请看对应年份的说明。

今年，推荐的作业方式是通过 [Google Colaboratory](https://colab.research.google.com/)。但是，如果您已经拥有GPU支持的硬件，并且更喜欢在本地工作，我们将为您提供设置虚拟环境的说明。

- [在Google Colaboratory平台上远程工作](#在google-colaboratory平台上远程工作)
- [在您的机器上本地工作](#在您的机器上本地工作)
  - [Anaconda 虚拟环境](#anaconda-虚拟环境)
  - [Python venv](#python-venv)
  - [安装软件包](#安装软件包)

### 在Google Colaboratory平台上远程工作

Google Colaboratory总的来说是Jupyter notebook 和Google Drive的结合。它完全在云上运行，并预装了许多包（例如PyTorch和Tensorflow），因此每个人都可以访问相同的依赖项。更酷的是，Colab可以免费访问GPU（K80、P100）和TPU等硬件加速器，这对任务2和3特别有用。

**要求**。要使用Colab，您必须拥有一个带有相关Google Drive的谷歌帐户。假设两者都有，您可以通过以下步骤将Colab连接到您的Drive：

1. 单击右上角的控制盘，然后选择`设置`。
2. 单击`管理应用程序`选项卡。
3. 在顶部，选择`连接更多应用程序`，这将打开`GSuite Marketplace`窗口。
4. 搜索**Colab**，然后单击`添加`。

**工作流程**。每个作业都为您提供了一个下载链接，指向一个包含Colab笔记本和Python入门代码的zip文件。您可以将文件夹上传到云盘，在Colab中打开笔记本并对其进行操作，然后将进度保存回云盘。我们建议您观看下面的教程视频，其中以作业1为例介绍了推荐的工作流程。

[Colab 作业操作演示](https://www.youtube.com/watch?v=DsGd2e9JNH4)

 **最佳实践**。在与Colab合作时，您应该注意以下几点。首先要注意的是，资源并没有得到保证（这是免费的价格）。如果您空闲了一定时间，或者您的总连接时间超过了允许的最大时间（约12小时），Colab虚拟机将断开连接。这意味着任何未保存的进度都将丢失<font color="red"><strong>因此，养成在处理作业时经常保存代码的习惯</strong></font>。要了解更多关于Colab中资源限制的信息，请在[此处](https://research.google.com/colaboratory/faq.html)阅读他们的常见问题解答。

**使用GPU**。使用GPU就像在Colab中切换运行时一样简单。具体来说，`单击运行时->更改运行时类型->硬件加速器->GPU`，您的Colab实例将自动由GPU计算支持。

如果您有兴趣了解更多关于Colab的信息，我们鼓励您访问以下资源：

+ [谷歌Colab简介](https://www.youtube.com/watch?v=inN8seMm7UI)
+ [欢迎来到Colab](https://colab.research.google.com/notebooks/intro.ipynb)
+ [Colab功能概述](https://colab.research.google.com/notebooks/basic_features_overview.ipynb)

### 在您的机器上本地工作

如果您希望在本地工作，您应该使用虚拟环境。您可以通过Anaconda（推荐）或Python的本地`venv`模块安装一个。请确保您使用的是Python 3.7，因为**我们不再支持Python 2**。

#### Anaconda 虚拟环境

我们强烈建议使用免费的[Anaconda Python发行版](https://www.anaconda.com/download/)，为您提供了一种处理包依赖关系的简单方法。请务必下载Python 3版本，该版本目前安装的是Python 3.7。Anaconda的巧妙之处在于它默认情况下附带了[MKL优化](https://docs.anaconda.com/mkl-optimizations/)，这意味着您的`numpy`和`scipy`代码可以从显著的加速中获益，而无需更改一行代码。

一旦安装了Anaconda，就可以为课程创建一个虚拟环境。如果您选择不使用虚拟环境（强烈不推荐！），代码的所有依赖项都全局安装在您的机器上。要设置名为`cs231n`的虚拟环境，请在终端中运行以下操作：

```bash
# 这将在'path/to/anaconda3/envs/'中创建一个名为cs231n的anaconda环境
conda create -n cs231n python=3.7
```

要激活并进入环境，请运行`conda activate cs231n`。要停用环境，请运行`conda deactivate cs231n`或退出终端。请注意，每次您要处理任务时，都应该重新运行`conda activate cs231n`。

```bash
# 在激活环境之后，检查python二进制文件的路径是否与anaconda env的路径匹配
which python
# 例如，在我的机器上，打印出
# $ '/Users/kevin/anaconda3/envs/sci/bin/python'
```

您可以参考[本页](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)有关使用Anaconda管理虚拟环境的更详细说明。

**注意：**如果您选择走Anaconda 路线，您可以安全地跳过下一节，直接进入[安装软件包](#安装软件包)。

您可以参考[本页](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)有关使用Anaconda管理虚拟环境的更详细说明。

#### Python venv

从3.3开始，Python自带一个名为 [venv](https://docs.python.org/3/library/venv.html)的轻量级虚拟环境模块。每个虚拟环境都打包自己独立的一组已安装Python包，这些包与系统范围的Python包隔离，并运行与用于创建它的二进制文件相匹配的Python版本。要设置名为`cs231n`的虚拟环境，请在终端中运行以下操作：

```bash
# 这将在主目录中创建一个名为cs231n的虚拟环境
python3.7 -m venv ~/cs231n
```

要激活并进入环境，请运行`source~/cs231n/bin/activate`。要停用环境，请运行`deactivate`或退出终端。请注意，每次您想处理任务时，都应该重新运行`source~/cs231n/bin/activate`。

```bash
# 在激活环境之后，检查python二进制文件的路径是否与virtual env的路径匹配
which python
# 例如，在我的机器上，打印出
# $ '/Users/kevin/cs231n/bin/python'
```

#### 安装软件包

一旦您**设置了**并**激活了**您的虚拟环境（通过`conda`或`venv`），您就应该安装使用`pip`运行任务所需的库。要执行此操作，请运行：

```bash
# 同样，在运行以下命令之前，请确保您的虚拟环境（conda或venv）已被激活
cd assignment1  # 转到任务的目录

# 安装任务的依赖项
# 由于虚拟env被激活，该pip与环境的python二进制文件相关联
pip install -r requirements.txt
```


</details>

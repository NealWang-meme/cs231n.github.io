# Jupyter 与 Colab 操作练习

[返回学习路线](01-学习路线.md) · [查看英文原文](../06-英文原版/jupyter-colab-tutorial.md)

## 先分清文件和内核

`.ipynb` 文件能保存文字、代码和输出。运行中的内核保存变量、导入的模块和已定义的函数。本地可以直接用 [CodeBuddy 中的 Jupyter 内核](02-CodeBuddy环境与排错.md)。Colab 则在远端执行，断开或重建运行时以后可能需要重新安装包、重新读入数据。

| 场景 | 打开哪个文件 |
|---|---|
| 今天在本机学 Python | [本地版](../02-上机练习/01-Python与NumPy入门.ipynb) |
| 想做交互式广播与图片练习 | 将 [Colab 版](../02-上机练习/05-Colab补充练习.ipynb) 上传到自己的 [Colab](https://colab.research.google.com/) 工作区，或在支持控件的本地内核运行 |

## 用两个代码单元格看清执行顺序

第一格定义变量。按 Shift + Enter 运行，光标会移动到下一格。

```python
x = 10
```

第二格使用变量。按 Ctrl + Enter 可以运行并留在当前格。

```python
print(x + 1)
```

1. 两格依次运行，结果是 11。
2. 把第一格改成 `x = 20`，但先不执行它。只运行第二格，仍会得到 11，因为内存中还保存着旧值。
3. 重新执行第一格和第二格，结果变为 21。
4. 保存文件再重启内核。直接执行第二格会出现 `NameError`。先执行第一格即可恢复。

## 编写学习笔记

用 Markdown 单元格记录预测，用代码单元格验证，再写一行差异原因。保存时用 Ctrl + S。经典 Jupyter 中，按 Esc 进入命令模式后，A 和 B 分别在上方和下方插入单元格，M 切换为 Markdown，Y 切回代码。IDE 的绑定可能不同。

<details><summary>查看原课程的经典 Jupyter 界面（和 CodeBuddy 外观不同）</summary>

![笔记本文件列表](../assets/ipython-tutorial/file-browser.png)

![代码与文字](../assets/ipython-tutorial/notebook-1.png)

![编辑单元格](../assets/ipython-tutorial/notebook-2.png)

![运行结果](../assets/ipython-tutorial/notebook-3.png)

![重启内核](../assets/ipython-tutorial/notebook-restart.png)

![未定义变量](../assets/ipython-tutorial/notebook-error.png)

![保存笔记本](../assets/ipython-tutorial/save-notebook.png)

</details>

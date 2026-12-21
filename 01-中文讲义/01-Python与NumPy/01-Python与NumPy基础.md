---
layout: page
title: Python 与 NumPy 教程（含 Jupyter 和 Colab）
permalink: /python-numpy-tutorial-zh-cn/
---

# Python 与 NumPy

[学习路线](../../00-学习入口/01-学习路线.md) · [打开可运行的中文笔记本](../../02-上机练习/01-Python与NumPy入门.ipynb) · [英文原稿](../../06-英文原版/python-numpy-tutorial.md)

<div>
  <a href="https://colab.research.google.com/github/cs231n/cs231n.github.io/blob/master/python-colab.ipynb" target="_blank">
    <img class="colab-badge" src="../../assets/badges/colab-open.svg" alt="Colab Notebook"/>
  </a>
</div>

本教程最初由 [Justin Johnson](http://cs.stanford.edu/people/jcjohns/) 编写。

本课程的所有作业都使用 Python。Python 是一门出色的通用编程语言。配合 NumPy、SciPy 和 Matplotlib 等常用库，它还能提供强大的科学计算环境。

不少同学可能已经用过 Python 和 NumPy。如果你是第一次接触，本节将带你快速学习 Python 及其在科学计算中的用法。我们还会介绍笔记本（Notebook），方便你随时修改并试运行 Python 代码。如果你熟悉其他语言，也可以参考[面向 MATLAB 用户的 NumPy 指南](https://numpy.org/doc/stable/user/numpy-for-matlab-users.html)、[面向 R 用户的 Python 指南](http://www.data-analysis-in-python.org/python_for_r.html)或[面向 SAS 用户的 Python 指南](https://nbviewer.jupyter.org/github/RandyBetancourt/PythonForSASUsers/tree/master/)。


**目录**

- [Jupyter 和 Colab 笔记本](#jupyter-and-colab-notebooks)
- [Python](#python)
  - [Python 版本](#python-versions)
  - [基本数据类型](#basic-data-types)
  - [容器](#containers)
    - [列表](#lists)
    - [字典](#dictionaries)
    - [集合](#sets)
    - [元组](#tuples)
  - [函数](#functions)
  - [类](#classes)
- [NumPy](#numpy)
  - [数组](#arrays)
  - [数组索引](#array-indexing)
  - [数据类型](#datatypes)
  - [数组运算](#array-math)
  - [广播](#broadcasting)
  - [NumPy 文档](#numpy-documentation)
- [SciPy](#scipy)
  - [图像操作](#image-operations)
  - [MATLAB 文件](#matlab-files)
  - [点之间的距离](#distance-between-points)
- [Matplotlib](#matplotlib)
  - [绘图](#plotting)
  - [子图](#subplots)
  - [图像](#images)

<a id="jupyter-and-colab-notebooks"></a>

## Jupyter 和 Colab 笔记本

在开始学习 Python 之前，先了解一下*笔记本*。Jupyter Notebook 让你在浏览器中编写 Python 代码，并在本机执行。你可以随时修改代码，分段运行，因此它在科学计算中广受欢迎。

Colab 是 Google 提供的云端 Jupyter 笔记本环境，尤其适合机器学习和数据分析。它提供免费使用方式，无须自行配置，预装了许多软件包，便于分享，还能在一定限制下免费使用 GPU 和 TPU 等硬件加速器。

**在 Colab 中运行教程（推荐）**　如果想全程使用 Colab，点击页面顶部的 `Open in Colab` 按钮。

**在本机用 Jupyter Notebook 运行教程**　参照[环境配置说明](../../00-学习入口/02-CodeBuddy环境与排错.md)安装并激活虚拟环境，运行 `pip install notebook` 安装 Jupyter Notebook。接着[打开笔记本源文件](https://raw.githubusercontent.com/cs231n/cs231n.github.io/master/jupyter-notebook-tutorial.ipynb)，在页面上右键选择“网页另存为”，将文件下载到指定目录。用 `cd` 进入该目录，运行 `jupyter notebook`。

> 译注：如果已下载本仓库，也可以直接打开同目录的[中文笔记本](../../02-上机练习/01-Python与NumPy入门.ipynb)。顶部 Colab 按钮仍指向英文原版。

<div class='fig figcenter'>
  <img src='../../assets/ipython-tutorial/file-browser.png'>
</div>

上述命令通常会在 `http://localhost:8888` 启动笔记本服务器。如果一切正常，你会看到类似上图的文件列表，其中列出了当前目录下的笔记本。单击 `jupyter-notebook-tutorial.ipynb` 并按照其中的说明操作。也可以继续阅读下文的示例代码。

<a name='python'></a>

<a id="python"></a>

## Python

Python 是一门动态类型的高级编程语言，支持多种编程范式。人们常说 Python 代码读起来像伪代码，因为它能用几行清晰易读的代码表达复杂的想法。下面用 Python 实现经典的快速排序算法。

```python
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)

print(quicksort([3,6,8,10,1,2,1]))
# 输出 "[1, 1, 2, 3, 6, 8, 10]"
```

<a id="python-versions"></a>

### Python 版本

自 2020 年 1 月 1 日起，Python 官方已[停止支持](https://www.python.org/doc/sunset-python-2/) Python 2。**原课程统一使用 Python 3.7。** 开始之前，请按照[环境配置说明](../../00-学习入口/02-CodeBuddy环境与排错.md)准备 Python 3 虚拟环境。激活环境后，可以在命令行运行 `python --version` 检查版本。

> 译注：3.7 是原课程使用的历史版本。学习本文的 Python 语法时可以使用较新的 Python 3。

<a name='python-basic'></a>

<a id="basic-data-types"></a>

### 基本数据类型

和大多数语言一样，Python 提供整数、浮点数、布尔值和字符串等基本类型。它们的行为与其他编程语言中的同类数据大体相似。

**数值**　整数和浮点数的基本运算与其他常见语言中的用法相似。

```python
x = 3
print(type(x)) # 输出 "<class 'int'>"
print(x)       # 输出 "3"
print(x + 1)   # 加法，输出 "4"
print(x - 1)   # 减法，输出 "2"
print(x * 2)   # 乘法，输出 "6"
print(x ** 2)  # 幂运算，输出 "9"
x += 1
print(x)  # 输出 "4"
x *= 2
print(x)  # 输出 "8"
y = 2.5
print(type(y)) # 输出 "<class 'float'>"
print(y, y + 1, y * 2, y ** 2) # 输出 "2.5 3.5 5.0 6.25"
```Python 没有 `x++` 和 `x--` 这样的自增、自减运算符。

Python 还内置了复数类型，详见[数值类型文档](https://docs.python.org/3.5/library/stdtypes.html#numeric-types-int-float-complex)。

**布尔值**　Python 支持常用的布尔逻辑运算。与一些语言中的 `&&`、`||` 等符号对应，Python 使用 `and`、`or`、`not` 等英文关键字。

```python
t = True
f = False
print(type(t)) # 输出 "<class 'bool'>"
print(t and f) # 逻辑与，输出 "False"
print(t or f)  # 逻辑或，输出 "True"
print(not t)   # 逻辑非，输出 "False"
print(t != f)  # 逻辑异或，输出 "True"
```

**字符串**　Python 提供了丰富的字符串操作。

```python
hello = 'hello'    # 字符串字面量可以使用单引号
world = "world"    # 也可以使用双引号，两者效果相同。
print(hello)       # 输出 "hello"
print(len(hello))  # 字符串长度，输出 "5"
hw = hello + ' ' + world  # 拼接字符串
print(hw)  # 输出 "hello world"
hw12 = '%s %s %d' % (hello, world, 12)  # 采用 sprintf 风格的字符串格式化
print(hw12)  # 输出 "hello world 12"
```

字符串对象提供了许多实用的方法，下面是几个例子。

```python
s = "hello"
print(s.capitalize())  # 首字符大写，其余字符小写，输出 "Hello"
print(s.upper())       # 将字符串转为大写，输出 "HELLO"
print(s.rjust(7))      # 用空格填充，使字符串右对齐，输出 "  hello"
print(s.center(7))     # 用空格填充，使字符串居中，输出 " hello "
print(s.replace('l', '(ell)'))  # 将指定子串的所有出现位置替换为另一个子串;
                                # 输出 "he(ell)(ell)o"
print('  world '.strip())  # 去除首尾空白字符，输出 "world"
```完整的字符串方法列表见[官方文档](https://docs.python.org/3.5/library/stdtypes.html#string-methods)。

<a name='python-containers'></a>

<a id="containers"></a>

### 容器

Python 内置了多种容器，包括列表、字典、集合和元组。

<a name='python-lists'></a>

<a id="lists"></a>

#### 列表

**从 C++ 过渡**　可以先把列表想成支持动态扩容的顺序容器。`xs.append(v)` 对应常用的 `push_back` 操作，但 `ys = xs` 只会让两个变量指向同一列表。若只想复制外层列表，使用 `ys = xs.copy()`。

```python
xs = [10, 20, 30, 40, 50]
print(xs[1:4])                    # [20, 30, 40]
print([x + 1 for x in xs[1:4]])   # [21, 31, 41]
print(xs)                         # 原列表保持不变
```


Python 的列表（list）类似于其他语言中的数组，长度可以改变，同一个列表也可以容纳不同类型的元素。

```python
xs = [3, 1, 2]    # 创建列表
print(xs, xs[2])  # 输出 "[3, 1, 2] 2"
print(xs[-1])     # 负下标从列表末尾倒着数，输出 "2"
xs[2] = 'foo'     # 同一列表可以包含不同类型的元素
print(xs)         # 输出 "[3, 1, 'foo']"
xs.append('bar')  # 在列表末尾添加一个元素
print(xs)         # 输出 "[3, 1, 'foo', 'bar']"
x = xs.pop()      # 移除并返回列表的最后一个元素
print(x, xs)      # 输出 "bar [3, 1, 'foo']"
```列表的更多用法见[官方文档](https://docs.python.org/3.5/tutorial/datastructures.html#more-on-lists)。

**切片**　除了逐个访问列表元素，还可以用简洁的语法取出列表的一部分，得到一个子列表。这种操作称为切片（slicing）。

```python
nums = list(range(5))     # Python 3 的内置函数 range 生成整数序列，list 将其转换为列表
print(nums)               # 输出 "[0, 1, 2, 3, 4]"
print(nums[2:4])          # 从下标 2 开始切片，到下标 4 之前结束，输出 "[2, 3]"
print(nums[2:])           # 从下标 2 一直取到末尾，输出 "[2, 3, 4]"
print(nums[:2])           # 从开头取到下标 2 之前，输出 "[0, 1]"
print(nums[:])            # 对整个列表切片，输出 "[0, 1, 2, 3, 4]"
print(nums[:-1])          # 切片可以使用负下标，输出 "[0, 1, 2, 3]"
nums[2:4] = [8, 9]        # 给切片赋一个新的子列表
print(nums)               # 输出 "[0, 1, 8, 9, 4]"
```学到 NumPy 数组时，我们还会用到切片。

**循环**　可以像下面这样逐个遍历列表中的元素。

```python
animals = ['cat', 'dog', 'monkey']
for animal in animals:
    print(animal)
# 输出 "cat", "dog", "monkey"，每项单独占一行.
```

如果在循环中还需要每个元素的下标，可以使用内置函数 `enumerate`。

```python
animals = ['cat', 'dog', 'monkey']
for idx, animal in enumerate(animals):
    print('#%d: %s' % (idx + 1, animal))
# 输出 "#1: cat", "#2: dog", "#3: monkey"，每项单独占一行
```

**列表推导式**　编程时经常需要把一组数据转换成另一组数据。举个简单的例子，下面的代码计算每个数的平方。

```python
nums = [0, 1, 2, 3, 4]
squares = []
for x in nums:
    squares.append(x ** 2)
print(squares)   # 输出 [0, 1, 4, 9, 16]
```

使用**列表推导式**（list comprehension）可以把上面的代码写得更简洁。

```python
nums = [0, 1, 2, 3, 4]
squares = [x ** 2 for x in nums]
print(squares)   # 输出 [0, 1, 4, 9, 16]
```

列表推导式还可以包含筛选条件。

```python
nums = [0, 1, 2, 3, 4]
even_squares = [x ** 2 for x in nums if x % 2 == 0]
print(even_squares)  # 输出 "[0, 4, 16]"
```

<a name='python-dicts'></a>

<a id="dictionaries"></a>

#### 字典

字典（dict）存储键值对，类似于 Java 的 `Map` 或 JavaScript 的对象。下面演示它的用法。

```python
d = {'cat': 'cute', 'dog': 'furry'}  # 创建字典并填入一些数据
print(d['cat'])       # 从字典中取值，输出 "cute"
print('cat' in d)     # 检查字典是否包含指定的键，输出 "True"
d['fish'] = 'wet'     # 设置字典中某个键对应的值
print(d['fish'])      # 输出 "wet"
# print(d['monkey'])  # 预期出现 KeyError，d 中没有键 'monkey'
print(d.get('monkey', 'N/A'))  # 按键取值，并指定键不存在时的默认值，输出 "N/A"
print(d.get('fish', 'N/A'))    # 按键取值，并指定键不存在时的默认值，输出 "wet"
del d['fish']         # 删除字典中的一个键值对
print(d.get('fish', 'N/A')) # 字典中已没有键 "fish"，输出 "N/A"
```字典的详细用法见[官方文档](https://docs.python.org/3.5/library/stdtypes.html#dict)。

**循环**　遍历字典中的键很简单。

```python
d = {'person': 2, 'cat': 4, 'spider': 8}
for animal in d:
    legs = d[animal]
    print('A %s has %d legs' % (animal, legs))
# 输出 "A person has 2 legs", "A cat has 4 legs", "A spider has 8 legs"
```

如果需要同时取得键及其对应的值，请使用 `items` 方法。

```python
d = {'person': 2, 'cat': 4, 'spider': 8}
for animal, legs in d.items():
    print('A %s has %d legs' % (animal, legs))
# 输出 "A person has 2 legs", "A cat has 4 legs", "A spider has 8 legs"
```

**字典推导式**与列表推导式类似，可以方便地构造字典。

```python
nums = [0, 1, 2, 3, 4]
even_num_to_square = {x: x ** 2 for x in nums if x % 2 == 0}
print(even_num_to_square)  # 输出 "{0: 0, 2: 4, 4: 16}"
```

<a name='python-sets'></a>

<a id="sets"></a>

#### 集合

集合（set）是由互不重复的元素组成的无序容器。来看一个简单的例子。

```python
animals = {'cat', 'dog'}
print('cat' in animals)   # 检查集合中是否有指定元素，输出 "True"
print('fish' in animals)  # 输出 "False"
animals.add('fish')       # 向集合添加元素
print('fish' in animals)  # 输出 "True"
print(len(animals))       # 集合中的元素个数，输出 "3"
animals.add('cat')        # 添加已有的元素不会改变集合
print(len(animals))       # 输出 "3"
animals.remove('cat')     # 从集合中移除一个元素
print(len(animals))       # 输出 "2"
```

集合的完整用法见[官方文档](https://docs.python.org/3.5/library/stdtypes.html#set)。


**循环**　遍历集合的语法与遍历列表相同。集合没有固定的顺序，因此不能依赖元素出现的先后次序。

```python
animals = {'cat', 'dog', 'fish'}
for idx, animal in enumerate(animals):
    print('#%d: %s' % (idx + 1, animal))
# 输出 "#1: fish", "#2: dog", "#3: cat"
```

**集合推导式**　和列表、字典一样，集合也可以用推导式构造。

```python
from math import sqrt
nums = {int(sqrt(x)) for x in range(30)}
print(nums)  # 输出 "{0, 1, 2, 3, 4, 5}"
```

<a name='python-tuples'></a>

<a id="tuples"></a>

#### 元组

元组（tuple）是一个不可变的有序序列。它与列表有很多相似之处。一个重要区别是，当元组的所有元素都可哈希时，元组可以用作字典的键或集合的元素，列表则不可以。下面是一个简单的例子。

```python
d = {(x, x + 1): x for x in range(10)}  # 创建以元组为键的字典
t = (5, 6)        # 创建元组
print(type(t))    # 输出 "<class 'tuple'>"
print(d[t])       # 输出 "5"
print(d[(1, 2)])  # 输出 "1"
```更多有关元组的信息见[官方文档](https://docs.python.org/3.5/tutorial/datastructures.html#tuples-and-sequences)。

<a name='python-functions'></a>

<a id="functions"></a>

### 函数

Python 使用 `def` 关键字定义函数。下面是一个例子。

```python
def sign(x):
    if x > 0:
        return 'positive'
    elif x < 0:
        return 'negative'
    else:
        return 'zero'

for x in [-1, 0, 1]:
    print(sign(x))
# 输出 "negative", "zero", "positive"
```

定义函数时，我们经常会给参数设置默认值。调用时可以省略这些参数，也可以按关键字传入它们。

```python
def hello(name, loud=False):
    if loud:
        print('HELLO, %s!' % name.upper())
    else:
        print('Hello, %s' % name)

hello('Bob') # 输出 "Hello, Bob"
hello('Fred', loud=True)  # 输出 "HELLO, FRED!"
```Python 函数还有许多用法，详见[官方文档](https://docs.python.org/3.5/tutorial/controlflow.html#defining-functions)。

<a name='python-classes'></a>

<a id="classes"></a>

### 类

Python 定义类的语法很直观。

```python
class Greeter(object):

    # 初始化方法
    def __init__(self, name):
        self.name = name  # 创建实例属性

    # 实例方法
    def greet(self, loud=False):
        if loud:
            print('HELLO, %s!' % self.name.upper())
        else:
            print('Hello, %s' % self.name)

g = Greeter('Fred')  # 创建 Greeter 类的实例
g.greet()            # 调用实例方法，输出 "Hello, Fred"
g.greet(loud=True)   # 调用实例方法，输出 "HELLO, FRED!"
```关于 Python 类的更多内容，请参阅[官方文档](https://docs.python.org/3.5/tutorial/classes.html)。

<a name='numpy'></a>

<a id="numpy"></a>

## NumPy

[NumPy](http://www.numpy.org/) 是 Python 科学计算的核心库。它提供了高性能的多维数组对象以及操作这些数组的工具。如果你熟悉 MATLAB，可以参考[这篇入门教程](https://docs.scipy.org/doc/numpy/user/numpy-for-matlab-users.html)。

<a name='numpy-arrays'></a>

<a id="arrays"></a>

### 数组

NumPy 数组由数据类型相同的元素组成。可以用一组非负整数作为下标，定位各个维度上的元素。数组的维数（原文称 *rank*）即轴的个数。数组的形状（*shape*）是一个整数元组，依次给出各个轴的长度。

> 译注：这里的 rank 指 `ndim`，与线性代数中的矩阵秩不同。NumPy 也支持负下标。

可以用嵌套的 Python 列表初始化 NumPy 数组，用方括号访问元素。

```python
import numpy as np

a = np.array([1, 2, 3])   # 创建一维数组
print(type(a))            # 输出 "<class 'numpy.ndarray'>"
print(a.shape)            # 输出 "(3,)"
print(a[0], a[1], a[2])   # 输出 "1 2 3"
a[0] = 5                  # 修改数组中的元素
print(a)                  # 输出 "[5, 2, 3]"

b = np.array([[1,2,3],[4,5,6]])    # 创建二维数组
print(b.shape)                     # 输出 "(2, 3)"
print(b[0, 0], b[0, 1], b[1, 0])   # 输出 "1 2 4"
```

NumPy 还提供了许多用来创建数组的函数。

```python
import numpy as np

a = np.zeros((2,2))   # 创建全 0 数组
print(a)              # 输出 "[[ 0.  0.]
                      # [ 0.  0.]]"

b = np.ones((1,2))    # 创建全 1 数组
print(b)              # 输出 "[[ 1.  1.]]"

c = np.full((2,2), 7)  # 创建所有元素取同一常数的数组
print(c)               # 输出 "[[ 7.  7.]
                       # [ 7.  7.]]"

d = np.eye(2)         # 创建 2×2 单位矩阵
print(d)              # 输出 "[[ 1.  0.]
                      # [ 0.  1.]]"

e = np.random.random((2,2))  # 创建由随机值填充的数组
print(e)                     # 可能输出 "[[ 0.91940167  0.08143941]
                             # [ 0.68744134  0.87236687]]"
```其他创建数组的方法见[参考文档](http://docs.scipy.org/doc/numpy/user/basics.creation.html#arrays-creation)。

<a name='numpy-array-indexing'></a>

<a id="array-indexing"></a>

### 数组索引

NumPy 支持多种数组索引方式。

**切片**　与 Python 列表一样，NumPy 数组也能切片。对于多维数组，可以沿每个轴分别指定切片。

```python
import numpy as np

# 创建形状为 (3, 4) 的二维数组
# [[ 1  2  3  4]
# [ 5  6  7  8]
# [ 9 10 11 12]]
a = np.array([[1,2,3,4], [5,6,7,8], [9,10,11,12]])

# 利用切片取出前两行中
# 下标为 1 和 2 的列，得到形状为 (2, 2) 的数组 b
# [[2 3]
# [6 7]]
b = a[:2, 1:3]

# 切片是共享原数据的视图，修改切片
# 也会改变原数组。
print(a[0, 1])   # 输出 "2"
b[0, 0] = 77     # b[0, 0] 和 a[0, 1] 对应同一处数据
print(a[0, 1])   # 输出 "77"
```

整数索引可以和切片混用。用单个整数指定某个轴上的位置，会去掉该轴，使结果的维数减少。这与 MATLAB 处理数组切片的方式有很大区别。

```python
import numpy as np

# 创建形状为 (3, 4) 的二维数组
# [[ 1  2  3  4]
# [ 5  6  7  8]
# [ 9 10 11 12]]
a = np.array([[1,2,3,4], [5,6,7,8], [9,10,11,12]])

# 访问数组中间一行的两种方式。
# 整数索引与切片混用会降低维数，
# 只使用切片时，结果的维数则与
# 原数组相同。
row_r1 = a[1, :]    # a 第二行的一维视图
row_r2 = a[1:2, :]  # a 第二行的二维视图
print(row_r1, row_r1.shape)  # 输出 "[5 6 7 8] (4,)"
print(row_r2, row_r2.shape)  # 输出 "[[5 6 7 8]] (1, 4)"

# 访问数组的列时，同样能看出这两种方式的区别
col_r1 = a[:, 1]
col_r2 = a[:, 1:2]
print(col_r1, col_r1.shape)  # 输出 "[ 2  6 10] (3,)"
print(col_r2, col_r2.shape)  # 输出 "[[ 2]
                             # [ 6]
                             # [10]] (3, 1)"
```

**整数数组索引**　基本切片得到的视图表示原数组中的一个子数组。使用整数数组指定索引时，可以自由选取元素，组成不同形状的结果数组。来看一个例子。

```python
import numpy as np

a = np.array([[1,2], [3, 4], [5, 6]])

# 整数数组索引示例。
# 返回数组的形状为 (3,)，
print(a[[0, 1, 2], [0, 1, 0]])  # 输出 "[1 4 5]"

# 上面的整数数组索引示例等价于以下写法
print(np.array([a[0, 0], a[1, 1], a[2, 0]]))  # 输出 "[1 4 5]"

# 使用整数数组索引时，可以多次选取
# 源数组中的同一个元素
print(a[[0, 0], [1, 1]])  # 输出 "[2 2]"

# 与上一个整数数组索引示例等价
print(np.array([a[0, 1], a[0, 1]]))  # 输出 "[2 2]"
```

整数数组索引有个很实用的技巧，可以从矩阵的每一行各选一个元素，读取或修改它。

```python
import numpy as np

# 新建一个数组，稍后从中选取元素
a = np.array([[1,2,3], [4,5,6], [7,8,9], [10, 11, 12]])

print(a)  # 输出 "array([[ 1,  2,  3],
          # [ 4,  5,  6],
          # [ 7,  8,  9],
          # [10, 11, 12]])"

# 创建索引数组
b = np.array([0, 2, 0, 1])

# 根据 b 中的下标，从 a 的每一行选取一个元素
print(a[np.arange(4), b])  # 输出 "[ 1  6  7 11]"

# 根据 b 中的下标，修改 a 每一行中的一个元素
a[np.arange(4), b] += 10

print(a)  # 输出 "array([[11,  2,  3],
          # [ 4,  5, 16],
          # [17,  8,  9],
          # [10, 21, 12]])
```

**布尔数组索引**　用布尔数组可以选出任意一组元素。这种方法常用于筛选满足某个条件的元素。下面是一个例子。

```python
import numpy as np

a = np.array([[1,2], [3, 4], [5, 6]])

bool_idx = (a > 2)   # 找出 a 中大于 2 的元素。
                     # 返回的 NumPy 布尔数组与 a 的
                     # 形状相同。bool_idx 的每个位置表示
                     # a 中对应的元素是否大于 2。

print(bool_idx)      # 输出 "[[False False]
                     # [ True  True]
                     # [ True  True]]"

# 通过布尔数组索引构造一维数组，
# 其元素取自 a，位置对应于
# bool_idx 中值为 True 的位置
print(a[bool_idx])  # 输出 "[3 4 5 6]"

# 用一条简洁的语句即可完成以上操作
print(a[a > 2])     # 输出 "[3 4 5 6]"
```

为了简明，这里省略了 NumPy 数组索引的许多细节。想深入了解，请[查阅文档](http://docs.scipy.org/doc/numpy/reference/arrays.indexing.html)。

<a name='numpy-datatypes'></a>

<a id="datatypes"></a>

### 数据类型

NumPy 数组中的元素具有同一种数据类型。NumPy 提供了丰富的数值类型。创建数组时，NumPy 会尝试根据输入推断类型，也可以由你显式指定。下面是一个例子。

```python
import numpy as np

x = np.array([1, 2])   # 让 NumPy 自动推断数据类型
print(x.dtype)         # 输出 "int64"

x = np.array([1.0, 2.0])   # 让 NumPy 自动推断数据类型
print(x.dtype)             # 输出 "float64"

x = np.array([1, 2], dtype=np.int64)   # 显式指定数据类型
print(x.dtype)                         # 输出 "int64"
```NumPy 数据类型的详细说明见[参考文档](http://docs.scipy.org/doc/numpy/reference/arrays.dtypes.html)。

<a name='numpy-math'></a>

<a id="array-math"></a>

### 数组运算

基本数学运算会逐元素进行。既可以使用数组重载的运算符，也可以调用 NumPy 模块中的函数。

```python
import numpy as np

x = np.array([[1,2],[3,4]], dtype=np.float64)
y = np.array([[5,6],[7,8]], dtype=np.float64)

# 逐元素相加，两种写法均得到以下数组
# [[ 6.0  8.0]
# [10.0 12.0]]
print(x + y)
print(np.add(x, y))

# 逐元素相减，两种写法均得到以下数组
# [[-4.0 -4.0]
# [-4.0 -4.0]]
print(x - y)
print(np.subtract(x, y))

# 逐元素相乘，两种写法均得到以下数组
# [[ 5.0 12.0]
# [21.0 32.0]]
print(x * y)
print(np.multiply(x, y))

# 逐元素相除，两种写法均得到以下数组
# [[ 0.2         0.33333333]
# [ 0.42857143  0.5       ]]
print(x / y)
print(np.divide(x, y))

# 逐元素求平方根，结果如下
# [[ 1.          1.41421356]
# [ 1.73205081  2.        ]]
print(np.sqrt(x))
```

注意 NumPy 与 MATLAB 的区别。在 NumPy 数组上，`*` 表示逐元素相乘。计算向量内积、矩阵与向量的乘积以及矩阵乘积，可以使用 `dot`。它既是 NumPy 模块中的函数，也是数组对象的实例方法。

```python
import numpy as np

x = np.array([[1,2],[3,4]])
y = np.array([[5,6],[7,8]])

v = np.array([9,10])
w = np.array([11, 12])

# 向量内积，两种写法的结果均为 219
print(v.dot(w))
print(np.dot(v, w))

# 矩阵与向量相乘，两种写法均得到一维数组 [29 67]
print(x.dot(v))
print(np.dot(x, v))

# 矩阵与矩阵相乘，两种写法均得到以下二维数组
# [[19 22]
# [43 50]]
print(x.dot(y))
print(np.dot(x, y))
```

NumPy 提供了许多在数组上执行计算的实用函数，其中一个特别常用的函数是 `sum`。

```python
import numpy as np

x = np.array([[1,2],[3,4]])

print(np.sum(x))  # 对所有元素求和，输出 "10"
print(np.sum(x, axis=0))  # 对每一列求和，输出 "[4 6]"
print(np.sum(x, axis=1))  # 对每一行求和，输出 "[3 7]"
```NumPy 提供的数学函数完整列表见[参考文档](http://docs.scipy.org/doc/numpy/reference/routines.math.html)。

除了对数组进行数学运算，我们还经常需要改变数组的形状或调整数据的排列方式。一个简单例子是矩阵转置，直接访问数组对象的 `T` 属性即可。

```python
import numpy as np

x = np.array([[1,2], [3,4]])
print(x)    # 输出 "[[1 2]
            # [3 4]]"
print(x.T)  # 输出 "[[1 3]
            # [2 4]]"

# 注意，一维数组转置后保持不变
v = np.array([1,2,3])
print(v)    # 输出 "[1 2 3]"
print(v.T)  # 输出 "[1 2 3]"
```NumPy 还提供了许多操作数组的函数，完整列表见[参考文档](http://docs.scipy.org/doc/numpy/reference/routines.array-manipulation.html)。


<a name='numpy-broadcasting'></a>

<a id="broadcasting"></a>

### 广播

广播（broadcasting）让 NumPy 能对形状不同的数组进行算术运算。常见的情形是有一大一小两个数组，需要反复使用较小的数组，对较大的数组执行某种运算。

例如，要给矩阵的每一行加上同一个向量，可以这样写。

```python
import numpy as np

# 给矩阵 x 的每一行加上向量 v，
# 将结果存入矩阵 y
x = np.array([[1,2,3], [4,5,6], [7,8,9], [10, 11, 12]])
v = np.array([1, 0, 1])
y = np.empty_like(x)   # 创建一个与 x 形状相同、元素尚未初始化的矩阵

# 显式循环，给矩阵 x 的每一行加上向量 v
for i in range(4):
    y[i, :] = x[i, :] + v

# 现在 y 的内容如下
# [[ 2  2  4]
# [ 5  5  7]
# [ 8  8 10]
# [11 11 13]]
print(y)
```

这种方法可行，但当矩阵 `x` 很大时，直接在 Python 中写循环可能很慢。给 `x` 的每一行加上向量 `v`，相当于把多份 `v` 纵向堆叠成矩阵 `vv`，再对 `x` 和 `vv` 逐元素求和。代码如下。

```python
import numpy as np

# 给矩阵 x 的每一行加上向量 v，
# 将结果存入矩阵 y
x = np.array([[1,2,3], [4,5,6], [7,8,9], [10, 11, 12]])
v = np.array([1, 0, 1])
vv = np.tile(v, (4, 1))   # 将 v 的四份副本纵向堆叠
print(vv)                 # 输出 "[[1 0 1]
                          # [1 0 1]
                          # [1 0 1]
                          # [1 0 1]]"
y = x + vv  # 将 x 和 vv 逐元素相加
print(y)  # 输出 "[[ 2  2  4
          # [ 5  5  7]
          # [ 8  8 10]
          # [11 11 13]]"
```

借助 NumPy 的广播机制，无须实际创建多份 `v` 就能完成这项计算。看看下面的写法。

```python
import numpy as np

# 给矩阵 x 的每一行加上向量 v，
# 将结果存入矩阵 y
x = np.array([[1,2,3], [4,5,6], [7,8,9], [10, 11, 12]])
v = np.array([1, 0, 1])
y = x + v  # 通过广播给 x 的每一行加上 v
print(y)  # 输出 "[[ 2  2  4]
          # [ 5  5  7]
          # [ 8  8 10]
          # [11 11 13]]"
```

即使 `x` 的形状是 `(4, 3)`，而 `v` 的形状是 `(3,)`，也能执行 `y = x + v`。这是广播的作用。计算效果相当于先把 `v` 扩展成形状为 `(4, 3)` 的数组，每一行都是 `v` 的副本，再逐元素相加。

两个数组按以下规则进行广播。

1. 如果两个数组的维数不同，就在维数较少的那个形状左侧补 1，直到两个形状的长度相同。
2. 对于同一个轴，如果两边长度相等，或者其中一边长度为 1，就称它们在这个轴上兼容。
3. 只有所有轴都兼容，两个数组才能一起广播。
4. 对于这里各轴长度均为正的数组，结果形状取各对应轴长度的较大值。
5. 如果某个轴在一个数组中长度为 1，在另一个数组中长度大于 1，计算时前者在该轴上的元素就像被重复复制了一样。

> 译注：更一般地，长度为 1 的轴会匹配另一边的长度，包括 0。广播通常不需要真的复制数据。

如果还不够直观，可以参考[官方文档中的说明](http://docs.scipy.org/doc/numpy/user/basics.broadcasting.html)或[另一篇广播讲解](https://scipy.github.io/old-wiki/pages/EricsBroadcastingDoc)。


NumPy 的*通用函数*（universal function，简称 ufunc）支持广播。完整列表见[参考文档](http://docs.scipy.org/doc/numpy/reference/ufuncs.html#available-ufuncs)。

下面是广播的一些应用。

```python
import numpy as np

# 计算向量的外积
v = np.array([1,2,3])  # v 的形状为 (3,)
w = np.array([4,5])    # w 的形状为 (2,)
# 为了计算外积，先把 v 变为
# 形状为 (3, 1) 的列向量，再与 w 广播运算，得到
# 形状为 (3, 2) 的结果，即 v 和 w 的外积
# [[ 4  5]
# [ 8 10]
# [12 15]]
print(np.reshape(v, (3, 1)) * w)

# 给矩阵的每一行加上一个向量
x = np.array([[1,2,3], [4,5,6]])
# x 的形状为 (2, 3)，v 的形状为 (3,)，两者广播到 (2, 3)，
# 结果为下面的矩阵
# [[2 4 6]
# [5 7 9]]
print(x + v)

# 给矩阵的每一列加上一个向量
# x 的形状为 (2, 3)，w 的形状为 (2,)。
# 将 x 转置后，形状变为 (3, 2)，此时可
# 与 w 广播运算得到形状为 (3, 2) 的结果。再次转置，
# 最终得到形状为 (2, 3) 的结果，相当于对矩阵 x
# 即给每一列加上向量 w，得到如下矩阵
# [[ 5  6  7]
# [ 9 10 11]]
print((x.T + w).T)
# 另一种方法是将 w 变为形状为 (2, 1) 的列向量，
# 这样就能直接与 x 广播运算，得到相同的
# 结果。
print(x + np.reshape(w, (2, 1)))

# 矩阵乘以常数
# x 的形状为 (2, 3)。NumPy 将标量视作形状为 () 的数组，
# 两者可广播到 (2, 3)，得到
# 下面的数组
# [[ 2  4  6]
# [ 8 10 12]]
print(x * 2)
```

广播通常能让代码更简洁，运行得更快。适合使用广播的地方，尽量利用这一机制。

<a id="numpy-documentation"></a>

### NumPy 文档

这篇概览介绍了 NumPy 中许多重要的知识点，但并未涵盖所有内容。更多细节请查阅 [NumPy 参考文档](http://docs.scipy.org/doc/numpy/reference/)。

<a name='scipy'></a>

<a id="scipy"></a>

## SciPy

NumPy 提供了高性能的多维数组，以及计算和操作数组的基本工具。[SciPy](http://docs.scipy.org/doc/scipy/reference/) 在此基础上提供了大量处理 NumPy 数组的函数，适用于不同的科学计算和工程场景。

熟悉 SciPy 的好方法是[浏览文档](http://docs.scipy.org/doc/scipy/reference/index.html)。下面重点介绍几项可能对本课程有用的功能。

<a name='scipy-image'></a>

<a id="image-operations"></a>

### 图像操作

原课程使用 SciPy 的基础图像处理函数，将磁盘上的图像读入 NumPy 数组，把数组保存为图像，以及调整图像大小。下面的例子演示了这些操作。

> **本地运行**　旧版 SciPy 图像接口已经移除。下面使用 Pillow。请在仓库内运行，代码会向上查找 `assets/cat.jpg`。图片保存在内存中，不会覆盖课程原图。

```python
import numpy as np
from PIL import Image

# 将 JPEG 图像读入 NumPy 数组
from pathlib import Path
image_path = next((p / 'assets' / 'cat.jpg' for p in (Path.cwd(), *Path.cwd().parents)
                   if (p / 'assets' / 'cat.jpg').is_file()), None)
if image_path is None:
    raise FileNotFoundError('请在 CS231n 仓库内运行。')
with Image.open(image_path) as original:
    img = np.asarray(original.convert('RGB'))
print(img.dtype, img.shape)  # 输出 "uint8 (400, 248, 3)"

# 可以对每个颜色通道分别乘以
# 不同的常数来调整色调。图像形状为 (400, 248, 3)，
# 将它乘以形状为 (3,) 的数组 [1, 0.95, 0.9]。
# 根据 NumPy 的广播规则，红色通道保持不变，
# 绿色和蓝色通道的缩放系数
# 分别为 0.95 和 0.9。
img_tinted = img * [1, 0.95, 0.9]

# 将调色后的图像缩放到 300 × 300 像素。
img_tinted = Image.fromarray(np.clip(img_tinted, 0, 255).astype(np.uint8)).resize((300, 300))

print(img_tinted.size)  # (300, 300)
# 如果需要保存副本，可取消下一行的注释。请先确认目标文件名未被占用。
# img_tinted.save("my_cat_tinted.jpg")
```

<div class='fig figcenter fighighlight'>
  <img src='../../assets/cat.jpg'>
  <img src='../../assets/cat_tinted.jpg'>
  <div class='figcaption'>
    左图为原图。
    右图为调色并调整尺寸后的图像。
  </div>
</div>

<a name='scipy-matlab'></a>

<a id="matlab-files"></a>

### MATLAB 文件

可以用 `scipy.io.loadmat` 读取 MATLAB 文件，用 `scipy.io.savemat` 写入 MATLAB 文件。更多信息见[文档](http://docs.scipy.org/doc/scipy/reference/io.html)。

<a name='scipy-dist'></a>

<a id="distance-between-points"></a>

### 点之间的距离

SciPy 提供了一些实用函数，用于计算点集中的点之间的距离。

`scipy.spatial.distance.pdist` 计算同一个点集中每一对不同点之间的距离。

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform

# 创建以下数组，每一行表示二维空间中的一个点
# [[0 1]
# [1 0]
# [2 0]]
x = np.array([[0, 1], [1, 0], [2, 0]])
print(x)

# 计算 x 中任意两行之间的欧氏距离。
# d[i, j] 是 x[i, :] 和 x[j, :] 之间的欧氏距离，
# 得到如下数组 d
# [[ 0.          1.41421356  2.23606798]
# [ 1.41421356  0.          1.        ]
# [ 2.23606798  1.          0.        ]]
d = squareform(pdist(x, 'euclidean'))
print(d)
```该函数的详细说明见[文档](http://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.pdist.html)。

类似的函数 `scipy.spatial.distance.cdist` 计算两个点集之间的两两距离，每对点分别取自两个集合。详见[文档](http://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html)。

<a name='matplotlib'></a>

<a id="matplotlib"></a>

## Matplotlib

[Matplotlib](http://matplotlib.org/) 是一个绘图库。本节简要介绍 `matplotlib.pyplot` 模块。它提供了一套类似于 MATLAB 的绘图系统。

<a name='matplotlib-plotting'></a>

<a id="plotting"></a>

### 绘图

`matplotlib.pyplot` 中最重要的函数是 `plot`，用于绘制二维数据。先看一个简单的例子。

```python
import numpy as np
import matplotlib.pyplot as plt

# 计算正弦曲线上各点的 x、y 坐标
x = np.arange(0, 3 * np.pi, 0.1)
y = np.sin(x)

# 使用 Matplotlib 绘制这些点
plt.plot(x, y)
plt.show()  # 在脚本中调用 plt.show() 显示图形。
```

运行这段代码会得到下图。

<div class='fig figcenter fighighlight'>
  <img src='../../assets/sine.png'>
</div>

再多写几行代码，就能同时绘制多条曲线，并加上标题、图例和坐标轴标签。

```python
import numpy as np
import matplotlib.pyplot as plt

# 计算正弦和余弦曲线上各点的 x、y 坐标
x = np.arange(0, 3 * np.pi, 0.1)
y_sin = np.sin(x)
y_cos = np.cos(x)

# 使用 Matplotlib 绘制这些点
plt.plot(x, y_sin)
plt.plot(x, y_cos)
plt.xlabel('x axis label')
plt.ylabel('y axis label')
plt.title('Sine and Cosine')
plt.legend(['Sine', 'Cosine'])
plt.show()
```
<div class='fig figcenter fighighlight'>
  <img src='../../assets/sine_cosine.png'>
</div>

更多关于 `plot` 的用法见[文档](http://matplotlib.org/api/pyplot_api.html#matplotlib.pyplot.plot)。

<a name='matplotlib-subplots'></a>

<a id="subplots"></a>

### 子图

使用 `subplot` 函数，可以在同一张图中划分多个绘图区，分别绘制不同的内容。下面是一个例子。

```python
import numpy as np
import matplotlib.pyplot as plt

# 计算正弦和余弦曲线上各点的 x、y 坐标
x = np.arange(0, 3 * np.pi, 0.1)
y_sin = np.sin(x)
y_cos = np.cos(x)

# 创建两行一列的子图网格，
# 并选中第一个子图。
plt.subplot(2, 1, 1)

# 绘制第一幅子图
plt.plot(x, y_sin)
plt.title('Sine')

# 选中第二个子图并绘制曲线。
plt.subplot(2, 1, 2)
plt.plot(x, y_cos)
plt.title('Cosine')

# 显示图形。
plt.show()
```

<div class='fig figcenter fighighlight'>
  <img src='../../assets/sine_cosine_subplot.png'>
</div>

关于 `subplot` 函数的更多用法，请查阅[文档](http://matplotlib.org/api/pyplot_api.html#matplotlib.pyplot.subplot)。

<a name='matplotlib-images'></a>

<a id="images"></a>

### 图像

使用 `imshow` 可以显示图像。下面是一个例子。

```python
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from pathlib import Path
image_path = next((p / 'assets' / 'cat.jpg' for p in (Path.cwd(), *Path.cwd().parents)
                   if (p / 'assets' / 'cat.jpg').is_file()), None)
if image_path is None:
    raise FileNotFoundError('请在 CS231n 仓库内运行。')
with Image.open(image_path) as original:
    img = np.asarray(original.convert('RGB'))
img_tinted = img * [1, 0.95, 0.9]

# 显示原图
plt.subplot(1, 2, 1)
plt.imshow(img)

# 显示调色后的图像
plt.subplot(1, 2, 2)

# 使用 imshow 时要留意数据类型。
# 若传入非 uint8 数据，显示效果可能异常。为此，
# 在显示前将图像显式转换成 uint8 类型。
plt.imshow(np.uint8(img_tinted))
plt.show()
```

<div class='fig figcenter fighighlight'>
  <img src='../../assets/cat_tinted_imshow.png'>
</div>

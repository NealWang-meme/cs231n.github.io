# 减轻过拟合

[英文原文](convnet-tips.md) · [学习目录](学习路线.zh-CN.md)

## 先看两条曲线

训练损失持续下降，验证损失却开始回升时，可以优先检查过拟合。先核对数据划分、标签以及训练和评估模式，再逐项比较增强或正则化方法。

### 数据增强

- 原稿示例使用沿 x 轴翻转（上下翻转）。只使用不会改变任务标签的变换，例如风景图通常可以左右翻转，包含文字的标牌则要谨慎。
- 在原图上随机裁剪或缩放。
- 随机扰动图像颜色。

### Dropout

Dropout 对卷积层同样有效。网络早期卷积层的参数量往往少于后面的全连接层，因此在这些早期卷积层之前通常采用较低的丢弃概率。

对训练图像应用随机变换。验证和测试通常用固定的预处理，以便比较不同模型。如果做检测或分割，还要同步变换边界框或掩码。

### 现场检查

```python
import torch
from torch import nn

x = torch.ones(16)
layer = nn.Dropout(p=0.5)
layer.train()
print("训练时随机丢弃并缩放", layer(x))
layer.eval()
print("评估时保持原值", layer(x))
assert torch.equal(layer(x), x)
```

`model.eval()` 会改变 Dropout 等层的行为。`torch.no_grad()` 控制是否记录用于求导的操作。只调用后者不会把网络切换到评估模式。

[回到 PyTorch 实践](pytorch.zh-CN.ipynb) · [继续学习 RNN](rnn.zh-CN.md)

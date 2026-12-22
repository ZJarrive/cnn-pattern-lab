# CNN 图案识别实验室

[在线演示](https://zjarrive.github.io/cnn-pattern-lab/)

观察卷积层在含随机噪声的 24×24 图像中学习不同方向的线条。

## 论文与方案

参考 [LeCun 等，Gradient-Based Learning Applied to Document Recognition (1998)](https://bottou.org/papers/lecun-98h)。本项目以 LeNet 的卷积、池化和全连接思想为基础，针对 24×24 合成图案调整输入尺寸、激活函数及分类头。

独立训练集和测试集由固定随机种子生成。图像包含垂直线、水平线或对角线，位置随机且叠加噪声，训练网络完成三分类。

模型流程：灰度图像 → 卷积 6 通道 → 平均池化 → 卷积 16 通道 → 平均池化 → 全连接分类

## 安装与训练

```bash
python -m pip install -r requirements.txt
python train.py
```

脚本使用 CPU 和固定随机种子，按批训练、在独立测试集评估，并导出 results.json。结果包含损失、准确率、实际预测样本以及可视化数据。

## 网页演示

运行 `python -m http.server 8080`，访问 http://localhost:8080 。页面读取真实的训练输出，可以选择测试样本，查看结构、预测和损失。也支持 GitHub Pages。

本项目为论文核心结构的教学实现，实验数据和任务采用可复现的合成样例。


## 实测结果

合成独立测试集：240 个样本。准确率 100.0%。训练样本 1200 个，共 5 轮；完整记录见 results.json。


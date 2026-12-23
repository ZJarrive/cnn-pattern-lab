# CNN 图案识别实验室 · CNN Pattern Lab

[![CI](https://github.com/ZJarrive/cnn-pattern-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ZJarrive/cnn-pattern-lab/actions/workflows/ci.yml) · [版本记录 / Releases](https://github.com/ZJarrive/cnn-pattern-lab/releases) · [反馈 / Issues](https://github.com/ZJarrive/cnn-pattern-lab/issues/new/choose)

[在线演示 · Live demo](https://zjarrive.github.io/cnn-pattern-lab/) · [训练代码 · Source](train.py) · [示例数据 · Results](results.json) · [贡献指南 · Contributing](CONTRIBUTING.md)

在含噪声的 24 × 24 灰度图上训练卷积网络，观察垂直、水平和对角线条如何影响首层特征。

Train a small convolutional model to classify noisy 24 × 24 grayscale images and inspect its response to vertical, horizontal and diagonal strokes.

## 从一个样本开始 / Explore a sample

切换测试样本，对照左侧输入图和右侧首个卷积通道的输出。找到方向不同的两张图，比较高亮区域与分类概率。

Switch between examples and compare the input on the left with the first feature channel on the right. Pick two different stroke directions and compare their bright regions and predicted probabilities.

## 本地运行 / Run locally

仅浏览演示时，在仓库根目录启动静态服务器，打开 [本地演示](http://127.0.0.1:8080/)。页面直接读取随仓库提供的 `results.json`。

To explore the bundled results, run this command in the repository root and open [the local demo](http://127.0.0.1:8080/).

```sh
python -m http.server 8080 --bind 127.0.0.1
```

## 训练与测试 / Train and test

已在 Python 3.11 和 CPU 版 PyTorch 上验证。激活虚拟环境后运行下列命令。样本由脚本本地生成。

Tested on Python 3.11 with CPU PyTorch. Activate a virtual environment and run these commands. The script generates data locally.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

运行 `python train.py` 会按默认轮数重新生成演示文件 `results.json`，刷新页面即可查看。模型初始化和批次打乱使用种子 42，训练集和测试集分别使用种子 1 和 2。不同环境下浮点结果可能有微小差异。

Run `python train.py` to replace `results.json` using the default epoch count, then refresh the page. Initialization and shuffling use seed 42. Training and evaluation data use seeds 1 and 2 respectively. Floating-point values may vary by environment.

## 模型与结果 / Model and results

每张图以 0 到 0.25 的均匀噪声为背景，其上叠加亮度增量为 0.75、宽度为 3 像素的线条。标签 0、1、2 分别代表垂直、水平、对角。两层 5 × 5 卷积分别产生 6 和 16 个通道，每层使用 ReLU 和平均池化。最终的 16 × 4 × 4 特征经全连接层映射为三类概率。

Each image combines uniform noise in [0, 0.25) with a three-pixel-wide stroke adding 0.75. Labels 0, 1 and 2 mean vertical, horizontal and diagonal. Two 5 × 5 convolutions with 6 and 16 channels use ReLU and average pooling. A fully connected classifier reads the final 16 × 4 × 4 feature map.

| 指标 / Metric | 随仓库提供的训练结果 / Bundled run |
| --- | ---: |
| 训练样本 / Training examples | 1200 |
| 测试样本 / Test examples | 240 |
| 参数量 / Parameters | 43831 |
| 训练轮数 / Epochs | 5 |
| 图像分类准确率 / image accuracy | 100.0% |

每个样本的 `image` 和 `feature` 都是 24 × 24 数组。后者保存第一层卷积经 ReLU 后的第一个通道。该视图只展示六个通道中的一个，完整分类还使用后续网络。

Each example contains two 24 × 24 arrays. `image` holds the input and `feature` holds channel 0 after the first convolution and ReLU. The classifier also depends on the other channels and subsequent layers.

### 适用范围 / Scope

训练和测试使用相同的绘制规则。该准确率只反映三类合成线条的区分能力，未评估真实手写数字或文档图片。

Training and test examples share the same drawing rules. The score covers three synthetic stroke classes. Real handwriting and scanned documents have not been evaluated.

## 论文参考 / Reference

[LeCun et al. (1998), Gradient-Based Learning Applied to Document Recognition](https://bottou.org/papers/lecun-98h)

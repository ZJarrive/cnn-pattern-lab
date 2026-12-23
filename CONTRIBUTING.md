# 参与贡献 / Contributing

## 反馈问题 / Report a problem

请附上可复现步骤、Python 和 PyTorch 版本，或浏览器名称及视口宽度。涉及预测差异时，请注明输入样本编号、线条方向和出现异常的像素区域。

Include reproduction steps, Python and PyTorch versions or browser and viewport size. For prediction issues include the sample index, stroke direction and affected pixel region.

## 适合尝试的改进 / Where to start

可以增加对噪声强度的对照实验，或提供首层通道选择器。调整图案生成时，确保各方向和偏移量下的线条都完整，记录训练和测试使用的噪声区间。

Useful experiments include evaluating stronger noise and selecting different first-layer channels. Check that all strokes remain intact at every offset and record the noise ranges used for training and testing.

## 验证改动 / Check your change

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

测试覆盖线条方向、边界像素、固定种子与卷积池化形状，也会实际训练两轮并验证导出的数据。实验期间请使用 `--output` 指定单独文件。如需更新公开样本，请按默认参数运行 `python train.py`，并在 PR 中记录环境、修改原因和指标变化。修改图表后请按 [README](README.md) 启动演示，切换样本并检查手机窄屏显示。

Tests cover stroke orientation, edge pixels, seeded generation and convolutional shapes. They also train for two epochs and validate the exported data. Use `--output` to keep experimental results separate. To update the published sample, run `python train.py` with defaults and describe the environment, rationale and metric changes in the pull request. For presentation changes, follow the [README](README.md) to serve the demo, switch samples and check a narrow viewport.

## 版本发布 / Releases

维护者在 [CHANGELOG.md](CHANGELOG.md) 中为新版本增加形如 `## v0.1.0` 的小节，并同步更新仓库中的版本号。主分支检查通过后，在对应提交上推送 `vX.Y.Z` 标签。GitHub Actions 会为标签重新测试，成功后将该小节作为 GitHub Release 说明。

Maintainers add a matching section to the changelog, update any package version, and tag the tested commit with `vX.Y.Z`. The tag workflow runs the tests again before publishing the release notes.

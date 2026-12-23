const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
let result;
function probabilities(names, values) {
  const group = node("div");
  names.forEach((name, index) => {
    const row = node("div", undefined, "probability"),
      track = node("div", undefined, "track"),
      fill = node("i");
    fill.style.width = (values[index] * 100).toFixed(1) + "%";
    track.append(fill);
    row.append(
      node("span", name),
      track,
      node("b", (values[index] * 100).toFixed(1) + "%"),
    );
    group.append(row);
  });
  return group;
}
function drawLoss(values) {
  const max = Math.max(...values, 0.001);
  $("loss").replaceChildren(
    ...values.map((loss, index) => {
      const bar = node("div", undefined, "loss-bar");
      bar.style.height = Math.max(3, (loss / max) * 100) + "%";
      bar.title = "轮次 " + (index + 1) + "：" + loss.toFixed(4);
      return bar;
    }),
  );
  $("loss-label").textContent =
    "第 1 轮 " +
    values[0].toFixed(4) +
    " → 第 " +
    values.length +
    " 轮 " +
    values.at(-1).toFixed(4);
}
function render() {
  const sample = result.examples[Number($("sample").value || 0)];
  const box = $("example");
  box.replaceChildren();
  renderSample(sample, box);
}
async function main() {
  try {
    const response = await fetch("./results.json");
    if (!response.ok) throw new Error("未找到训练结果");
    result = await response.json();
    $("train").textContent = result.train_samples.toLocaleString();
    $("test").textContent = result.test_samples.toLocaleString();
    $("parameters").textContent = result.parameters.toLocaleString();
    $("accuracy").textContent = (result.accuracy * 100).toFixed(1) + "%";
    result.examples.forEach((_, index) => {
      const option = node("option", "测试样本 " + (index + 1));
      option.value = index;
      $("sample").append(option);
    });
    drawLoss(result.loss);
    $("sample").addEventListener("change", render);
    render();
    $("loading").hidden = true;
    $("results").hidden = false;
  } catch (error) {
    $("loading").textContent = "无法读取训练结果：" + error.message;
    $("loading").classList.add("error");
  }
}
function pixels(matrix) {
  const grid = node("div", undefined, "image-grid"),
    max = Math.max(1, ...matrix.flat());
  matrix.forEach((row) =>
    row.forEach((value) => {
      const pixel = node("i");
      const level = Math.round((255 * Math.max(0, value)) / max);
      pixel.style.background = "rgb(" + level + "," + level + "," + level + ")";
      grid.append(pixel);
    }),
  );
  return grid;
}
function renderSample(sample, box) {
  const labels = ["垂直线", "水平线", "对角线"];
  const images = node("div", undefined, "images"),
    left = node("div"),
    right = node("div");
  left.append(node("span", "原始输入", "small-label"), pixels(sample.image));
  right.append(
    node("span", "首层卷积第 1 通道", "small-label"),
    pixels(sample.feature),
  );
  images.append(left, right);
  box.append(
    images,
    node(
      "p",
      "真实：" +
        labels[sample.target] +
        " · 预测：" +
        labels[sample.prediction],
      sample.target === sample.prediction ? "correct" : "incorrect",
    ),
    probabilities(labels, sample.probabilities),
  );
}
main();

/** 读取历史扩散训练曲线，绘制种子切换、全程与末段放大视图。 */
import { svgElement } from "./svg.js";

const chart = document.getElementById("curve");
const lossFormat = new Intl.NumberFormat("en", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

/** 组织种子按钮、时间范围和图形容器，并绘制默认选中的曲线。 */
function drawCurves(curves) {
  const legend = document.createElement("div");
  legend.className = "curve-control-row";
  const controls = document.createElement("div");
  controls.className = "chart-controls";
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "选择要突出显示的扩散种子");
  const value = document.createElement("span");
  value.className = "curve-value";
  value.setAttribute("aria-live", "polite");
  legend.append(controls, value);

  const range = document.createElement("div");
  range.className = "chart-controls curve-range";
  range.setAttribute("role", "group");
  range.setAttribute("aria-label", "训练曲线的时间范围");
  const plot = svgElement("svg", { viewBox: "0 0 520 217", role: "img" });
  let activeSeed = curves[0].seed;
  let tail = false;

  const seedButtons = curves.map(({ seed }) => addButton(controls, "种子 " + seed, () => {
    activeSeed = seed;
    render();
  }));
  const fullRange = addButton(range, "全程", () => { tail = false; render(); });
  const tailRange = addButton(range, "最后 10,000 步", () => { tail = true; render(); });

  /** 按当前种子及时间范围更新选中状态、指标文字和 SVG 曲线。 */
  function render() {
    seedButtons.forEach((button, index) => {
      button.setAttribute("aria-pressed", curves[index].seed === activeSeed);
    });
    fullRange.setAttribute("aria-pressed", !tail);
    tailRange.setAttribute("aria-pressed", tail);
    const active = curves.find(({ seed }) => seed === activeSeed);
    const [step, loss] = active.points.at(-1);
    value.textContent = step.toLocaleString("en") + " 步 · " + lossFormat.format(loss);
    plot.replaceChildren(svgElement("title", {}, "种子 " + activeSeed + "，第 " + step + " 步验证去噪损失 " + lossFormat.format(loss)));
    drawPlot(plot, curves, activeSeed, tail);
  }

  chart.replaceChildren(range, legend, plot);
  render();
}

/** 创建按钮、绑定给定回调并加入指定控制组。 */
function addButton(group, label, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", onClick);
  group.append(button);
  return button;
}

/** 按所选时间范围计算坐标轴、刻度和各随机种子的曲线。 */
function drawPlot(plot, curves, activeSeed, tail) {
  const maxStep = Math.max(...curves.map(({ points }) => points.at(-1)[0]));
  const minStep = tail ? Math.max(0, maxStep - 10000) : 0;
  const series = curves.map(({ seed, points }) => ({ seed, points: points.filter(([step]) => step >= minStep) }));
  const losses = series.flatMap(({ points }) => points.map(([, loss]) => loss));
  const unit = tail ? .001 : .05;
  const minLoss = tail ? Math.floor(Math.min(...losses) / unit) * unit : 0;
  const maxLoss = Math.max(minLoss + unit, Math.ceil(Math.max(...losses) / unit) * unit);
  /** 把训练步数映射为横坐标。 */
  const x = (step) => 48 + 454 * (step - minStep) / (maxStep - minStep);
  /** 把验证损失映射为纵坐标。 */
  const y = (loss) => 171 - 145 * (loss - minLoss) / (maxLoss - minLoss);
  const ticks = tail ? 4 : 5;
  for (let i = 0; i <= ticks; i++) {
    const loss = minLoss + (maxLoss - minLoss) * i / ticks;
    plot.append(svgElement("line", { x1: 48, x2: 502, y1: y(loss), y2: y(loss), class: "gridline" }));
    plot.append(svgElement("text", { x: 41, y: y(loss) + 4, "text-anchor": "end" }, loss.toFixed(tail ? 4 : 2)));
  }
  const intervals = tail ? 2 : 3;
  for (let i = 0; i <= intervals; i++) {
    const step = Math.round(minStep + (maxStep - minStep) * i / intervals);
    plot.append(svgElement("text", { x: x(step), y: 189, "text-anchor": "middle" }, step ? step / 1000 + "k" : "0"));
  }
  plot.append(svgElement("text", { x: 275, y: 210, "text-anchor": "middle" }, "训练步数"));
  series.sort((a, b) => Number(a.seed === activeSeed) - Number(b.seed === activeSeed));
  for (const { seed, points } of series) {
    if (!points.length) continue;
    const active = seed === activeSeed;
    const coordinates = points.map(([step, loss]) => x(step) + "," + y(loss)).join(" ");
    plot.append(svgElement("polyline", {
      points: coordinates, fill: "none", stroke: active ? "#405cdb" : "#aab6cd",
      "stroke-width": active ? 2.2 : 1.15, "stroke-linejoin": "round",
      "stroke-linecap": "round", "vector-effect": "non-scaling-stroke",
    }));
    if (active) {
      const [step, loss] = points.at(-1);
      plot.append(svgElement("circle", { cx: x(step), cy: y(loss), r: 3, fill: "#405cdb" }));
    }
  }
}


try {
  const response = await fetch("/api/diffusion-curves");
  if (!response.ok) throw new Error("Curve request failed");
  const { curves } = await response.json();
  if (!curves.length) {
    chart.textContent = "这个 WSL 环境暂时没有扩散 CSV。已汇总的数字可在下方实验报告查看。";
  } else {
    drawCurves(curves);
  }
} catch {
  chart.textContent = "暂时无法读取训练曲线。刷新重试，或查看下方实验报告。";
} finally {
  chart.setAttribute("aria-busy", "false");
}

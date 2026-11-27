/** 绘制学习网站的架构节点与连线，控制逐步播放、路线切换和节点详情。 */
import { diagrams, edgeColors, frame } from "./graph-data.js";
import { svgElement } from "./svg.js";

/** 按编号读取架构页面需要的 DOM 元素。 */
const element = (id) => document.getElementById(id);
const canvas = element("canvas");
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const play = element("play");
const previous = element("prev");
const next = element("next");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let diagram;
let step;
let timer;
let wireLayer;
let packet;
let nodeButtons = new Map();
let edgeViews = [];

/** 构造指定颜色的 SVG 箭头，供架构连线引用。 */
function marker(id, color) {
  const item = svgElement("marker", {
    id, viewBox: "0 0 8 8", refX: 7.5, refY: 4,
    markerWidth: 6, markerHeight: 6, orient: "auto",
  });
  item.append(svgElement("path", { d: "M0 0L8 4L0 8Z", fill: color }));
  return item;
}

/** 创建可点击的架构节点，填入标题、图示并绑定详情选择。 */
function buildNode(node) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = node.planned ? "node planned" : "node";
  button.dataset.tone = node.tone;
  button.style.left = node.x / frame.width * 100 + "%";
  button.style.top = node.y / frame.height * 100 + "%";
  button.style.width = node.width / frame.width * 100 + "%";
  button.style.height = frame.nodeHeight / frame.height * 100 + "%";
  const title = document.createElement("strong");
  const meta = document.createElement("small");
  const copy = document.createElement("span");
  copy.className = "node-copy";
  title.textContent = node.title;
  meta.textContent = node.meta;
  copy.append(title, meta);
  if (node.tokens) {
    const strip = document.createElement("span");
    strip.className = "token-strip";
    strip.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 5; i++) strip.append(document.createElement("i"));
    copy.append(strip);
  }
  if (node.thumb) {
    const thumb = document.createElement("img");
    thumb.className = "node-thumb";
    thumb.src = node.thumb;
    thumb.alt = "";
    button.append(thumb);
  }
  button.append(copy);
  button.addEventListener("click", () => {
    stop();
    select(diagram.order.indexOf(node.id));
  });
  nodeButtons.set(node.id, button);
  return button;
}

/** 切换路线，重建区域、节点和连线，并从第一个节点开始讲解。 */
function setMode(mode) {
  stop();
  diagram = diagrams[mode];
  for (const button of modeButtons) button.setAttribute("aria-pressed", button.dataset.mode === mode);
  element("mode-status").textContent = diagram.status;
  element("mode-note").textContent = diagram.note;
  element("mode-topic").href = "/learn/" + diagram.topic + "/";
  nodeButtons = new Map();
  packet = null;
  wireLayer = svgElement("svg", { class: "wires", viewBox: `0 0 ${frame.width} ${frame.height}`, "aria-hidden": "true" });
  const defs = svgElement("defs");
  for (const [tone, color] of Object.entries(edgeColors)) defs.append(marker("arrow-" + tone, color));
  defs.append(marker("active-arrow", "#405cdb"));
  wireLayer.append(defs);
  for (const { x, y, width, height, title, tone } of diagram.panels) {
    wireLayer.append(svgElement("rect", { x, y, width, height, rx: 10, class: "diagram-region " + tone }));
    wireLayer.append(svgElement("text", { x: x + 15, y: y - 12, class: "stage-label" }, title));
  }
  edgeViews = diagram.edges.map((edge) => {
    const path = svgElement("path", { d: edge.d, class: edge.planned ? "wire planned" : "wire" });
    const label = edge.label
      ? svgElement("text", { x: edge.x, y: edge.y, class: "wire-label", "text-anchor": "middle" }, edge.label)
      : null;
    path.style.setProperty("--wire-color", edgeColors[edge.tone]);
    label?.style.setProperty("--wire-color", edgeColors[edge.tone]);
    wireLayer.append(path);
    return { edge, path, label };
  });
  for (const { label } of edgeViews) if (label) wireLayer.append(label);
  canvas.replaceChildren(wireLayer, ...diagram.nodes.map(buildNode));
  canvas.parentElement.scrollLeft = 0;
  select(0);
}

/** 把当前节点滚动到可见区域，兼顾移动端横向画布。 */
function revealNode(button) {
  const viewport = canvas.parentElement;
  const left = button.offsetLeft;
  if (left < viewport.scrollLeft || left + button.offsetWidth > viewport.scrollLeft + viewport.clientWidth) {
    viewport.scrollTo({
      left: left - (viewport.clientWidth - button.offsetWidth) / 2,
      behavior: reducedMotion.matches ? "instant" : "smooth",
    });
  }
}

/** 选中指定传播步骤，更新连线、高亮和输入输出说明。 */
function select(index, reveal = false) {
  step = index;
  const id = diagram.order[index];
  const node = diagram.nodes.find((entry) => entry.id === id);
  for (const [key, button] of nodeButtons) button.setAttribute("aria-pressed", key === id);
  const earlier = diagram.order.slice(0, index);
  const incoming = diagram.edges.filter((edge) => edge.to === id && earlier.includes(edge.from));
  const arriving = incoming.find((edge) => edge.from === earlier.at(-1)) ?? incoming[0];
  for (const { edge, path, label } of edgeViews) {
    const active = edge === arriving || edge.from === id;
    path.classList.toggle("active", active);
    path.setAttribute("marker-end", active ? "url(#active-arrow)" : `url(#arrow-${edge.tone})`);
    label?.classList.toggle("active", active);
  }
  packet?.remove();
  if (reveal && arriving && !reducedMotion.matches) {
    packet = svgElement("circle", { r: 3.1, fill: "#405cdb" });
    packet.append(svgElement("animateMotion", { dur: "0.62s", path: arriving.d, fill: "freeze" }));
    wireLayer.append(packet);
  }
  element("node-step").textContent = "节点 " + (index + 1) + " / " + diagram.order.length;
  element("node-title").textContent = node.title;
  element("node-body").textContent = node.body;
  element("node-in").textContent = node.input;
  element("node-out").textContent = node.output;
  element("node-topic").href = "/learn/" + node.topic + "/";
  previous.disabled = step === 0;
  next.disabled = step === diagram.order.length - 1;
  if (reveal) revealNode(nodeButtons.get(id));
}

/** 停止架构传播动画并恢复播放按钮文字。 */
function stop() {
  clearInterval(timer);
  timer = undefined;
  play.textContent = "播放";
}

/** 推进一个传播步骤，到达末尾时结束动画。 */
function advance() {
  if (step >= diagram.order.length - 1) return;
  select(step + 1, true);
  if (step === diagram.order.length - 1) stop();
}

// 手动返回上一个节点时停止自动播放。
previous.addEventListener("click", () => {
  stop();
  if (step > 0) select(step - 1, true);
});
// 手动推进一个节点。
next.addEventListener("click", () => { stop(); advance(); });
// 切换播放和暂停，到末尾后允许从头播放。
play.addEventListener("click", () => {
  if (timer) {
    stop();
    return;
  }
  if (step === diagram.order.length - 1) select(0, true);
  play.textContent = "暂停";
  timer = setInterval(advance, 1550);
});
for (const button of modeButtons) button.addEventListener("click", () => setMode(button.dataset.mode));
setMode(modeButtons[0].dataset.mode);

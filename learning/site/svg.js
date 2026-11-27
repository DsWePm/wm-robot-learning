/** 创建带命名空间和属性的 SVG 元素，供架构图与训练曲线共用。 */
const svgNS = "http://www.w3.org/2000/svg";

/** 创建指定 SVG 标签，设置属性和可选文本内容。 */
export function svgElement(tag, attributes = {}, content = "") {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (content) node.textContent = content;
  return node;
}

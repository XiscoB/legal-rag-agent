/**
 * Safe DOM helpers constructed strictly with createElement and textContent.
 * Never uses innerHTML, outerHTML, or insertAdjacentHTML.
 */

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "className") {
      node.className = String(value);
    } else if (key === "text") {
      node.textContent = String(value);
    } else if (key === "dataset" && typeof value === "object") {
      for (const [dk, dv] of Object.entries(value)) {
        node.dataset[dk] = String(dv);
      }
    } else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (value === true) {
      node.setAttribute(key, "");
    } else {
      node.setAttribute(key, String(value));
    }
  }
  appendChildren(node, children);
  return node;
}

export function appendChildren(parent, children) {
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      parent.appendChild(document.createTextNode(String(child)));
    } else if (child instanceof Node) {
      parent.appendChild(child);
    }
  }
}

export function clear(node) {
  node.replaceChildren();
}

export function badge(text, variant = "") {
  const cls = variant ? `badge badge-${variant}` : "badge";
  return el("span", { className: cls, text });
}

export function banner(text, variant = "") {
  const cls = variant ? `banner banner-${variant}` : "banner";
  return el("div", { className: cls, role: "status", text });
}

export function sourceTypeBadge(sourceType) {
  if (sourceType === "boe_official") return badge("BOE Oficial", "brand");
  if (sourceType === "syllabus_scope") return badge("Alcance", "warn");
  return badge("Apuntes Privados", "ok");
}

export function formatPct(val) {
  const num = Number(val || 0);
  return `${num.toFixed(1)}%`;
}

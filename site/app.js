"use strict";

const byId = id => document.getElementById(id);
const layers = JSON.parse(byId("layers").textContent);
const source = "https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py";
let current = layers.findIndex(layer => layer.label === "MaxPool2d");

// Show the per-image shape. The tint is decorative, independent of weights and activations.
function tensor(shape) {
  const svg = byId("tensor");
  svg.replaceChildren();
  function add(tag, props, text = "") {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(props)) element.setAttribute(key, value);
    element.textContent = text;
    svg.append(element);
  }
  function line(x, y, dx, dy, color = "#78dfd7") {
    add("path", {d: "M" + x + " " + y + "l" + dx + " " + dy, stroke: color});
  }
  function label(x, y, value, fill = "#70f9d5") {
    add("text", {x, y, fill, "text-anchor": "middle"}, value);
  }
  if (shape.length === 2) {
    const count = shape[1], n = Math.min(42, count);
    for (let i = 0; i < n; i++) {
      const w = 350 / n;
      add("rect", {x: 85 + w * i, y: 111, width: w - 2, height: 56, rx: 2,
        fill: i % 4 === 0 ? "#a3adff" : "#62ebca", opacity: .65 + Math.sin(i * 3) * .28});
    }
    line(85, 94, 348, 0);
    for (const x of [85, 433]) line(x, 89, 0, 10);
    label(260, 80, count.toLocaleString("en-US") + " features");
    return;
  }
  const [,channels,height,width] = shape;
  const depth = channels * 1.5 + Math.min(channels - 1, 3) * 5;
  const y = 131 - depth / 2;
  // Separate three planes at the top to make channel depth visible on small screens.
  for (let i = channels - 1; i >= 0; i--) {
    const top = y + i * 1.5 + Math.min(i, 3) * 5;
    if (i > 3 && i < channels - 1) continue;
    add("path", {d: "M110 " + top + "l150 65 150 -65 -150 -65Z",
      fill: "#263c66", stroke: i ? "#a8a4ff" : "#73ffdc", "stroke-width": 1.3});
    const size = i === 3 ? (channels - 3) * 1.5 : 2;
    for (const [direction, color] of [[-1,"#9f9fff"], [1,"#64f0d7"]]) {
      const side = "M260 " + (top+65) + "l" + (150 * direction) + " -65v" + size;
      add("path", {d: side + "l" + (-150 * direction) + " 65Z", fill:color, opacity: .8});
      if (i === 3) {
        for (let j = 0; j < channels - 3; j += 3) {
          line(260, top + 65 + j * 1.5, 150 * direction, -65, "#23346366");
        }
      }
    }
  }
  const cell = 150 / width, rise = 65 / height;
  const points = [cell, rise, -cell, rise, 260, y - 65].join(" ");
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      add("rect", {transform: "matrix(" + points + ")", x: col, y: row, width: .94,
        height: .94, fill: "#63fada", opacity: .42 + Math.sin(row * .4 + col * .6) ** 2 * .5});
    }
  }
  line(98, y - 6, 148, -65);
  line(272, y - 71, 150, 65);
  label(166, y - 50, height);
  label(352, y - 50, width);
  line(433, y, 0, depth, "#abb3ff");
  for (const h of [0, depth]) line(428, y + h, 10, 0, "#abb3ff");
  label(458, y + depth / 2 + 5, channels, "#bec7ff");
}

function selectLayer(index) {
  current = (index + layers.length) % layers.length;
  const {label, line, shape} = layers[current];
  byId("operation").textContent = label;
  byId("counter").textContent = String(current + 1).padStart(2, "0") + " / " + layers.length;
  byId("source").href = source + "#L" + line;
  byId("source").textContent = "main.py:" + line + " ↗";
  byId("shape").textContent = shape.join(" × ");
  [...byId("steps").children].forEach((el, i) => {
    el.classList.toggle("done", i < current);
    if (i === current) el.setAttribute("aria-current", "step");
    else el.removeAttribute("aria-current");
  });
  tensor(shape);
}
layers.forEach(({label}, i) => {
  const button = document.createElement("button");
  button.title = (i + 1) + ". " + label;
  button.setAttribute("aria-label", button.title);
  button.onclick = () => selectLayer(i);
  byId("steps").append(button);
});
byId("next").onclick = () => selectLayer(current + 1);
byId("previous").onclick = () => selectLayer(current - 1);
selectLayer(current);

const film = byId("film");
const video = film.querySelector("video");
byId("watch").onclick = event => {
  if (!film.showModal) return;
  event.preventDefault();
  film.showModal();
  video.play().catch(() => {}); // Native video controls remain available.
};
byId("close").onclick = () => film.close();
film.onclose = () => video.pause();

const filters = [...document.querySelectorAll("#filters button")];
const cards = [...document.querySelectorAll(".cards article")];
const query = byId("query");
let category = filters[0];
function search() {
  const words = query.value.trim().toLowerCase().split(/\s+/);
  let count = 0;
  for (const card of cards) {
    const matches = category === filters[0] || card.dataset.category === category.textContent;
    const index = (card.dataset.search + " " + card.textContent).toLowerCase();
    card.hidden = !(matches && words.every(word => index.includes(word)));
    if (!card.hidden) count++;
  }
  byId("total").textContent = count;
  byId("empty").hidden = count > 0;
}
for (const filter of filters) {
  filter.onclick = () => {
    category = filter;
    filters.forEach(btn => btn.setAttribute("aria-pressed", String(btn === category)));
    search();
  };
}
query.oninput = search;
byId("reset").onclick = () => {
  query.value = "";
  filters[0].click();
  query.focus();
};
window.addEventListener("pageshow", search);

for (const sample of document.querySelectorAll(".sample")) {
  const button = sample.querySelector("button");
  const code = sample.querySelector("code");
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
    setTimeout(() => {button.textContent = "Copy";}, 1700);
  };
}

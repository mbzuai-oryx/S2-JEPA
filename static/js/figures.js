// Interactive figures for the project page. The curves come from data.js, which is
// written from the paper's CSV files. Each figure is a function (box, W) that fills the
// box with an SVG of width W and returns frame(p), which draws it at progress p in [0, 1].
(() => {
  const D = window.S2;
  const C = { ink: "#172138", muted: "#5d6c84", line: "#dde3ec", ours: "#007d65", fixed: "#b5523b", dense: "#7d899c", pace: "#0072b2", mag: "#b87300" };
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const ease = (p) => 1 - Math.pow(1 - clamp(p), 3);
  // progress of item i out of n when items start one after another
  const stagger = (p, i, n, share = 0.5) => ease((p - (i / n) * (1 - share)) / share);
  const fmt = (v, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }).replace("-", "−");

  // ---------- tooltip ----------
  const tip = document.createElement("div");
  tip.className = "tip";
  document.body.append(tip);
  const showTip = (event, title, rows) => {
    tip.replaceChildren(...(title ? [Object.assign(document.createElement("span"), { textContent: title })] : []), ...rows.map(([color, value, name]) => {
      const row = document.createElement("p"), key = document.createElement("i"), val = document.createElement("b");
      key.style.background = color;
      val.textContent = value;
      row.append(key, val, name);
      return row;
    }));
    tip.classList.add("on");
    const box = tip.getBoundingClientRect();
    tip.style.left = clamp(event.clientX + 16, 8, innerWidth - box.width - 8) + "px";
    tip.style.top = (event.clientY - box.height - 14 < 8 ? event.clientY + 20 : event.clientY - box.height - 14) + "px";
  };
  const hideTip = () => tip.classList.remove("on");
  addEventListener("scroll", hideTip, { passive: true });

  // ---------- drawing helpers ----------
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  const text = (x, y, s, o = {}) => `<text x="${x}" y="${y}" text-anchor="${o.a || "start"}" class="${o.c || ""}" ${o.s ? `style="${o.s}"` : ""}>${s}</text>`;
  const line = (x1, y1, x2, y2, c = "grid", s = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${c}" style="${s}"/>`;
  const starPath = (r) => "M" + Array.from({ length: 10 }, (_, i) => {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, q = i % 2 ? r * 0.45 : r;
    return `${(q * Math.cos(a)).toFixed(2)},${(q * Math.sin(a)).toFixed(2)}`;
  }).join("L") + "Z";
  const star = (x, y, r = 9) => `<path d="${starPath(r)}" transform="translate(${x} ${y})" fill="${C.ours}" stroke="#fff" stroke-width="1.5"/>`;
  const S2NAME = 'S<tspan dy="-4" font-size="9">2</tspan><tspan dy="4">-JEPA</tspan>';

  let uid = 0;
  // axes, grid and a clip window that reveals the curves from left to right
  const frameOf = (W, H, o) => {
    const m = { l: 44, r: 14, t: 14, b: 42, ...o.m };
    const x = scale(o.x[0], o.x[1], m.l, W - m.r), y = scale(o.y[0], o.y[1], H - m.b, m.t);
    const id = `clip${uid++}`;
    const back = (o.yt || []).map((v) => line(m.l, y(v), W - m.r, y(v)) + text(m.l - 8, y(v) + 4, o.yf ? o.yf(v) : v, { a: "end" })).join("")
      + (o.xt || []).map((v) => text(x(v), H - m.b + 19, o.xf ? o.xf(v) : v, { a: "middle" })).join("")
      + line(m.l, H - m.b, W - m.r, H - m.b, "axis")
      + (o.xl ? text((m.l + W - m.r) / 2, H - 4, o.xl, { a: "middle" }) : "");
    const clip = `<clipPath id="${id}"><rect x="${m.l - 8}" y="0" width="${W}" height="${H}"/></clipPath>`;
    return { m, x, y, back, clip, id, W, H, setClip: (box, p) => box.querySelector(`#${id} rect`).setAttribute("width", Math.max(0, (W - m.l - m.r + 16) * p)) };
  };
  const path = (f, pts, color, o = {}) => `<path d="${pts.map((q, i) => (i ? "L" : "M") + f.x(q[0]).toFixed(1) + "," + f.y(q[1]).toFixed(1)).join("")}" fill="none" stroke="${color}" stroke-width="${o.w || 2.4}" stroke-linejoin="round" stroke-linecap="round" ${o.dash ? `stroke-dasharray="${o.dash}"` : ""}/>`;
  const svg = (W, H, inner) => `<svg viewBox="0 0 ${W} ${H}" height="${H}" aria-hidden="true">${inner}</svg>`;
  const legend = (items) => `<p class="legend" style="gap:.2rem 1.1rem">${items.map(([c, n, dash]) => `<span><svg width="22" height="8" style="display:inline-block;width:22px;vertical-align:1px;margin-right:6px"><line x1="1" y1="4" x2="21" y2="4" stroke="${c}" stroke-width="3" ${dash ? `stroke-dasharray="${dash}"` : ""}/></svg>${n}</span>`).join("")}</p>`;

  // vertical hairline that snaps to the nearest x and lists every series
  const crosshair = (box, f, xs, title, rows) => {
    const s = box.querySelector("svg[viewBox]");
    s.insertAdjacentHTML("beforeend", `<line class="axis" y1="${f.m.t}" y2="${f.H - f.m.b}" style="opacity:0;stroke:${C.ink}"/><rect x="${f.m.l}" y="0" width="${f.W - f.m.l - f.m.r}" height="${f.H - f.m.b}" fill="transparent"/>`);
    const [hair, pad] = [s.lastElementChild.previousElementSibling, s.lastElementChild];
    pad.addEventListener("pointermove", (event) => {
      const r = s.getBoundingClientRect(), px = ((event.clientX - r.left) / r.width) * f.W;
      const v = xs.reduce((a, b) => (Math.abs(f.x(b) - px) < Math.abs(f.x(a) - px) ? b : a));
      hair.setAttribute("x1", f.x(v)); hair.setAttribute("x2", f.x(v)); hair.style.opacity = 0.45;
      showTip(event, title(v), rows(v));
    });
    pad.addEventListener("pointerleave", () => { hair.style.opacity = 0; hideTip(); });
  };
  // tooltip for single marks: elements carry data-tip="index"
  const markTips = (box, get) => box.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("pointermove", (event) => showTip(event, ...get(+el.dataset.tip)));
    el.addEventListener("pointerleave", hideTip);
  });

  // ---------- figures ----------
  const figs = {};
  const OURS = [95.91, 58.97], DENSE = 57.24;

  figs.cliff = (box, W) => {
    const H = Math.max(300, Math.min(400, W * 0.72));
    const f = frameOf(W, H, { x: [0, 100], y: [32, 62], xt: [0, 25, 50, 75, 100], yt: [35, 40, 45, 50, 55, 60], xf: (v) => v + "%", xl: "Projector sparsity", m: { r: 22, t: 24 } });
    box.innerHTML = svg(W, H, f.clip + f.back + text(f.m.l - 34, 10, "Encoder accuracy (%)")
      + line(f.m.l, f.y(DENSE), W - f.m.r, f.y(DENSE), "", `stroke:${C.dense};stroke-width:1.6;stroke-dasharray:6 5`)
      + `<g clip-path="url(#${f.id})">${path(f, D.cliff, C.fixed)}${D.cliff.map((q) => `<circle cx="${f.x(q[0])}" cy="${f.y(q[1])}" r="4.5" fill="#fff" stroke="${C.fixed}" stroke-width="2"/>`).join("")}</g>`
      + text(f.x(12), f.y(DENSE) + 22, "dense target, 57.2%")
      + `<g class="drop"><line stroke="${C.fixed}" stroke-width="2"/><text class="t-fixed" text-anchor="end"></text></g>`
      + `<circle class="pick" r="8" fill="${C.fixed}" stroke="#fff" stroke-width="2.5"/>`
      + `<g class="ours" style="opacity:0">${star(f.x(OURS[0]), f.y(OURS[1]), 12)}${text(f.x(OURS[0]) - 18, f.y(OURS[1]) - 4, S2NAME + ", 59.0%", { a: "end", c: "t-ours" })}</g>`);
    const pick = box.querySelector(".pick"), drop = box.querySelector(".drop"), ours = box.querySelector(".ours");
    box.setPoint = (s, a, isOurs) => {
      ours.style.opacity = isOurs ? 1 : 0;
      pick.style.opacity = isOurs ? 0.25 : 1;
      pick.setAttribute("cx", f.x(s)); pick.setAttribute("cy", f.y(a));
      const gap = a - DENSE, X = f.x(s) - 14;
      drop.style.opacity = !isOurs && gap < -2 ? 1 : 0;
      const l = drop.firstElementChild, t = drop.lastElementChild;
      l.setAttribute("x1", X); l.setAttribute("x2", X); l.setAttribute("y1", f.y(DENSE)); l.setAttribute("y2", f.y(a));
      t.setAttribute("x", X - 8); t.setAttribute("y", (f.y(DENSE) + f.y(a)) / 2 + 14); t.textContent = fmt(gap, 1);
    };
    box.dispatchEvent(new Event("redraw"));
    return (p) => f.setClip(box, p);
  };

  figs.path = (box, W) => {
    const H = 290, P = D.path;
    const f = frameOf(W, H, { x: [0, 100], y: [0, 2300], xt: [0, 25, 50, 75, 100], yt: [0, 500, 1000, 1500, 2000], yf: (v) => fmt(v), xl: "Training epoch", m: { l: 50, r: 16 } });
    const pts = (a) => a.map((v, i) => [i + 1, v]);
    box.innerHTML = svg(W, H, f.clip + f.back + `<g clip-path="url(#${f.id})">${path(f, pts(P.dense), C.dense)}${path(f, pts(P.sqrt), C.mag, { dash: "7 5" })}${path(f, pts(P.fixed), C.fixed, { w: 3 })}</g><g class="lab">`
      + text(f.x(100), f.y(2102) - 9, "dense target", { a: "end", c: "t-ink" }) + text(f.x(100), f.y(951) - 9, "sparse, update scale 3.55×", { a: "end", c: "t-ink" })
      + text(f.x(100), f.y(371) - 9, "fixed sparse target, 0.18×", { a: "end", c: "t-fixed" }) + "</g>");
    crosshair(box, f, P.dense.map((_, i) => i + 1), (e) => `Epoch ${e}`, (e) => [[C.dense, fmt(P.dense[e - 1]), "dense"], [C.mag, fmt(P.sqrt[e - 1]), "scale 3.55×"], [C.fixed, fmt(P.fixed[e - 1]), "fixed sparse"]]);
    return (p) => { f.setClip(box, p); box.querySelector(".lab").style.opacity = clamp((p - 0.7) * 4); };
  };

  figs.mult = (box, W) => {
    const H = 290, M = D.mult;
    const f = frameOf(W, H, { x: [0.8, 7.2], y: [36, 56], xt: [1, 2, 3, 4, 5, 6, 7], yt: [40, 45, 50, 55], xf: (v) => v + "×", xl: "Achieved path / uncorrected path", m: { l: 34 } });
    const ser = [["dense", C.dense, "dense target"], ["anneal", C.pace, "annealed target"], ["fixed", C.fixed, "fixed sparse target"]];
    const all = ser.flatMap(([k, c, n]) => M[k].map((q) => [q[0], q[1], c, n]));
    box.innerHTML = svg(W, H, f.clip + f.back + line(f.x(3.55), f.m.t, f.x(3.55), H - f.m.b, "", `stroke:${C.mag};stroke-dasharray:5 4;stroke-width:1.5`)
      + text(f.x(3.55) + 7, H - f.m.b - 10, "density estimate, 3.55×")
      + `<g clip-path="url(#${f.id})">${ser.map(([k, c]) => path(f, M[k], c)).join("")}${all.map((q) => `<circle cx="${f.x(q[0])}" cy="${f.y(q[1])}" r="4" fill="${q[2]}" stroke="#fff" stroke-width="1.5"/>`).join("")}</g>`
      + all.map((q, i) => `<circle data-tip="${i}" cx="${f.x(q[0])}" cy="${f.y(q[1])}" r="13" fill="transparent"/>`).join(""))
      + legend([[C.dense, "dense target"], [C.pace, "annealed target"], [C.fixed, "fixed sparse target"]]);
    markTips(box, (i) => [`${all[i][0]}× path`, [[all[i][2], all[i][1].toFixed(1) + "%", all[i][3]]]]);
    return (p) => f.setClip(box, p);
  };

  figs.density = (box, W) => {
    const H = 290, S = D.dens;
    const ser = [["fixed", C.fixed, "fixed"], ["inv", C.fixed, "inverted", "5 5"], ["exp", "#a3aebf", "exponential"], ["lin", "#6b7890", "linear", "8 4"], ["cos", "#3d4a63", "cosine", "2 5"], ["ssc", C.ours, "S²-JEPA"]];
    const f = frameOf(W, H, { x: [0, 100], y: [0, 0.6], xt: [0, 25, 50, 75, 100], yt: [0, 0.2, 0.4, 0.6], yf: (v) => Math.round(v * 100) + "%", xl: "Training epoch" });
    box.innerHTML = svg(W, H, f.clip + f.back + `<g clip-path="url(#${f.id})">${ser.map(([k, c, , d]) => path(f, S[k].map((v, i) => [i, v]), c, { dash: d, w: k === "ssc" ? 3.4 : 2.2 })).join("")}</g>`)
      + legend(ser.map(([, c, n, d]) => [c, n, d && "5 3"]));
    crosshair(box, f, S.fixed.map((_, i) => i), (e) => `Epoch ${e}`, (e) => ser.map(([k, c, n]) => [c, (S[k][e] * 100).toFixed(1) + "%", n]));
    return (p) => f.setClip(box, p);
  };

  figs.timing = (box, W) => {
    const H = 290, groups = [["Path 371", 37.81, 39.18], ["Path 1,390", 47.74, 49.92]];
    const f = frameOf(W, H, { x: [0, 2], y: [0, 56], yt: [0, 10, 20, 30, 40, 50], m: { l: 34, b: 30 } });
    const bw = Math.min(74, W / 7);
    const bars = groups.flatMap((g, i) => [[f.x(i + 0.5) - bw - 2, g[1], C.fixed, g[0], "sparse throughout"], [f.x(i + 0.5) + 2, g[2], C.pace, g[0], "annealed"]]);
    box.innerHTML = svg(W, H, f.back + bars.map((b, i) => `<g data-tip="${i}"><rect class="b" x="${b[0]}" width="${bw}" rx="4" fill="${b[2]}"/><text class="t-ink" text-anchor="middle" x="${b[0] + bw / 2}">${b[1].toFixed(1)}</text></g>`).join("")
      + groups.map((g, i) => text(f.x(i + 0.5), H - 8, g[0], { a: "middle" })).join(""))
      + legend([[C.fixed, "sparse throughout"], [C.pace, "annealed from dense to sparse"]]);
    markTips(box, (i) => [bars[i][3], [[bars[i][2], bars[i][1].toFixed(2) + "%", bars[i][4]]]]);
    return (p) => box.querySelectorAll(".b").forEach((r, i) => {
      const y = f.y(bars[i][1] * stagger(p, i, 4));
      r.setAttribute("y", y); r.setAttribute("height", f.y(0) - y); r.nextSibling.setAttribute("y", y - 8);
    });
  };

  // rows of fixed -> ours against a dense tick
  const dumbbells = (box, W, rows, lo, hi, ticks) => {
    const small = W < 560, rh = small ? 58 : rows.length > 5 ? 62 : 46, left = small ? 4 : 230, right = 62, top = 8;
    const H = top + rows.length * rh + 32, x = scale(lo, hi, left + 12, W - right - 12);
    const y = (i) => top + i * rh + (small ? 40 : rh / 2);
    box.innerHTML = svg(W, H, ticks.map((v) => line(x(v), top, x(v), H - 28) + text(x(v), H - 8, v, { a: "middle" })).join("")
      + rows.map((r, i) => `<g data-tip="${i}"><rect x="0" y="${top + i * rh}" width="${W}" height="${rh}" fill="transparent"/>`
        + text(0, small ? y(i) - 20 : y(i) + 4, `<tspan class="t-ink">${r[0]}</tspan><tspan dx="7">${r[1]}</tspan>`)
        + line(left, y(i), W - right, y(i)) + `<line class="dt" x1="${x(r[2])}" x2="${x(r[2])}" y1="${y(i) - 10}" y2="${y(i) + 10}" stroke="${C.dense}" stroke-width="4"/>`
        + `<line class="rod" x1="${x(r[3])}" y1="${y(i)}" y2="${y(i)}" stroke="${C.ours}" stroke-width="4" opacity=".45"/><circle class="from" cx="${x(r[3])}" cy="${y(i)}" r="6" fill="${C.fixed}" stroke="#fff" stroke-width="1.5"/>`
        + `<g class="to">${star(0, 0, 10)}</g><text class="t-ours gain" x="${W}" y="${y(i) + 5}" text-anchor="end" style="font-size:15px"></text></g>`).join(""));
    markTips(box, (i) => [`${rows[i][0]} ${rows[i][1]}`, [[C.fixed, rows[i][3].toFixed(2) + "%", "fixed sparse"], [C.ours, rows[i][4].toFixed(2) + "%", "S²-JEPA"], [C.dense, rows[i][2].toFixed(2) + "%", "dense"]]]);
    return (p) => rows.forEach((r, i) => {
      const q = stagger(p, i, rows.length), v = r[3] + (r[4] - r[3]) * q;
      box.querySelectorAll(".rod")[i].setAttribute("x2", x(v));
      box.querySelectorAll(".to")[i].setAttribute("transform", `translate(${x(v)} ${y(i)})`);
      box.querySelectorAll(".gain")[i].textContent = "+" + (Math.round((v - r[3]) * 10 + 1e-6) / 10).toFixed(1);
    });
  };
  // dense, fixed sparse, S2-JEPA
  const SETTINGS = [
    ["CIFAR-100", "ResNet-18, LARS", [57.24, 44.56, 58.97], [48.13, 32.28, 46.73]],
    ["CIFAR-100", "ResNet-18, RMSProp", [60.81, 48.16, 58.73], [50.58, 36.43, 47.37]],
    ["STL-10", "ResNet-18, LARS", [80.70, 72.61, 82.08], [76.46, 68.76, 76.13]],
    ["CIFAR-100", "ViT-S, AdamW", [55.36, 45.79, 53.94], [44.92, 32.22, 40.07]],
    ["CIFAR-100", "ResNet-18, SGD", [59.07, 51.54, 55.95], [49.80, 38.34, 42.22]],
    ["ImageNet-100", "ResNet-50, LARS", [76.88, 70.98, 74.73], [69.86, 61.80, 66.04]],
    ["CIFAR-100", "ResNet-18, AdamW", [61.22, 59.55, 61.29], [52.39, 45.85, 49.83]],
  ];
  figs.settings = (box, W) => dumbbells(box, W, SETTINGS.map((r) => [r[0], r[1], ...(box.dataset.view === "proj" ? r[3] : r[2])]), 30, 85, [30, 40, 50, 60, 70, 80]);
  figs.in1k = (box, W) => dumbbells(box, W, [
    ["Encoder", "linear probe", 63.62, 52.35, 62.35], ["Projector", "linear probe", 38.85, 28.15, 36.74],
    ["Encoder", "1% of the labels", 38.64, 25.12, 38.39], ["Encoder", "10% of the labels", 54.51, 43.42, 53.45],
    ["Transfer", "mean of six datasets", 76.90, 68.29, 76.58]], 20, 80, [20, 30, 40, 50, 60, 70, 80]);

  figs.gallery = (box, W) => {
    const H = 270, bars = [["10k", 3.1, 0], ["126k", 8.3, 0], ["1.28M", 11.4, 0], ["126k", 1.5, 1], ["1.28M", 3.1, 1]];
    const f = frameOf(W, H, { x: [0, 5.6], y: [0, 12.5], yt: [0, 4, 8, 12], yf: (v) => v + "×", m: { l: 36, b: 48, t: 18 } });
    const cx = (i) => f.x(i + 0.5 + (i > 2 ? 0.6 : 0)), bw = Math.min(58, W / 9);
    box.innerHTML = svg(W, H, f.back + bars.map((b, i) => `<rect class="b" x="${cx(i) - bw / 2}" width="${bw}" rx="4" fill="${C.ours}" opacity="${b[2] ? 0.55 : 1}"/><text class="t-ink v" text-anchor="middle" x="${cx(i)}">${b[1]}×</text>` + text(cx(i), H - 29, b[0], { a: "middle" })).join("")
      + text(cx(1), H - 6, "CPU, images in gallery", { a: "middle", c: "t-ink" }) + text(cx(3) + (cx(4) - cx(3)) / 2, H - 6, "GPU", { a: "middle", c: "t-ink" }));
    return (p) => box.querySelectorAll(".b").forEach((r, i) => {
      const y = f.y(bars[i][1] * stagger(p, i, 5));
      r.setAttribute("y", y); r.setAttribute("height", f.y(0) - y); r.nextSibling.setAttribute("y", y - 8);
    });
  };

  figs.knn = (box, W) => {
    const H = 330, lg = Math.log10;
    const pts = [
      ["LeJEPA", 512, 34.87, "d", 0, 22, "middle"], ["Dense, p = 1", 285.1, 36.73, "d", -10, -9, "end"], ["Dense, p = 2", 326.6, 36.53, "d", 4, -10, "start"],
      ["Fixed sparse target", 23.1, 22.60, "f", 12, 4, "start"], ["Top-k, fixed 20", 20, 29.53, "t", 12, 4, "start"], ["Top-k, 512 → 20", 20, 33.60, "t", 12, 4, "start"],
      ["S²-JEPA, probe-guided", 19.6, 41.37, "o", 15, -3, "start"], ["S²-JEPA, label-free", 20.4, 40.47, "o", 15, 4, "start"], ["S²-JEPA, reference-free", 21.0, 39.07, "o", 15, 4, "start"],
    ];
    const f = frameOf(W, H, { x: [lg(14), lg(700)], y: [20, 45], xt: [20, 50, 100, 200, 500].map(lg), xf: (v) => Math.round(10 ** v), yt: [20, 25, 30, 35, 40], xl: "Active dimensions per image (log scale)", m: { l: 32, r: 22 } });
    const shape = (q) => (q[3] === "o" ? star(0, 0, 10) : q[3] === "d" ? `<rect x="-6" y="-6" width="12" height="12" rx="2" fill="${C.dense}" stroke="#fff" stroke-width="1.5"/>` : `<circle r="6.5" fill="${q[3] === "f" ? C.fixed : "#fff"}" stroke="${q[3] === "f" ? "#fff" : C.muted}" stroke-width="${q[3] === "f" ? 1.5 : 2.5}"/>`);
    box.innerHTML = svg(W, H, f.back + line(f.m.l, f.y(36.73), W - f.m.r, f.y(36.73), "", `stroke:${C.dense};stroke-dasharray:6 5;stroke-width:1.5`)
      + pts.map((q, i) => `<g class="pt" data-tip="${i}" transform="translate(${f.x(lg(q[1]))} ${f.y(q[2])})"><circle r="15" fill="transparent"/>${shape(q)}${text(q[4], q[5], q[0], { a: q[6], c: q[3] === "o" ? "t-ours" : "" })}</g>`).join(""));
    markTips(box, (i) => [pts[i][0], [[{ o: C.ours, d: C.dense, f: C.fixed, t: C.muted }[pts[i][3]], pts[i][2].toFixed(2) + "%", `kNN@10, ${fmt(pts[i][1], pts[i][1] % 1 ? 1 : 0)} active`]]]);
    return (p) => box.querySelectorAll(".pt").forEach((g, i) => { g.style.opacity = stagger(p, i, pts.length); });
  };

  figs.storage = (box, W) => {
    const rows = [["Dense target", 1024, 69.54, C.dense], ["Fixed sparse target", 83.5, 61.46, C.fixed], ["S²-JEPA", 79.0, 69.63, C.ours]];
    const small = W < 640, left = small ? 0 : 180, right = small ? 0 : 130, cols = small ? 32 : 64, cell = (W - left - right) / cols;
    let y = 0, s = "";
    rows.forEach((r, i) => {
      const n = r[1] / 8, rowsN = Math.ceil(n / cols), h = Math.max(rowsN * cell, 22), o = r[3] === C.ours ? "t-ours" : "t-ink";
      if (small) y += 22;
      const mid = y + h / 2;
      s += small ? text(0, y - 8, r[0], { c: o }) + text(W, y - 8, `${r[1]} bytes, kNN@1 ${r[2].toFixed(2)}%`, { a: "end" })
        : text(0, mid - 2, r[0], { c: o, s: "font-size:14px" }) + text(0, mid + 15, `${r[1] === 1024 ? "1,024" : r[1].toFixed(1)} bytes`) + text(W, mid - 2, r[2].toFixed(2) + "%", { a: "end", c: o, s: "font-size:17px" }) + text(W, mid + 15, "kNN@1 accuracy", { a: "end" });
      for (let k = 0; k < n; k++) s += `<rect class="sq" x="${left + (k % cols) * cell + 1}" y="${y + Math.floor(k / cols) * cell + (small ? 0 : (h - rowsN * cell) / 2) + 1}" width="${(cell - 2) * Math.min(1, n - k)}" height="${cell - 2}" rx="2" fill="${r[3]}"/>`;
      y += h + (small ? 18 : 24);
    });
    box.innerHTML = svg(W, y, s);
    const sq = box.querySelectorAll(".sq");
    return (p) => sq.forEach((r, i) => { r.style.opacity = p >= 1 || i / sq.length < p ? 1 : 0; });
  };

  figs.run = (box, W) => {
    const R = D.run, lam = R.map((r) => Math.log10(r[3])), lh = 112, H = 3 * lh + 30, l = 44, r = 10;
    const x = scale(0, 99, l, W - r);
    const lanes = [
      { t: "Loss curvature (log scale)", c: "#56657e", v: lam, d: [1.5, 3.8], k: [2, 3], f: (v) => (v === 2 ? "100" : "1,000") },
      { t: "Target mean", c: C.pace, v: R.map((q) => q[0]), d: [-2.7, 0.2], k: [0, -1, -2.5], f: (v) => fmt(v, v % 1 ? 1 : 0) },
      { t: "Update scale", c: C.mag, v: R.map((q) => q[2]), d: [0, 11], k: [1, 5, 10], f: (v) => v + "×", v2: R.map((q) => q[4]) },
    ].map((q, i) => ({ ...q, y: scale(q.d[0], q.d[1], (i + 1) * lh - 8, i * lh + 24) }));
    const d = (v, y) => v.map((q, i) => (q === null ? "" : (i === 0 || v[i - 1] === null ? "M" : "L") + x(i).toFixed(1) + "," + y(q).toFixed(1))).join("");
    box.innerHTML = svg(W, H, `<rect x="${l}" y="18" width="${x(10) - l}" height="${3 * lh - 26}" fill="#f0f3f7"/>` + text(l + 4, 2 * lh - 14, "warm-up")
      + lanes.map((q, i) => q.k.map((v) => line(l, q.y(v), W - r, q.y(v)) + text(l - 7, q.y(v) + 4, q.f(v), { a: "end" })).join("") + text(l, i * lh + 13, q.t, { c: "t-ink" })
        + (q.v2 ? text(W - r, i * lh + 13, "dashed: density estimate", { a: "end" }) + `<path d="${d(q.v2, q.y)}" fill="none" stroke="${q.c}" stroke-width="1.6" stroke-dasharray="5 4"/>` : "")
        + `<path d="${d(q.v, q.y)}" fill="none" stroke="${q.c}" stroke-width="2" opacity=".22"/><path class="on" d="" fill="none" stroke="${q.c}" stroke-width="2.8" stroke-linejoin="round"/>`).join("")
      + [0, 25, 50, 75, 100].map((v) => text(x(Math.max(0, v - 1)), H - 14, Math.max(1, v), { a: "middle" })).join("") + text((l + W - r) / 2, H + 2, "")
      + `<line class="head-line" y1="18" y2="${3 * lh - 8}" stroke="${C.ink}" stroke-width="1.2" opacity=".6"/>` + lanes.map((q) => `<circle class="dotc" r="5" fill="${q.c}" stroke="#fff" stroke-width="1.6"/>`).join(""));
    const on = box.querySelectorAll(".on"), dots = box.querySelectorAll(".dotc"), hl = box.querySelector(".head-line");
    box.setEpoch = (e) => {
      hl.setAttribute("x1", x(e)); hl.setAttribute("x2", x(e));
      lanes.forEach((q, i) => { on[i].setAttribute("d", d(q.v.slice(0, e + 1), q.y)); dots[i].setAttribute("cx", x(e)); dots[i].setAttribute("cy", q.y(q.v[e])); });
    };
    box.epochAt = (px) => Math.round(clamp((px - l) / (W - r - l)) * 99);
    box.dispatchEvent(new Event("redraw"));
    return () => {};
  };

  // ---------- mounting: draw at the box width, animate when first seen ----------
  const mount = (box) => {
    const make = figs[box.dataset.fig];
    let frame = null, width = 0, seen = false, raf = 0;
    const play = () => {
      cancelAnimationFrame(raf);
      if (!frame) return;
      if (calm) return frame(1);
      const t0 = performance.now(), ms = 1500;
      const step = (t) => { const p = clamp((t - t0) / ms); frame(p); if (p < 1) raf = requestAnimationFrame(step); };
      raf = requestAnimationFrame(step);
    };
    const draw = () => { cancelAnimationFrame(raf); frame = make(box, width); frame(seen || calm ? 1 : 0); };
    new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width);
      if (!w || w === width) return;
      width = w; draw();
    }).observe(box);
    new IntersectionObserver(([e]) => {
      // a hidden tab panel keeps its place while the loop runs, so check visibility too
      if (!e.isIntersecting || seen || box.closest("[hidden]")) return;
      seen = true; play();
    }, { threshold: 0.25 }).observe(box);
    box.replay = () => { if (frame) { seen = true; play(); } };
    box.redraw = () => { if (width) { draw(); box.replay(); } };
  };
  document.querySelectorAll("[data-fig]").forEach(mount);

  // ---------- 512-dimensional code drawn as a 32 x 16 grid ----------
  let seed = 11;
  const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  class Code {
    constructor(canvas) {
      this.cv = canvas; this.cx = canvas.getContext("2d");
      const order = Array.from({ length: 512 }, (_, i) => i);
      for (let i = 511; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
      this.rank = []; order.forEach((c, i) => { this.rank[c] = i; });
      this.mag = order.map(() => 0.5 + 0.5 * rnd());
      this.on = new Float32Array(512); this.n = 0; this.color = C.ours; this.raf = 0;
      new ResizeObserver(() => this.size()).observe(canvas);
    }
    size() { const r = this.cv.getBoundingClientRect(), k = Math.min(2, devicePixelRatio || 1); if (r.width) { this.cv.width = r.width * k; this.cv.height = r.height * k; this.paint(); } }
    set(n, color) { this.n = n; if (color) this.color = color; if (calm) { this.on.forEach((_, i) => { this.on[i] = this.rank[i] < n ? 1 : 0; }); return this.paint(); } if (!this.raf) this.raf = requestAnimationFrame(() => this.step()); }
    step() {
      let busy = false;
      for (let i = 0; i < 512; i++) { const t = this.rank[i] < this.n ? 1 : 0, d = t - this.on[i]; if (Math.abs(d) > 0.01) { this.on[i] += d * 0.16; busy = true; } else this.on[i] = t; }
      this.paint();
      this.raf = busy ? requestAnimationFrame(() => this.step()) : 0;
    }
    paint() {
      const { cx, cv } = this, s = cv.width / 32, r = s * 0.78;
      cx.clearRect(0, 0, cv.width, cv.height);
      for (let i = 0; i < 512; i++) {
        const x = (i % 32) * s + (s - r) / 2, y = Math.floor(i / 32) * s + (s - r) / 2;
        cx.globalAlpha = 1; cx.fillStyle = "#e9edf3"; cx.beginPath(); cx.roundRect(x, y, r, r, r * 0.24); cx.fill();
        if (this.on[i] > 0.01) { cx.globalAlpha = this.on[i] * this.mag[i]; cx.fillStyle = this.color; cx.beginPath(); cx.roundRect(x, y, r, r, r * 0.24); cx.fill(); }
      }
      cx.globalAlpha = 1;
    }
  }

  window.Figures = { C, calm, clamp, fmt, Code, OURS, DENSE };
})();

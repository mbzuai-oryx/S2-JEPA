document.addEventListener("DOMContentLoaded", () => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const { C, calm, clamp, fmt, Code, OURS, DENSE } = window.Figures;
  const D = window.S2;
  // calls fn(true/false) as el enters and leaves the middle of the screen
  const whileVisible = (el, fn, margin = "-15% 0px") => new IntersectionObserver(([e]) => fn(e.isIntersecting), { rootMargin: margin }).observe(el);

  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }], throwOnError: false });
  }

  // ---------- navigation ----------
  const nav = $(".nav"), topButton = $(".scroll-to-top");
  const onScroll = () => { nav.classList.toggle("is-stuck", scrollY > 8); topButton.classList.toggle("is-visible", scrollY > 700); };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  topButton.addEventListener("click", () => scrollTo({ top: 0, behavior: calm ? "auto" : "smooth" }));
  const links = $$(".nav-links a");
  const sectionSpy = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const id = e.target.id === "diagnosis" ? "cliff" : e.target.id;
    links.forEach((a) => a.classList.toggle("is-here", a.hash === "#" + id));
  }), { rootMargin: "-45% 0px -50% 0px" });
  $$("main > section, main > header").forEach((s) => sectionSpy.observe(s));

  const worksButton = $(".more-works-btn"), worksPanel = $(".more-works-dropdown");
  const setWorksOpen = (open) => { worksButton.setAttribute("aria-expanded", String(open)); worksPanel.hidden = !open; };
  worksButton.addEventListener("click", () => setWorksOpen(worksPanel.hidden));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setWorksOpen(false); });
  document.addEventListener("click", (e) => { if (!e.target.closest(".more-works-container")) setWorksOpen(false); });

  // ---------- hero: a field of dots that becomes sparse ----------
  (() => {
    const cv = $(".hero-dots"), cx = cv.getContext("2d"), gap = 26;
    let dots = [], W = 0, H = 0, t0 = 0;
    const paint = (share) => {
      cx.clearRect(0, 0, W, H);
      dots.forEach((d) => {
        const a = clamp((share - d.r) * 14 + 0.5);
        cx.beginPath(); cx.arc(d.x, d.y, 5 + 1.6 * a, 0, 7);
        if (a > 0) { cx.globalAlpha = 0.75 * a; cx.fillStyle = C.ours; cx.fill(); }
        if (a < 1) { cx.globalAlpha = 1 - a; cx.strokeStyle = "#d3dae4"; cx.lineWidth = 1.4; cx.stroke(); }
      });
      cx.globalAlpha = 1;
    };
    const step = (t) => { t0 = t0 || t; const p = clamp((t - t0 - 500) / 4200); paint(0.04 + 0.46 * Math.pow(1 - p, 2.2)); if (p < 1) requestAnimationFrame(step); };
    new ResizeObserver(() => {
      const r = cv.getBoundingClientRect(), k = Math.min(2, devicePixelRatio || 1), first = !W;
      W = r.width; H = r.height; cv.width = W * k; cv.height = H * k; cx.setTransform(k, 0, 0, k, 0, 0);
      dots = [];
      for (let y = gap / 2; y < H; y += gap) for (let x = (W % gap) / 2 + gap / 2; x < W; x += gap) dots.push({ x, y, r: Math.abs(Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1 });
      if (first && !calm) requestAnimationFrame(step); else paint(0.04);
    }).observe(cv);
  })();

  // ---------- headline numbers count up once ----------
  if (!calm) $$("[data-count]").forEach((el) => {
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const end = +el.dataset.count, t0 = performance.now();
      const step = (t) => {
        const p = clamp((t - t0) / 1200);
        el.textContent = (el.dataset.prefix || "") + (end * (1 - Math.pow(1 - p, 3))).toFixed(1) + (el.dataset.suffix || "");
        if (p < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }, { threshold: 0.6 });
    io.observe(el);
  });

  // ---------- bars under the numbers of columns marked data-bar ----------
  $$(".paper-table").forEach((table) => {
    const heads = $$("thead tr:last-child th", table);
    heads.forEach((th, col) => {
      if (!("bar" in th.dataset)) return;
      const cells = $$("tbody tr:not(.table-group)", table).map((tr) => tr.children[col]);
      const values = cells.map((td) => parseFloat(td.textContent)), max = Math.max(...values);
      cells.forEach((td, i) => td.insertAdjacentHTML("beforeend", `<span class="bar"><b style="width:${((values[i] / max) * 100).toFixed(1)}%"></b></span>`));
    });
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting && !table.closest("[hidden]")) { table.classList.add("is-in"); io.disconnect(); } }, { threshold: 0.15 });
    io.observe(table);
  });

  // ---------- tabs ----------
  // Cycles through the tabs. The progress line under the active tab is a CSS animation,
  // and its end moves to the next tab, so pausing it pauses the loop.
  // Returns a function that stops the loop.
  const initTabLoop = (root, tabs, panels, selectTab) => {
    if (calm) return () => {};
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab-loop-button";
    button.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path class="icon-pause" d="M4 3h3v10H4zM9 3h3v10H9z"/><path class="icon-play" d="M5 3l8 5-8 5z"/></svg>';
    $('[role="tablist"]', root).after(button);
    const setLooping = (on) => {
      root.classList.toggle("is-looping", on);
      button.title = on ? "Pause automatic switching" : "Switch tabs automatically";
      button.setAttribute("aria-label", button.title);
    };
    root.addEventListener("animationend", (event) => {
      if (event.animationName === "tab-progress") selectTab(tabs[(tabs.indexOf(event.target) + 1) % tabs.length]);
    });
    const holds = new Set(["offscreen"]);
    const hold = (reason, on) => { holds[on ? "add" : "delete"](reason); root.classList.toggle("is-held", holds.size > 0); };
    // The button is left out so that pressing play starts the loop right away.
    panels.forEach((panel) => {
      panel.addEventListener("pointerenter", (event) => { if (event.pointerType === "mouse") hold("hover", true); });
      panel.addEventListener("pointerleave", () => hold("hover", false));
      panel.addEventListener("focusin", () => hold("focus", true));
      panel.addEventListener("focusout", () => hold("focus", false));
      panel.addEventListener("scroll", () => setLooping(false), { capture: true, passive: true });
    });
    whileVisible(root, (on) => hold("offscreen", !on), "-25% 0px");
    button.addEventListener("click", () => setLooping(!root.classList.contains("is-looping")));
    root.classList.add("is-held");
    setLooping(true);
    return () => setLooping(false);
  };

  $$("[data-tabs]").forEach((root) => {
    const tabs = $$('[role="tab"]', root), panels = tabs.map((t) => document.getElementById(t.getAttribute("aria-controls")));
    const list = $('[role="tablist"]', root);
    const selectTab = (tab, focus = false) => {
      tabs.forEach((t, i) => {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        panels[i].hidden = !on;
        if (!on) return;
        $$("[data-fig]", panels[i]).forEach((f) => f.replay());
        $$(".paper-table", panels[i]).forEach((table) => { table.classList.remove("is-in"); void table.offsetWidth; table.classList.add("is-in"); });
      });
      // keep the active tab in view when the list scrolls sideways, without moving the page
      list.scrollTo({ left: tab.offsetLeft - (list.clientWidth - tab.offsetWidth) / 2, behavior: calm ? "auto" : "smooth" });
      if (focus) tab.focus({ preventScroll: true });
    };
    const stopLoop = initTabLoop(root, tabs, panels, selectTab);
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => { stopLoop(); selectTab(tab); });
      tab.addEventListener("keydown", (event) => {
        const to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[event.key];
        if (to === undefined) return;
        event.preventDefault(); stopLoop(); selectTab(tabs[(to + tabs.length) % tabs.length], true);
      });
    });
  });

  $$("[data-seg]").forEach((seg) => {
    const box = $(`[data-fig="${seg.dataset.seg}"]`), buttons = $$("button", seg);
    buttons.forEach((b) => b.addEventListener("click", () => {
      buttons.forEach((q) => q.setAttribute("aria-pressed", String(q === b)));
      box.dataset.view = b.dataset.v;
      box.redraw();
    }));
  });

  // ---------- sparsity explorer ----------
  (() => {
    const root = $("#explorer"), chart = $('[data-fig="cliff"]', root), range = $("#cliff-range"), button = $("#cliff-ours");
    const code = new Code($("canvas", root)), out = (k) => $(`[data-r="${k}"]`, root);
    let i = 2, ours = false, timer = 0;
    const render = () => {
      const [s, a] = ours ? OURS : D.cliff[i], n = Math.round(512 * (1 - s / 100)), gap = a - DENSE;
      code.set(n, ours ? C.ours : C.fixed);
      out("sparsity").textContent = s.toFixed(1) + "%";
      out("active").textContent = n;
      out("acc").textContent = a.toFixed(1) + "%";
      out("gap").textContent = (gap > 0.05 ? "+" : "") + fmt(gap, 1);
      out("gap").className = gap < -0.05 ? "is-down" : gap > 0.05 ? "is-up" : "";
      range.value = i;
      range.style.setProperty("--fill", (i / 8) * 100 + "%");
      range.setAttribute("aria-valuetext", D.cliff[i][0].toFixed(1) + "% sparsity");
      button.setAttribute("aria-pressed", String(ours));
      if (chart.setPoint) chart.setPoint(s, a, ours);
    };
    const stop = () => { clearInterval(timer); timer = 0; stop.done = true; };
    chart.addEventListener("redraw", render);
    range.addEventListener("input", () => { stop(); ours = false; i = +range.value; render(); });
    button.addEventListener("click", () => { stop(); ours = !ours; if (ours) i = 7; render(); });
    render();
    // sweeps through the targets and then shows S2-JEPA, until the visitor takes over
    if (!calm) whileVisible(root, (on) => {
      clearInterval(timer);
      if (!on || stop.done) return;
      timer = setInterval(() => {
        if (ours) { ours = false; i = 0; } else if (i === 8) { ours = true; i = 7; } else i += 1;
        render();
      }, 1500);
    });
  })();

  // ---------- training run ----------
  (() => {
    const root = $("#player"), chart = $('[data-fig="run"]', root), scrub = $(".scrub", root), playBtn = $('[data-act="play"]', root);
    const code = new Code($("canvas", root)), out = (k) => $(`[data-p="${k}"]`, root), R = D.run;
    let e = 0, playing = false, want = true, last = 0, raf = 0;
    const describe = () => {
      if (e < 10) return ["Warm-up", "", "The target stays dense and the update scale stays at 1."];
      const step = R[e - 1][0] - R[e][0], now = R[e][3].toFixed(0), prev = R[e - 1][3].toFixed(0);
      if (R[e][0] <= -2.5 && step < 0.01) return ["Final target", "is-done", "The target has reached its floor of −2.5, and about 4% of the coordinates stay active."];
      if (step < 0.01) return ["Hold", "is-hold", `Curvature jumped from ${prev} to ${now}, so the target waits for the model to adapt.`];
      if (step > 0.04) return ["Step −0.05", "is-step", "Curvature has been falling, so the target takes the larger step."];
      return ["Step −0.025", "is-step", "Curvature is not clearly falling, so the target takes the smaller step."];
    };
    const render = () => {
      const [mu, l0, sc] = R[e], [tag, cls, msg] = describe();
      code.set(Math.round(l0 * 512));
      out("epoch").textContent = `Epoch ${e + 1}`;
      out("tag").textContent = tag; out("tag").className = "tag " + cls; out("msg").textContent = msg;
      out("active").textContent = Math.round(l0 * 512);
      out("mu").textContent = fmt(mu, 3).replace(/0$/, ""); out("sc").textContent = sc.toFixed(1) + "×";
      out("mu-bar").style.transform = `scaleX(${-mu / 2.5})`; out("sc-bar").style.transform = `scaleX(${sc / 10})`;
      scrub.value = e; scrub.style.setProperty("--fill", (e / 99) * 100 + "%"); scrub.setAttribute("aria-valuetext", `Epoch ${e + 1}`);
      if (chart.setEpoch) chart.setEpoch(e);
    };
    const tick = (t) => {
      // holds are shown longer because they are rare and easy to miss
      const wait = describe()[1] === "is-hold" ? 1900 : e === 99 ? 3000 : 170;
      if (t - last >= wait) { last = t; e = (e + 1) % 100; render(); }
      raf = requestAnimationFrame(tick);
    };
    const setPlaying = (on) => {
      cancelAnimationFrame(raf); playing = on; last = performance.now();
      root.classList.toggle("is-playing", on); playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
      if (on) raf = requestAnimationFrame(tick);
    };
    playBtn.addEventListener("click", () => { want = !playing; setPlaying(want); });
    $('[data-act="restart"]', root).addEventListener("click", () => { e = 0; render(); want = true; setPlaying(true); });
    scrub.addEventListener("input", () => { want = false; setPlaying(false); e = +scrub.value; render(); });
    chart.addEventListener("redraw", render);
    chart.addEventListener("click", (event) => { want = false; setPlaying(false); e = chart.epochAt(event.clientX - chart.getBoundingClientRect().left); render(); });
    if (calm) { e = 99; want = false; }
    render();
    whileVisible(root, (on) => setPlaying(on && want));
  })();

  // ---------- search race, in real time at the measured CPU latencies ----------
  (() => {
    const root = $("#race"), out = (k) => $(`[data-c="${k}"]`, root), SECONDS = 10;
    const lanes = [["dense", 85.7, C.dense], ["ours", 7.5, C.ours]].map(([k, ms, color]) => ({ k, ms, color, cv: $(`[data-lane="${k}"]`, root), drawn: -1 }));
    const total = Math.floor((SECONDS * 1000) / 7.5);
    const paint = (lane, n) => {
      const { cv } = lane, cx = cv.getContext("2d"), r = cv.getBoundingClientRect(), k = Math.min(2, devicePixelRatio || 1);
      if (!r.width) return;
      cv.width = r.width * k; cv.height = r.height * k; cx.scale(k, k);
      const s = Math.floor(Math.sqrt((r.width * r.height) / (total * 1.12))), rows = Math.floor(r.height / s);
      cx.fillStyle = lane.color;
      for (let i = 0; i < n; i++) cx.fillRect(Math.floor(i / rows) * s, (i % rows) * s, s - 1.5, s - 1.5);
    };
    const show = (sec) => {
      out("t").textContent = sec.toFixed(1);
      lanes.forEach((l) => { const n = Math.floor((sec * 1000) / l.ms); if (n !== l.drawn) { l.drawn = n; paint(l, n); out(l.k).textContent = fmt(n); } });
    };
    let raf = 0, t0 = 0;
    const tick = (t) => { t0 = t0 || t; const sec = (t - t0) / 1000; show(Math.min(sec, SECONDS)); if (sec > SECONDS + 4) t0 = t; raf = requestAnimationFrame(tick); };
    new ResizeObserver(() => lanes.forEach((l) => paint(l, Math.max(0, l.drawn)))).observe(root);
    if (calm) return show(SECONDS);
    whileVisible(root, (on) => { cancelAnimationFrame(raf); if (on) { t0 = 0; raf = requestAnimationFrame(tick); } });
  })();

  // ---------- BibTeX ----------
  const copy = $("#copy-bib");
  copy.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($(".bibtex").textContent); copy.textContent = "Copied"; } catch { copy.textContent = "Press Ctrl/⌘ C"; getSelection().selectAllChildren($(".bibtex")); }
    setTimeout(() => { copy.textContent = "Copy"; }, 2000);
  });
});

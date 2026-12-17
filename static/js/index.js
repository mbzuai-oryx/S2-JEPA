document.addEventListener("DOMContentLoaded", () => {
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  }

  const topButton = document.querySelector(".scroll-to-top");
  const worksButton = document.querySelector(".more-works-btn");
  const worksPanel = document.querySelector(".more-works-dropdown");
  const closeButton = document.querySelector(".close-btn");

  // Cycles through the tabs. The progress line under the active tab is a CSS
  // animation, and its end moves to the next tab, so pausing it pauses the loop.
  // Returns a function that stops the loop.
  const initTabLoop = (root, tabs, selectTab) => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return () => {};

    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab-loop-button";
    button.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path class="icon-pause" d="M4 3h3v10H4zM9 3h3v10H9z"/><path class="icon-play" d="M5 3l8 5-8 5z"/></svg>';
    root.querySelector('[role="tablist"]').after(button);

    const setLooping = (on) => {
      root.classList.toggle("is-looping", on);
      const label = on ? "Pause automatic switching" : "Switch tabs automatically";
      button.setAttribute("aria-label", label);
      button.title = label;
    };

    root.addEventListener("animationend", (event) => {
      if (event.animationName !== "tab-progress") return;
      selectTab(tabs[(tabs.indexOf(event.target) + 1) % tabs.length]);
    });

    const holds = new Set(["offscreen"]);
    const hold = (reason, on) => {
      if (on) holds.add(reason);
      else holds.delete(reason);
      root.classList.toggle("is-held", holds.size > 0);
    };
    // The button is left out so that pressing play starts the loop right away.
    tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls"))).forEach((panel) => {
      panel.addEventListener("pointerenter", (event) => {
        if (event.pointerType === "mouse") hold("hover", true);
      });
      panel.addEventListener("pointerleave", () => hold("hover", false));
      panel.addEventListener("focusin", () => hold("focus", true));
      panel.addEventListener("focusout", () => hold("focus", false));
      panel.addEventListener("scroll", () => setLooping(false), { capture: true, passive: true });
    });
    new IntersectionObserver(([entry]) => hold("offscreen", !entry.isIntersecting), {
      rootMargin: "-25% 0px",
    }).observe(root);

    button.addEventListener("click", () => setLooping(!root.classList.contains("is-looping")));
    root.classList.add("is-held");
    setLooping(true);
    return () => setLooping(false);
  };

  const initTabs = (root) => {
    const tabs = [...root.querySelectorAll('[role="tab"]')];

    const selectTab = (tab, focus = false) => {
      tabs.forEach((candidate) => {
        const selected = candidate === tab;
        candidate.setAttribute("aria-selected", String(selected));
        candidate.tabIndex = selected ? 0 : -1;
        const panel = document.getElementById(candidate.getAttribute("aria-controls"));
        panel.hidden = !selected;
        if (!selected) {
          panel.querySelectorAll("video").forEach((video) => video.pause());
        }
      });
      if (focus) tab.focus();
    };

    const stopLoop = initTabLoop(root, tabs, selectTab);

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => {
        stopLoop();
        selectTab(tab);
      });
      tab.addEventListener("keydown", (event) => {
        const offsets = {
          "ArrowLeft": -1,
          "ArrowRight": 1,
          "Home": -index,
          "End": tabs.length - index - 1,
        };

        if (event.key in offsets) {
          event.preventDefault();
          stopLoop();
          const nextIndex = (index + offsets[event.key] + tabs.length) % tabs.length;
          selectTab(tabs[nextIndex], true);
        } else if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          stopLoop();
          selectTab(tab);
        }
      });
    });

    const videoTabs = tabs.flatMap((tab) => {
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      const video = panel.querySelector("video");
      return video ? [{ tab, video }] : [];
    });

    videoTabs.forEach(({ tab, video }, index) => {
      video.addEventListener("ended", () => {
        if (tab.getAttribute("aria-selected") !== "true") return;

        const next = videoTabs[(index + 1) % videoTabs.length];
        selectTab(next.tab);
        next.video.currentTime = 0;

        const playback = next.video.play();
        if (playback) playback.catch(() => {});
      });
    });
  };

  document.querySelectorAll("[data-tabs]").forEach(initTabs);

  const setWorksOpen = (open) => {
    worksButton.setAttribute("aria-expanded", String(open));
    worksPanel.hidden = !open;
  };

  worksButton.addEventListener("click", () => {
    setWorksOpen(worksButton.getAttribute("aria-expanded") !== "true");
  });
  closeButton.addEventListener("click", () => setWorksOpen(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setWorksOpen(false);
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".more-works-container")) setWorksOpen(false);
  });

  window.addEventListener("scroll", () => {
    topButton.classList.toggle("is-visible", window.scrollY > 500);
  }, { passive: true });
  topButton.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
});

"use strict";

(function () {
  /* ------------------------------------------------------------------------
     1. Accessible Tab Groups (Method & Results)
     ------------------------------------------------------------------------ */
  function initTabs() {
    const groups = document.querySelectorAll("[data-tabs]");
    groups.forEach((group) => {
      const buttons = Array.from(group.querySelectorAll('[role="tab"]'));
      const panels = Array.from(group.querySelectorAll('[role="tabpanel"]'));

      function activate(targetId) {
        buttons.forEach((btn) => {
          const active = btn.getAttribute("data-tab-target") === targetId;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
          btn.setAttribute("tabindex", active ? "0" : "-1");
        });
        panels.forEach((panel) => {
          const active = panel.id === targetId;
          panel.classList.toggle("is-active", active);
          panel.hidden = !active;
        });
      }

      buttons.forEach((btn, idx) => {
        btn.addEventListener("click", () => {
          activate(btn.getAttribute("data-tab-target"));
        });
        btn.addEventListener("keydown", (event) => {
          let nextIdx = -1;
          if (event.key === "ArrowRight") {
            nextIdx = (idx + 1) % buttons.length;
          } else if (event.key === "ArrowLeft") {
            nextIdx = (idx - 1 + buttons.length) % buttons.length;
          }
          if (nextIdx >= 0) {
            event.preventDefault();
            buttons[nextIdx].focus();
            activate(buttons[nextIdx].getAttribute("data-tab-target"));
          }
        });
      });
    });
  }

  /* ------------------------------------------------------------------------
     2. Diagnostic Horizontal Bar Chart (Table 11)
     ------------------------------------------------------------------------ */
  const FLIP_DATA = {
    full: {
      sub: "Full Counterfactual Paired Test Set (83 pairs, 10 videos): Flip Rate (↑)",
      max: 60,
      rows: [
        { name: "MISA + CATI", val: 47.0, label: "47.0%", cls: "is-ours" },
        { name: "MISA", val: 15.7, label: "15.7%", cls: "is-misa" },
        { name: "SimToken", val: 3.6, label: "3.6%", cls: "" },
        { name: "TGS-Agent", val: 1.2, label: "1.2%", cls: "" },
        { name: "OISA-1B", val: 0.0, label: "0.0%", cls: "" },
        { name: "EEMC", val: 0.0, label: "0.0%", cls: "" },
      ],
    },
    nonoverlap: {
      sub: "Non-overlap Videos (49 pairs, 6 videos unseen in train): Flip Rate (↑)",
      max: 60,
      rows: [
        { name: "MISA + CATI", val: 51.0, label: "51.0%", cls: "is-ours" },
        { name: "MISA", val: 18.4, label: "18.4%", cls: "is-misa" },
        { name: "SimToken", val: 6.1, label: "6.1%", cls: "" },
        { name: "TGS-Agent", val: 0.0, label: "0.0%", cls: "" },
        { name: "OISA-1B", val: 0.0, label: "0.0%", cls: "" },
        { name: "EEMC", val: 0.0, label: "0.0%", cls: "" },
      ],
    },
    rephrased: {
      sub: "Rephrased Expressions Control (83 pairs): Flip Rate (↑)",
      max: 60,
      rows: [
        { name: "MISA + CATI", val: 38.8, label: "38.8%", cls: "is-ours" },
        { name: "MISA", val: 14.3, label: "14.3%", cls: "is-misa" },
        { name: "SimToken", val: 8.2, label: "8.2%", cls: "" },
        { name: "TGS-Agent", val: 8.2, label: "8.2%", cls: "" },
        { name: "OISA-1B", val: 4.1, label: "4.1%", cls: "" },
        { name: "EEMC", val: 0.0, label: "0.0%", cls: "" },
      ],
    },
  };

  function renderBarList(containerEl, subEl, spec) {
    subEl.textContent = spec.sub;
    const frag = document.createDocumentFragment();

    spec.rows.forEach((item) => {
      const row = document.createElement("div");
      row.className = "bar-row" + (item.cls ? " " + item.cls : "");

      const name = document.createElement("div");
      name.className = "bar-name";
      name.textContent = item.name;

      const track = document.createElement("div");
      track.className = "bar-track";

      const fill = document.createElement("div");
      fill.className = "bar-fill";
      const pct = Math.max(item.val > 0 ? 2 : 0, Math.min(100, (item.val / spec.max) * 100));
      fill.style.width = pct.toFixed(1) + "%";
      track.appendChild(fill);

      const val = document.createElement("div");
      val.className = "bar-val";
      val.textContent = item.label;

      row.appendChild(name);
      row.appendChild(track);
      row.appendChild(val);
      frag.appendChild(row);
    });

    containerEl.replaceChildren(frag);
  }

  function initDiagnosticCharts() {
    const flipList = document.getElementById("flip-chart-bars");
    const flipSub = document.getElementById("flip-chart-sub");
    const flipBtns = Array.from(document.querySelectorAll("[data-flip-split]"));

    if (flipList && flipSub) {
      const setFlip = (key) => {
        flipBtns.forEach((btn) => {
          const active = btn.getAttribute("data-flip-split") === key;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        renderBarList(flipList, flipSub, FLIP_DATA[key] || FLIP_DATA.full);
      };
      flipBtns.forEach((btn) => {
        btn.addEventListener("click", () => setFlip(btn.getAttribute("data-flip-split")));
      });
      setFlip("full");
    }
  }

  /* ------------------------------------------------------------------------
     4. Accessible Figure Lightbox
     ------------------------------------------------------------------------ */
  function initLightbox() {
    const modal = document.getElementById("lightbox");
    const modalImg = document.getElementById("lightbox-img");
    const modalCap = document.getElementById("lightbox-caption");
    const closeBtn = document.getElementById("lightbox-close");
    if (!modal || !modalImg || !modalCap || !closeBtn) return;

    let lastTrigger = null;

    function openLightbox(triggerBtn) {
      const img = triggerBtn.querySelector("img");
      if (!img) return;
      lastTrigger = triggerBtn;
      modalImg.setAttribute("src", img.getAttribute("src") || "");
      modalImg.setAttribute("alt", img.getAttribute("alt") || "");
      modalCap.textContent = triggerBtn.getAttribute("data-caption") || img.getAttribute("alt") || "";
      modal.classList.add("is-open");
      modal.setAttribute("aria-hidden", "false");
      closeBtn.focus();
    }

    function closeLightbox() {
      modal.classList.remove("is-open");
      modal.setAttribute("aria-hidden", "true");
      modalImg.removeAttribute("src");
      if (lastTrigger) {
        lastTrigger.focus();
        lastTrigger = null;
      }
    }

    document.querySelectorAll(".figure-btn").forEach((btn) => {
      btn.addEventListener("click", () => openLightbox(btn));
    });

    closeBtn.addEventListener("click", closeLightbox);
    modal.addEventListener("click", (event) => {
      if (event.target === modal) {
        closeLightbox();
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && modal.classList.contains("is-open")) {
        closeLightbox();
      }
    });
  }

  /* ------------------------------------------------------------------------
     5. Copy BibTeX Button with inline feedback
     ------------------------------------------------------------------------ */
  function initBibtexCopy() {
    const btn = document.getElementById("copy-bibtex-btn");
    const pre = document.getElementById("bibtex-code");
    if (!btn || !pre) return;

    let resetTimer = null;

    function showFeedback(label, ok) {
      btn.textContent = label;
      btn.classList.toggle("is-copied", ok);
      if (resetTimer) {
        window.clearTimeout(resetTimer);
      }
      resetTimer = window.setTimeout(() => {
        btn.textContent = "Copy BibTeX";
        btn.classList.remove("is-copied");
      }, 2200);
    }

    btn.addEventListener("click", () => {
      const text = pre.textContent || "";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          () => showFeedback("Copied!", true),
          () => showFeedback("Copy failed", false)
        );
      } else {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        let ok = false;
        try {
          ok = document.execCommand("copy");
        } catch (_err) {
          ok = false;
        }
        document.body.removeChild(area);
        showFeedback(ok ? "Copied!" : "Copy failed", ok);
      }
    });
  }

  /* ------------------------------------------------------------------------
     6. Scroll-Spy Active Nav Links
     ------------------------------------------------------------------------ */
  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
    if (!links.length || typeof IntersectionObserver === "undefined") return;

    const map = new Map();
    links.forEach((link) => {
      const id = link.getAttribute("href").slice(1);
      const section = document.getElementById(id);
      if (section) {
        map.set(section, link);
      }
    });

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            links.forEach((l) => l.classList.remove("is-active"));
            const activeLink = map.get(entry.target);
            if (activeLink) activeLink.classList.add("is-active");
          }
        });
      },
      { rootMargin: "-25% 0px -65% 0px", threshold: 0 }
    );

    map.forEach((_link, section) => observer.observe(section));
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initDiagnosticCharts();
    initLightbox();
    initBibtexCopy();
    initScrollSpy();
  });
})();

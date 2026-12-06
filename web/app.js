(() => {
  const state = {
    query: "",
    hasSearched: false,
    topK: 5,
    kind: "all",
    view: "both",
    k1: 1.5,
    b: 0.75,
    evalLoaded: false,
  };

  const navLinks = document.querySelectorAll(".nav-link");
  const tabPanels = document.querySelectorAll(".tab-panel");
  const brandHome = document.getElementById("brandHome");
  const searchShell = document.getElementById("searchShell");
  const searchForm = document.getElementById("searchForm");
  const queryInput = document.getElementById("queryInput");
  const clearBtn = document.getElementById("clearBtn");
  const viewSelect = document.getElementById("viewSelect");
  const kindSelect = document.getElementById("kindSelect");
  const topKSelect = document.getElementById("topKSelect");
  const toggleTuningBtn = document.getElementById("toggleTuningBtn");
  const tuningPanel = document.getElementById("tuningPanel");
  const tuningSummary = document.getElementById("tuningSummary");
  const k1Slider = document.getElementById("k1Slider");
  const bSlider = document.getElementById("bSlider");
  const k1Value = document.getElementById("k1Value");
  const bValue = document.getElementById("bValue");
  const resetTuningBtn = document.getElementById("resetTuningBtn");
  const crisisBanner = document.getElementById("crisisBanner");
  const resultsArea = document.getElementById("resultsArea");
  const metaStrip = document.getElementById("metaStrip");
  const resultsGrid = document.getElementById("resultsGrid");
  const metaTfidf = document.getElementById("metaTfidf");
  const metaBm25 = document.getElementById("metaBm25");
  const listTfidf = document.getElementById("listTfidf");
  const listBm25 = document.getElementById("listBm25");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function highlightText(text, words) {
    let safe = escapeHtml(text);
    if (!words || !words.length) return safe;
    const sorted = [...words].sort((a, b) => b.length - a.length);
    for (const w of sorted) {
      const escaped = w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      safe = safe.replace(new RegExp(`(${escaped})`, "gi"), "<mark>$1</mark>");
    }
    return safe;
  }

  function switchTab(tabName) {
    navLinks.forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    tabPanels.forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
    if (tabName === "evaluation" && !state.evalLoaded) {
      loadEvaluation();
    }
  }

  function resetToHome() {
    state.query = "";
    state.hasSearched = false;
    queryInput.value = "";
    clearBtn.classList.add("hidden");
    searchShell.classList.add("is-home");
    searchShell.classList.remove("is-compact");
    resultsArea.classList.add("hidden");
    crisisBanner.classList.add("hidden");
    switchTab("search");
    queryInput.focus();
  }

  function updateTuningLabels() {
    k1Value.textContent = state.k1.toFixed(2);
    bValue.textContent = state.b.toFixed(2);
    tuningSummary.textContent = `${state.k1.toFixed(1)} / ${state.b.toFixed(2)}`;
  }

  function renderList(container, items, highlightWords, overlapSet) {
    if (!items.length) {
      container.innerHTML = `<div class="empty-msg">Tidak ada hasil.</div>`;
      return;
    }

    container.innerHTML = items
      .map((r) => {
        const kindLabel = r.kind === "curhat" ? "Curhat" : "Artikel";
        const overlapPill =
          state.view === "both" && overlapSet.has(r.doc_id)
            ? `<span class="pill pill-overlap">Irisan</span>`
            : "";
        return `
          <article class="result-item">
            <div class="result-title-row">
              <span class="result-rank">${r.rank}.</span>
              <a class="result-title" href="${escapeHtml(r.url)}" target="_blank" rel="noopener noreferrer">
                ${escapeHtml(r.title)}
              </a>
            </div>
            <div class="result-meta">
              <span class="pill">${kindLabel}</span>
              <span>${escapeHtml(r.date || "—")}</span>
              <span>· ${r.score.toFixed(3)}</span>
              ${overlapPill}
            </div>
            <p class="result-snippet">${highlightText(r.snippet, highlightWords)}</p>
          </article>
        `;
      })
      .join("");
  }

  async function runSearch() {
    const q = state.query.trim();
    if (!q) {
      resetToHome();
      return;
    }

    state.hasSearched = true;
    searchShell.classList.remove("is-home");
    searchShell.classList.add("is-compact");
    resultsArea.classList.remove("hidden");

    const params = new URLSearchParams({
      q,
      top_k: String(state.topK),
      kind: state.kind,
      k1: String(state.k1),
      b: String(state.b),
    });

    try {
      const res = await fetch(`/api/search?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      crisisBanner.classList.toggle("hidden", !data.crisis_detected);

      const terms = data.preprocessing.terms || [];
      const termsHtml = terms.length
        ? terms.map((t) => `<span class="term-chip">${escapeHtml(t)}</span>`).join("")
        : `<span>—</span>`;

      const overlapPart =
        state.view === "both"
          ? `<span>Irisan: <strong>${data.overlap_count}/${data.top_k}</strong></span>`
          : "";

      metaStrip.innerHTML = `<span>Term: ${termsHtml}</span>${overlapPart}`;

      metaTfidf.textContent = `${data.tfidf.total_matched} · ${data.tfidf.ms.toFixed(1)} ms`;
      metaBm25.textContent = `${data.bm25.total_matched} · ${data.bm25.ms.toFixed(1)} ms`;

      const overlapSet = new Set(data.overlap_ids || []);
      renderList(listTfidf, data.tfidf.results, data.highlight_words, overlapSet);
      renderList(listBm25, data.bm25.results, data.highlight_words, overlapSet);
    } catch (err) {
      metaStrip.textContent = `Gagal memuat hasil: ${err.message}`;
    }
  }

  async function loadEvaluation() {
    try {
      const res = await fetch("/api/evaluation");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.evalLoaded = true;

      const c = data.corpus;
      const wl = data.win_loss;
      const byMethod = Object.fromEntries((data.summary || []).map((r) => [r.method, r]));
      const tfidf = byMethod.tfidf || {};
      const bm25 = byMethod.bm25 || {};

      document.getElementById("kpiGrid").innerHTML = `
        <div class="kpi-box">
          <div class="kpi-label">Dokumen</div>
          <div class="kpi-val">${c.n_docs.toLocaleString("id-ID")}</div>
          <div class="kpi-sub">${c.artikel_count} artikel · ${c.curhat_count} curhat</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Term Unik</div>
          <div class="kpi-val">${c.n_unique_terms.toLocaleString("id-ID")}</div>
          <div class="kpi-sub">${c.avg_doc_len} term/dok</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">MAP BM25</div>
          <div class="kpi-val" style="color: var(--bm25)">${(bm25.map || 0).toFixed(4)}</div>
          <div class="kpi-sub">TF-IDF ${(tfidf.map || 0).toFixed(4)}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">BM25 vs TF-IDF</div>
          <div class="kpi-val">${wl.bm25_wins} : ${wl.tfidf_wins}</div>
          <div class="kpi-sub">Wilcoxon p = ${wl.p_value ?? "—"}</div>
        </div>
      `;

      const metrics = ["p5", "p10", "r10", "f1_10", "map", "ndcg10"];
      const labels = { tfidf: "TF-IDF VSM", bm25: "Okapi BM25" };
      document.querySelector("#summaryTable tbody").innerHTML = ["tfidf", "bm25"]
        .map((m) => {
          const row = byMethod[m];
          if (!row) return "";
          const other = byMethod[m === "tfidf" ? "bm25" : "tfidf"] || {};
          const cells = metrics
            .map((k) => `<td class="${row[k] > (other[k] ?? -1) ? "win-num" : ""}">${Number(row[k]).toFixed(4)}</td>`)
            .join("");
          return `
            <tr>
              <td><span class="tag-${m}">${labels[m]}</span></td>
              ${cells}
              <td>${Number(row.ms).toFixed(2)}</td>
            </tr>
          `;
        })
        .join("");

      const pqBody = document.querySelector("#perQueryTable tbody");
      pqBody.innerHTML = (data.per_query || [])
        .map((r) => {
          const winnerHtml =
            r.winner === "bm25"
              ? `<span class="tag-bm25">BM25</span>`
              : r.winner === "tfidf"
              ? `<span class="tag-tfidf">TF-IDF</span>`
              : `Seri`;
          return `
            <tr data-query="${escapeHtml(r.query)}">
              <td><strong>${escapeHtml(r.query_id)}</strong></td>
              <td>${escapeHtml(r.query)}</td>
              <td>${r.tfidf_p10.toFixed(2)} / ${r.bm25_p10.toFixed(2)}</td>
              <td class="${r.winner === "tfidf" ? "win-num" : ""}">${r.tfidf_ap.toFixed(3)}</td>
              <td class="${r.winner === "bm25" ? "win-num" : ""}">${r.bm25_ap.toFixed(3)}</td>
              <td>
                <div class="bar-pair">
                  <div class="bar-track"><div class="bar-tfidf" style="width:${(r.tfidf_ap * 100).toFixed(1)}%"></div></div>
                  <div class="bar-track"><div class="bar-bm25" style="width:${(r.bm25_ap * 100).toFixed(1)}%"></div></div>
                </div>
              </td>
              <td>${winnerHtml}</td>
            </tr>
          `;
        })
        .join("");

      pqBody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          const q = tr.dataset.query;
          queryInput.value = q;
          state.query = q;
          clearBtn.classList.remove("hidden");
          switchTab("search");
          runSearch();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      });

      document.getElementById("chartsGrid").innerHTML = (data.charts || [])
        .map(
          (ch, idx) => `
          <div class="chart-item ${idx === 0 ? "wide" : ""}">
            <h3>${escapeHtml(ch.title)}</h3>
            <img src="${escapeHtml(ch.url)}" alt="${escapeHtml(ch.title)}" loading="lazy" />
          </div>
        `
        )
        .join("");
    } catch (err) {
      document.getElementById("kpiGrid").innerHTML = `<div class="empty-msg">Gagal memuat evaluasi: ${escapeHtml(err.message)}</div>`;
    }
  }

  navLinks.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  brandHome.addEventListener("click", resetToHome);

  queryInput.addEventListener("input", () => {
    clearBtn.classList.toggle("hidden", !queryInput.value.length);
  });

  clearBtn.addEventListener("click", () => {
    queryInput.value = "";
    clearBtn.classList.add("hidden");
    queryInput.focus();
  });

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    state.query = queryInput.value;
    runSearch();
  });

  viewSelect.addEventListener("change", () => {
    state.view = viewSelect.value;
    resultsGrid.className = `results-grid mode-${state.view}`;
    if (state.hasSearched) runSearch();
  });

  kindSelect.addEventListener("change", () => {
    state.kind = kindSelect.value;
    if (state.hasSearched) runSearch();
  });

  topKSelect.addEventListener("change", () => {
    state.topK = Number(topKSelect.value);
    if (state.hasSearched) runSearch();
  });

  toggleTuningBtn.addEventListener("click", () => {
    const isHidden = tuningPanel.classList.toggle("hidden");
    toggleTuningBtn.setAttribute("aria-expanded", String(!isHidden));
  });

  let tuningTimer = null;
  function onTuningChange() {
    state.k1 = Number(k1Slider.value);
    state.b = Number(bSlider.value);
    updateTuningLabels();
    if (!state.hasSearched) return;
    clearTimeout(tuningTimer);
    tuningTimer = setTimeout(runSearch, 120);
  }

  k1Slider.addEventListener("input", onTuningChange);
  bSlider.addEventListener("input", onTuningChange);

  resetTuningBtn.addEventListener("click", () => {
    k1Slider.value = "1.5";
    bSlider.value = "0.75";
    onTuningChange();
  });

  updateTuningLabels();
})();

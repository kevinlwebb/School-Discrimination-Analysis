(function () {
  "use strict";

  const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
  const fmtRate = (n) => Number(n || 0).toFixed(2);
  const fmtPct = (n) => Number(n || 0).toFixed(1) + "%";

  const LABEL_KEY = {
    by_level: "school_level_label",
    by_year: "year",
    by_locale: "locale_group",
    by_majority: "majority_group",
  };

  let summaryData = null;

  function renderDimension(dim) {
    if (!summaryData || !summaryData[dim]) return;
    const raw = summaryData[dim];
    const rows = Array.isArray(raw) ? raw.slice() : (raw.table || []).slice();
    const labelKey = LABEL_KEY[dim];

    if (dim === "by_year") {
      rows.sort((a, b) => Number(a.year) - Number(b.year));
    } else {
      rows.sort((a, b) => b.weighted_rate_per_1k - a.weighted_rate_per_1k);
    }

    const maxRate = Math.max(...rows.map((r) => r.weighted_rate_per_1k || 0), 0.01);
    const barList = document.getElementById("breakdownBars");
    const tbody = document.querySelector("#breakdownTable tbody");

    barList.innerHTML = rows
      .map((r, idx) => {
        const pct = Math.max(3, (r.weighted_rate_per_1k / maxRate) * 100);
        const isTop = idx === 0 && dim !== "by_year";
        return `
          <div class="bar-row ${isTop ? "is-top" : ""}">
            <strong>${r[labelKey]}</strong>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="mono" style="text-align:right">${fmtRate(r.weighted_rate_per_1k)} / 1k</span>
          </div>`;
      })
      .join("");

    tbody.innerHTML = rows
      .map(
        (r) => `
          <tr>
            <td><strong>${r[labelKey]}</strong></td>
            <td class="num">${fmtInt(r.n_school_years)}</td>
            <td class="num">${fmtInt(r.total_enrollment)}</td>
            <td class="num">${fmtInt(r.total_allegations)}</td>
            <td class="num">${fmtRate(r.weighted_rate_per_1k)}</td>
            <td class="num">${fmtPct(r.pct_reporting_any)}</td>
          </tr>`
      )
      .join("");
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderDimension(btn.dataset.dim);
    });
  });

  // Lightbox for figures
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const closeBox = () => { lightbox.hidden = true; };

  document.querySelectorAll(".fig-card").forEach((card) => {
    card.addEventListener("click", () => {
      lightboxImg.src = card.dataset.src;
      lightboxCap.textContent = card.dataset.caption || "";
      lightbox.hidden = false;
    });
  });

  document.getElementById("lightboxClose").addEventListener("click", closeBox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeBox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeBox();
  });

  fetch("data/summary.json")
    .then((r) => r.json())
    .then((data) => {
      summaryData = data;
      if (data.panel) {
        document.getElementById("kpiObs").textContent = fmtInt(data.panel.n_school_years);
        document.getElementById("kpiSchools").textContent = fmtInt(data.panel.n_unique_schools);
        document.getElementById("kpiDistricts").textContent = fmtInt(data.panel.n_unique_districts);
        document.getElementById("kpiZero").textContent = fmtPct(data.panel.pct_zero_race_allegations);
      }
      if (data.built_at_utc) {
        document.getElementById("buildStamp").textContent = "Updated " + data.built_at_utc.slice(0, 10);
      }
      renderDimension("by_level");
    })
    .catch((err) => {
      console.error("Failed to load summary.json", err);
    });
})();

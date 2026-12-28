(function () {
  "use strict";

  const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
  const fmtRate = (n) => Number(n || 0).toFixed(2);
  const fmtPct = (n) => Number(n || 0).toFixed(1) + "%";

  const META = {
    by_level: {
      key: "school_level_label",
      caption:
        "Middle schools account for 56.8% of all race-based allegations despite representing 22% of enrollment (6.06× Elementary incidence rate in a district-clustered Negative Binomial GLM).",
    },
    by_year: {
      key: "year",
      caption:
        "Weighted statewide rates rose from 0.22 per 1k students in 2015 to 0.32 in 2017, dipped during remote learning in 2020 (0.25), and rebounded to 0.27 in 2021.",
    },
    by_locale: {
      key: "locale_group",
      caption:
        "Town and rural districts report higher raw rates per 1,000 students than large city districts—largely driven by district-level reporting differences.",
    },
    by_majority: {
      key: "majority_group",
      caption:
        "Unadjusted rates appear highest in Majority-White schools (0.37/1k), but that gap disappears once district reporting regimes and school level are controlled.",
    },
  };

  let summaryData = null;

  function renderDimension(dim) {
    if (!summaryData || !summaryData[dim]) return;
    const raw = summaryData[dim];
    const rows = Array.isArray(raw) ? raw.slice() : (raw.table || []).slice();
    const { key, caption } = META[dim];

    document.getElementById("dimCaption").textContent = caption;

    if (dim === "by_year") rows.sort((a, b) => Number(a.year) - Number(b.year));
    else rows.sort((a, b) => b.weighted_rate_per_1k - a.weighted_rate_per_1k);

    const maxRate = Math.max(...rows.map((r) => r.weighted_rate_per_1k || 0), 0.01);
    const chart = document.getElementById("breakdownBars");
    const tbody = document.querySelector("#breakdownTable tbody");

    chart.innerHTML = rows
      .map((r, idx) => {
        const pct = Math.max(4, (r.weighted_rate_per_1k / maxRate) * 96);
        const isTop = idx === 0 && dim !== "by_year";
        return `
          <div class="lolli-row ${isTop ? "is-top" : ""}">
            <span class="lolli-label">${r[key]}</span>
            <div class="lolli-track">
              <div class="lolli-stem" style="width:${pct.toFixed(1)}%">
                <span class="lolli-dot"></span>
              </div>
            </div>
            <span class="lolli-val">${fmtRate(r.weighted_rate_per_1k)}/1k</span>
          </div>`;
      })
      .join("");

    tbody.innerHTML = rows
      .map(
        (r) => `
          <tr>
            <td><strong>${r[key]}</strong></td>
            <td class="num">${fmtInt(r.n_school_years)}</td>
            <td class="num">${fmtInt(r.total_enrollment)}</td>
            <td class="num">${fmtInt(r.total_allegations)}</td>
            <td class="num">${fmtRate(r.weighted_rate_per_1k)}</td>
            <td class="num">${fmtPct(r.pct_reporting_any)}</td>
          </tr>`
      )
      .join("");
  }

  document.querySelectorAll(".dim-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".dim-tab").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderDimension(btn.dataset.dim);
    });
  });

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const closeBox = () => { lightbox.hidden = true; };

  document.querySelectorAll(".plate").forEach((card) => {
    card.addEventListener("click", () => {
      lightboxImg.src = card.dataset.src;
      lightboxCap.textContent = card.dataset.caption || "";
      lightbox.hidden = false;
    });
  });
  document.getElementById("lightboxClose").addEventListener("click", closeBox);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeBox(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBox(); });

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
        document.getElementById("buildStamp").textContent = "BUILT " + data.built_at_utc.slice(0, 10);
      }
      renderDimension("by_level");
    })
    .catch((err) => console.error("Failed to load summary.json", err));
})();

(function(global){
  const PITCH_LABELS = {
    FF: "Four-Seam",
    SI: "Sinker",
    FT: "Two-Seam",
    FC: "Cutter",
    SL: "Slider",
    CH: "Changeup",
    CU: "Curveball",
    KC: "Knuckle Curve",
    FS: "Splitter",
    ST: "Sweeper",
    SV: "Slurve",
    EP: "Eephus",
    KN: "Knuckleball",
  };

  function safeNum(...values){
    for (const value of values) {
      const numeric = Number(value);
      if (Number.isFinite(numeric)) return numeric;
    }
    return null;
  }

  function clamp(value, min, max){
    return Math.min(max, Math.max(min, value));
  }

  function esc(value){
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pctLabel(value, digits = 0){
    const numeric = safeNum(value);
    if (numeric == null) return "--";
    const normalized = numeric > 1 ? numeric : numeric * 100;
    return `${normalized.toFixed(digits)}%`;
  }

  function avgLabel(value){
    const numeric = safeNum(value);
    return numeric == null ? "--" : numeric.toFixed(3);
  }

  function evLabel(value){
    const numeric = safeNum(value);
    return numeric == null ? "--" : `${numeric.toFixed(1)} mph`;
  }

  function pitchLabel(code){
    return PITCH_LABELS[String(code || "").toUpperCase()] || String(code || "--").toUpperCase();
  }

  function normalizeUsage(value){
    const numeric = safeNum(value);
    if (numeric == null) return 0;
    return numeric > 1 ? numeric / 100 : numeric;
  }

  function pitcherRows(pitcher){
    const splitMap = pitcher?.pitch_type_splits || {};
    const usageMap = pitcher?.pitch_usage || {};
    const keys = new Set([
      ...Object.keys(splitMap || {}),
      ...Object.keys(usageMap || {}),
    ]);
    return [...keys].map((code) => {
      const split = splitMap?.[code] || {};
      return {
        code,
        usage: normalizeUsage(split.usage_pct ?? split.usage ?? usageMap?.[code]),
        avg_allowed: safeNum(split.avg_allowed, split.avgAllowed),
        xwoba_allowed: safeNum(split.xwoba_allowed, split.xwobaAllowed),
        whiff_rate: safeNum(split.whiff_rate, split.whiffRate),
        ev_allowed: safeNum(split.ev_allowed, split.evAllowed),
      };
    }).filter((row) => row.usage > 0 || row.avg_allowed != null || row.xwoba_allowed != null || row.whiff_rate != null || row.ev_allowed != null)
      .sort((a, b) => b.usage - a.usage);
  }

  function batterRows(batter){
    const splitMap = batter?.pitch_type_splits || {};
    return Object.entries(splitMap).map(([code, split]) => ({
      code,
      avg: safeNum(split.avg, split.ba),
      xwoba: safeNum(split.xwoba, split.xwOBA),
      whiff: safeNum(split.whiff, split.whiff_rate, split.whiffRate),
      ev: safeNum(split.ev, split.avg_ev, split.avgEV),
    })).filter((row) => row.avg != null || row.xwoba != null || row.whiff != null || row.ev != null);
  }

  function compositeScore(row){
    const xwoba = safeNum(row?.xwoba);
    const avg = safeNum(row?.avg);
    if (xwoba == null && avg == null) return null;
    return ((xwoba ?? 0.300) * 0.7) + ((avg ?? 0.240) * 0.3);
  }

  function primaryPitch(rows){
    return rows.length ? rows[0].code : null;
  }

  function collectRows(pitcher, batter){
    const pitcherData = pitcherRows(pitcher);
    const batterData = batterRows(batter);
    const order = [];
    const seen = new Set();
    pitcherData.forEach((row) => {
      if (!seen.has(row.code)) {
        seen.add(row.code);
        order.push(row.code);
      }
    });
    batterData.forEach((row) => {
      if (!seen.has(row.code)) {
        seen.add(row.code);
        order.push(row.code);
      }
    });
    return order.map((code) => ({
      code,
      pitcher: pitcherData.find((row) => row.code === code) || null,
      batter: batterData.find((row) => row.code === code) || null,
    }));
  }

  function summarizeMatchup(primaryCode, rows, batterName, pitcherName){
    if (!rows.length) return "Pitch matchup data is limited for this pairing.";
    if (!primaryCode) return "Batter split data is available, but pitcher usage data is limited.";
    const primary = rows.find((row) => row.code === primaryCode);
    const avg = safeNum(primary?.batter?.avg);
    const xwoba = safeNum(primary?.batter?.xwoba);
    const usage = normalizeUsage(primary?.pitcher?.usage);
    if (avg == null && xwoba == null) {
      return `${esc(batterName || "This batter")} has limited split history versus ${pitchLabel(primaryCode)}. ${esc(pitcherName || "The pitcher")} still leans on it ${pctLabel(usage)} of the time.`;
    }
    const batterStrong = (xwoba != null && xwoba >= 0.36) || (avg != null && avg >= 0.290);
    const batterWeak = (xwoba != null && xwoba <= 0.285) || (avg != null && avg <= 0.220);
    if (batterWeak) {
      return `${esc(batterName || "The batter")} struggles versus ${pitchLabel(primaryCode)} (${avgLabel(avg)} AVG${xwoba != null ? ` / ${xwoba.toFixed(3)} xwOBA` : ""}), and ${esc(pitcherName || "the pitcher")} features it ${pctLabel(usage)} of the time. Favorable pitcher matchup.`;
    }
    if (batterStrong) {
      return `${esc(batterName || "The batter")} handles ${pitchLabel(primaryCode)} well (${avgLabel(avg)} AVG${xwoba != null ? ` / ${xwoba.toFixed(3)} xwOBA` : ""}), which softens ${esc(pitcherName || "the pitcher")}'s primary-pitch edge. Favorable hitter matchup.`;
    }
    return `${esc(pitcherName || "The pitcher")}'s primary pitch is ${pitchLabel(primaryCode)} (${pctLabel(usage)} usage), and ${esc(batterName || "the batter")} profiles as balanced against it.`;
  }

  function renderArsenalCard(container, pitcher, batter, options = {}){
    if (!container) return null;
    const rows = collectRows(pitcher, batter);
    const pitcherMix = pitcherRows(pitcher);
    const primary = primaryPitch(pitcherMix);
    const scored = rows
      .map((row) => ({ ...row, score: compositeScore(row.batter) }))
      .filter((row) => row.score != null);
    const best = scored.length ? [...scored].sort((a, b) => b.score - a.score)[0].code : null;
    const worst = scored.length ? [...scored].sort((a, b) => a.score - b.score)[0].code : null;

    if (!rows.length) {
      container.innerHTML = `
        <div class="arsenal-card arsenal-empty">
          <div class="arsenal-empty-title">Insufficient pitch matchup data</div>
          <div class="arsenal-empty-copy">${esc(options.emptyMessage || "Pitch usage data is not available for this pitcher, or batter pitch-type splits are too limited.")}</div>
        </div>
      `;
      return container.firstElementChild;
    }

    const title = options.title || `${batter?.name || "Batter"} vs ${pitcher?.name || "Pitcher"}`;
    const subtitle = options.subtitle || `${batter?.team || "--"} hitter profile against ${pitcher?.team || "--"} arsenal`;
    const summary = summarizeMatchup(primary, rows, batter?.name, pitcher?.name);

    container.innerHTML = `
      <div class="arsenal-card ${options.compact ? "arsenal-card-compact" : ""}">
        <div class="arsenal-card-head">
          <div>
            <div class="arsenal-kicker">Arsenal vs Batter</div>
            <div class="arsenal-title">${esc(title)}</div>
            <div class="arsenal-subtitle">${esc(subtitle)}</div>
          </div>
          <div class="arsenal-badges">
            ${primary ? `<span class="arsenal-badge arsenal-badge-primary">Primary ${esc(pitchLabel(primary))}</span>` : ""}
            ${best ? `<span class="arsenal-badge arsenal-badge-good">Best ${esc(pitchLabel(best))}</span>` : ""}
            ${worst && worst !== best ? `<span class="arsenal-badge arsenal-badge-bad">Worst ${esc(pitchLabel(worst))}</span>` : ""}
          </div>
        </div>
        <div class="arsenal-grid">
          <section class="arsenal-panel">
            <div class="arsenal-panel-title">Pitcher Arsenal</div>
            <div class="arsenal-usage-list">
              ${rows.map((row) => {
                const usage = normalizeUsage(row?.pitcher?.usage);
                return `
                  <div class="arsenal-usage-row ${row.code === primary ? "is-primary" : ""}">
                    <div class="arsenal-usage-meta">
                      <span>${esc(pitchLabel(row.code))}</span>
                      <strong>${pctLabel(usage)}</strong>
                    </div>
                    <div class="arsenal-bar-shell">
                      <div class="arsenal-bar-fill" style="width:${(clamp(usage, 0, 1) * 100).toFixed(1)}%"></div>
                    </div>
                    <div class="arsenal-usage-detail">
                      <span>Allowed AVG ${avgLabel(row?.pitcher?.avg_allowed)}</span>
                      <span>xwOBA ${avgLabel(row?.pitcher?.xwoba_allowed)}</span>
                    </div>
                  </div>
                `;
              }).join("")}
            </div>
          </section>
          <section class="arsenal-panel">
            <div class="arsenal-panel-title">Batter vs Pitch Types</div>
            <div class="arsenal-table-wrap">
              <table class="arsenal-table">
                <thead>
                  <tr>
                    <th>Pitch</th>
                    <th>AVG</th>
                    <th>xwOBA</th>
                    <th>Whiff%</th>
                    <th>EV</th>
                  </tr>
                </thead>
                <tbody>
                  ${rows.map((row) => `
                    <tr class="${row.code === best ? "is-best" : ""} ${row.code === worst ? "is-worst" : ""} ${row.code === primary ? "is-primary" : ""}">
                      <td><strong>${esc(pitchLabel(row.code))}</strong></td>
                      <td class="mono">${avgLabel(row?.batter?.avg)}</td>
                      <td class="mono">${avgLabel(row?.batter?.xwoba)}</td>
                      <td class="mono">${pctLabel(row?.batter?.whiff)}</td>
                      <td class="mono">${evLabel(row?.batter?.ev)}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          </section>
        </div>
        <div class="arsenal-summary">${summary}</div>
      </div>
    `;
    return container.firstElementChild;
  }

  global.DSArsenalComponent = { renderArsenalCard };
})(window);

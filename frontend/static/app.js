const state = {
  token: localStorage.getItem("ds_token") || "",
  dashboard: null,
  performance: null,
  health: null,
  filters: {
    hits: "",
    rbi: "",
  },
};

const els = {
  banner: document.getElementById("banner"),
  refreshBtn: document.getElementById("refreshBtn"),
  authCard: document.getElementById("authCard"),
  usernameInput: document.getElementById("usernameInput"),
  passwordInput: document.getElementById("passwordInput"),
  loginBtn: document.getElementById("loginBtn"),
  registerBtn: document.getElementById("registerBtn"),
  versionValue: document.getElementById("versionValue"),
  gamesValue: document.getElementById("gamesValue"),
  mlStreakValue: document.getElementById("mlStreakValue"),
  hrStreakValue: document.getElementById("hrStreakValue"),
  updatedValue: document.getElementById("updatedValue"),
  valueCount: document.getElementById("valueCount"),
  hrCount: document.getElementById("hrCount"),
  valueRows: document.getElementById("valueRows"),
  hrRows: document.getElementById("hrRows"),
  hitRows: document.getElementById("hitRows"),
  rbiRows: document.getElementById("rbiRows"),
  hitSearch: document.getElementById("hitSearch"),
  rbiSearch: document.getElementById("rbiSearch"),
  performanceChart: document.getElementById("performanceChart"),
  chartEmpty: document.getElementById("chartEmpty"),
  healthList: document.getElementById("healthList"),
};

const api = {
  async request(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.token) {
      headers.set("Authorization", `Bearer ${state.token}`);
    }
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const response = await fetch(path, { ...options, headers });
    if (response.status === 401) {
      toggleAuth(true);
      throw new Error("Authentication required");
    }
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const payload = await response.json();
        detail = payload.detail || payload.error || detail;
      } catch (_err) {
        // keep fallback detail
      }
      throw new Error(detail);
    }
    return response.json();
  },
  dashboard() {
    return this.request("/api/dashboard");
  },
  performance() {
    return this.request("/api/performance/history");
  },
  health() {
    return this.request("/health");
  },
  auth(path, username, password) {
    return this.request(path, {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
  },
};

const utils = {
  formatPercent(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
    const numeric = Number(value);
    return numeric <= 1 ? `${(numeric * 100).toFixed(1)}%` : `${numeric.toFixed(1)}%`;
  },
  formatOdds(value) {
    if (value === null || value === undefined || value === "") return "Odds N/A";
    const numeric = Number(value);
    if (Number.isNaN(numeric)) return String(value);
    return numeric > 0 ? `+${numeric}` : `${numeric}`;
  },
  formatTimestamp(value) {
    if (!value) return "--";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return new Intl.DateTimeFormat("en-US", {
      timeZone: "America/New_York",
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
      timeZoneName: "short",
    }).format(date);
  },
  debounce(fn, wait = 180) {
    let timeout = null;
    return (...args) => {
      clearTimeout(timeout);
      timeout = setTimeout(() => fn(...args), wait);
    };
  },
  textMatch(row, filter) {
    if (!filter) return true;
    const haystack = JSON.stringify(row).toLowerCase();
    return haystack.includes(filter.toLowerCase());
  },
};

const ui = {
  banner(message = "", tone = "error") {
    if (!message) {
      els.banner.classList.add("hidden");
      els.banner.textContent = "";
      return;
    }
    els.banner.textContent = message;
    els.banner.classList.remove("hidden");
    els.banner.className = `banner ${tone === "error" ? "" : "banner-info"}`.trim();
  },
  tableRows(target, rows, renderRow, emptyMessage) {
    if (!rows.length) {
      target.innerHTML = `<tr><td colspan="6" class="muted">${emptyMessage}</td></tr>`;
      return;
    }
    target.innerHTML = rows.map(renderRow).join("");
  },
  metric(el, value) {
    el.textContent = value;
  },
  health(snapshot) {
    const warnings = snapshot.warnings || [];
    const rowCounts = snapshot.row_counts || {};
    const models = (snapshot.models || []).map((model) => `${model.model_name} v${model.version}`).join(", ") || "None";
    els.healthList.classList.remove("loading-skeleton");
    els.healthList.innerHTML = [
      `<div class="health-item"><strong>Status</strong><div>${snapshot.status}</div></div>`,
      `<div class="health-item"><strong>Models</strong><div>${models}</div></div>`,
      `<div class="health-item"><strong>Last Retrain</strong><div>${utils.formatTimestamp(snapshot.last_retraining_run)}</div></div>`,
      `<div class="health-item"><strong>Rows</strong><div>historical_games ${rowCounts.historical_games || 0} | bets ${rowCounts.bets || 0} | hr_bets ${rowCounts.hr_bets || 0}</div></div>`,
      `<div class="health-item"><strong>Warnings</strong><div>${warnings.length ? warnings.join("<br>") : "No active warnings."}</div></div>`,
    ].join("");
  },
  chart(performance) {
    const chart = els.performanceChart;
    const clv = performance?.clv?.cumulative || [];
    const hr = performance?.hr?.cumulative || [];
    if (!clv.length && !hr.length) {
      chart.innerHTML = "";
      els.chartEmpty.classList.remove("hidden");
      return;
    }
    els.chartEmpty.classList.add("hidden");
    const values = [...clv, ...hr];
    const min = Math.min(...values, 0);
    const max = Math.max(...values, 1);
    const span = Math.max(1, max - min);
    const width = 640;
    const height = 260;
    const left = 36;
    const bottom = 220;
    const step = clv.length > 1 ? (width - left - 24) / (clv.length - 1) : 0;
    const line = (series) => series.map((value, index) => {
      const x = left + step * index;
      const y = bottom - ((value - min) / span) * 170;
      return `${x},${y}`;
    }).join(" ");
    chart.innerHTML = `
      <line x1="${left}" y1="${bottom}" x2="${width - 12}" y2="${bottom}" stroke="rgba(255,255,255,0.14)" />
      <line x1="${left}" y1="28" x2="${left}" y2="${bottom}" stroke="rgba(255,255,255,0.14)" />
      <polyline fill="none" stroke="#54c1ff" stroke-width="3" points="${line(clv)}"></polyline>
      <polyline fill="none" stroke="#ff8a4c" stroke-width="3" points="${line(hr)}"></polyline>
      <text x="${left}" y="20" fill="#95a6c6" font-size="12">CLV</text>
      <text x="${left + 42}" y="20" fill="#95a6c6" font-size="12">HR</text>
    `;
  },
};

function toggleAuth(show) {
  els.authCard.classList.toggle("hidden", !show);
}

function renderDashboard() {
  const payload = state.dashboard || {};
  const performance = payload.performance || {};
  ui.metric(els.versionValue, state.health?.version || "--");
  ui.metric(els.gamesValue, String((payload.games || []).length));
  ui.metric(els.mlStreakValue, performance.streaks?.ml?.streak || "--");
  ui.metric(els.hrStreakValue, performance.streaks?.hr?.streak || "--");
  ui.metric(els.updatedValue, utils.formatTimestamp(payload.last_updated));
  ui.metric(els.valueCount, `${(payload.value_signals || []).length} rows`);
  ui.metric(els.hrCount, `${(payload.hr_props || []).length} rows`);

  ui.tableRows(
    els.valueRows,
    payload.value_signals || [],
    (row) => `
      <tr>
        <td>${row.game || "--"}</td>
        <td>${row.team || "--"}</td>
        <td>${utils.formatPercent(row.prob)}</td>
        <td>${utils.formatOdds(row.market_odds)}</td>
        <td class="${Number(row.edge_pct || 0) >= 0 ? "good" : "bad"}">${utils.formatPercent(row.edge_pct)}</td>
        <td>${row.bet_size ?? row.stake ?? 0}</td>
      </tr>
    `,
    "No value signals available."
  );

  ui.tableRows(
    els.hrRows,
    payload.hr_props || [],
    (row) => `
      <tr>
        <td>${row.player || "--"}</td>
        <td>${row.team || "--"}</td>
        <td>${utils.formatOdds(row.best_odds)}</td>
        <td>${row.best_book || row.sportsbook || "Model only"}</td>
        <td class="${Number(row.edge || 0) >= 0 ? "good" : "bad"}">${utils.formatPercent(row.edge)}</td>
        <td>${row.score ?? "--"}</td>
      </tr>
    `,
    "No HR props available."
  );

  const hitRows = (payload.hit_props || []).filter((row) => utils.textMatch(row, state.filters.hits));
  ui.tableRows(
    els.hitRows,
    hitRows,
    (row) => `
      <tr>
        <td>${row.batter || row.player || "--"}</td>
        <td>${row.team || "--"}</td>
        <td>${utils.formatPercent(row.calibrated_prob ?? row.model_prob)}</td>
        <td>${utils.formatOdds(row.fd_odds ?? row.dk_odds)}</td>
        <td class="${Number(row.edge || 0) >= 0 ? "good" : "bad"}">${utils.formatPercent(row.edge)}</td>
        <td title="${row.reasoning || ""}">${row.reasoning || row.pitch_matchup || "Model surface"}</td>
      </tr>
    `,
    "No hit props available."
  );

  const rbiRows = (payload.rbi_props || []).filter((row) => utils.textMatch(row, state.filters.rbi));
  ui.tableRows(
    els.rbiRows,
    rbiRows,
    (row) => `
      <tr>
        <td>${row.batter || row.player || "--"}</td>
        <td>${row.team || "--"}</td>
        <td>${utils.formatPercent(row.calibrated_prob ?? row.model_prob)}</td>
        <td>${utils.formatOdds(row.fd_odds ?? row.dk_odds)}</td>
        <td class="${Number(row.edge || 0) >= 0 ? "good" : "bad"}">${utils.formatPercent(row.edge)}</td>
        <td>${row.lineup_spot ?? "--"}</td>
      </tr>
    `,
    "No RBI props available."
  );
}

async function refresh() {
  els.refreshBtn.disabled = true;
  els.refreshBtn.textContent = "Refreshing...";
  ui.banner("");
  try {
    const [dashboard, performance, health] = await Promise.all([
      api.dashboard(),
      api.performance(),
      api.health(),
    ]);
    state.dashboard = dashboard;
    state.performance = performance;
    state.health = health;
    renderDashboard();
    ui.chart(performance);
    ui.health(health);
    toggleAuth(false);
  } catch (error) {
    ui.banner(`Unable to load dashboard data: ${error.message}`);
  } finally {
    els.refreshBtn.disabled = false;
    els.refreshBtn.textContent = "Refresh";
  }
}

async function handleAuth(path) {
  try {
    const username = els.usernameInput.value.trim();
    const password = els.passwordInput.value;
    const payload = await api.auth(path, username, password);
    state.token = payload.token || "";
    localStorage.setItem("ds_token", state.token);
    toggleAuth(false);
    await refresh();
  } catch (error) {
    ui.banner(error.message);
  }
}

els.refreshBtn.addEventListener("click", refresh);
els.loginBtn.addEventListener("click", () => handleAuth("/auth/login"));
els.registerBtn.addEventListener("click", () => handleAuth("/auth/register"));
els.hitSearch.addEventListener("input", utils.debounce((event) => {
  state.filters.hits = event.target.value;
  renderDashboard();
}));
els.rbiSearch.addEventListener("input", utils.debounce((event) => {
  state.filters.rbi = event.target.value;
  renderDashboard();
}));

refresh();

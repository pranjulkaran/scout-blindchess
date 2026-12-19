const myUsername = localStorage.getItem("pomdp_username") || "";
const REFRESH_INTERVAL_MS = 10000;

let eloChartInstance = null;
let cachedLeaderboard = [];
let autoRefreshEnabled = true;
let refreshTimer = null;
let tickTimer = null;
let lastUpdatedAt = 0;

function formatLocalDate(isoStr) {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr || "";
    return d.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
    });
}

function updateLiveBadge() {
    const dot = document.getElementById("live-dot");
    const status = document.getElementById("live-status");
    if (!dot || !status) return;

    dot.classList.toggle("paused", !autoRefreshEnabled);
    if (!autoRefreshEnabled) {
        status.textContent = "Paused";
        return;
    }
    if (!lastUpdatedAt) {
        status.textContent = "Live";
        return;
    }
    const secs = Math.max(0, Math.floor((Date.now() - lastUpdatedAt) / 1000));
    status.textContent = secs < 2 ? "Live · Updated just now" : `Live · ${secs}s ago`;
}

function toggleAutoRefresh() {
    autoRefreshEnabled = !autoRefreshEnabled;
    document.getElementById("auto-refresh-toggle").textContent = autoRefreshEnabled ? "Pause" : "Resume";
    if (autoRefreshEnabled) {
        refreshAll(true);
        startAutoRefresh();
    } else {
        stopAutoRefresh();
    }
    updateLiveBadge();
}

function startAutoRefresh() {
    stopAutoRefresh();
    if (!autoRefreshEnabled) return;
    refreshTimer = setInterval(() => {
        if (document.visibilityState === "visible") {
            refreshAll(false);
        }
    }, REFRESH_INTERVAL_MS);
}

function stopAutoRefresh() {
    if (refreshTimer) {
        clearInterval(refreshTimer);
        refreshTimer = null;
    }
}

function switchTab(evt, tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => btn.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    if (evt && evt.currentTarget) evt.currentTarget.classList.add("active");

    const tabEl = document.getElementById(`tab-${tabName}`);
    if (tabEl) tabEl.classList.add("active");

    if (tabName === "analytics" && eloChartInstance) {
        setTimeout(() => eloChartInstance.resize(), 40);
    }
    refreshAll(false);
}

async function refreshAll(showSpinner) {
    if (showSpinner) {
        document.getElementById("live-status").textContent = "Updating...";
    }
    await Promise.all([loadGlobalLeaderboard(), loadUserAnalytics()]);
    lastUpdatedAt = Date.now();
    updateLiveBadge();
}

async function initDashboard() {
    if (!myUsername) {
        window.location.href = "/";
        return;
    }
    await refreshAll(true);
    startAutoRefresh();
    tickTimer = setInterval(updateLiveBadge, 1000);
}

async function loadUserAnalytics() {
    try {
        const res = await fetch(`/api/user/analytics?username=${encodeURIComponent(myUsername)}`, { cache: "no-store" });
        if (!res.ok) return;
        const d = await res.json();

        document.getElementById("sum-username").textContent = d.username;
        document.getElementById("sum-account-type").textContent = d.is_guest
            ? "Guest Account (Unranked)"
            : d.is_bot
                ? "AI Bot"
                : "Verified Player";
        document.getElementById("sum-elo").textContent = d.elo;
        document.getElementById("sum-peak").textContent = `Peak: ${d.peak_elo} · Low: ${d.lowest_elo}`;
        document.getElementById("sum-rank").textContent = d.rank ? `#${d.rank}` : "Unranked";
        document.getElementById("sum-ranked-total").textContent = `${d.total_ranked} ranked players`;
        document.getElementById("sum-record").textContent = `${d.wins}W / ${d.losses}L / ${d.draws}D`;
        document.getElementById("sum-winrate").textContent = `${d.win_rate}% win rate`;

        const topPercent = (100 - d.percentile).toFixed(1);
        document.getElementById("sum-percentile-label").textContent = `Top ${topPercent}% (${d.percentile}th percentile)`;
        document.getElementById("percentile-bar").style.width = `${d.percentile}%`;

        renderEloChart(d.rating_progression);
        renderMatchLogs(d.match_logs);
    } catch (_) {}
}

function renderEloChart(history) {
    const canvas = document.getElementById("eloChart");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    const hasHistory = history && history.length > 0;
    const labels = hasHistory ? history.map((_, i) => `#${i + 1}`) : ["Start"];
    const points = hasHistory ? history.map((h) => h.elo) : [1200];

    if (eloChartInstance) {
        eloChartInstance.data.labels = labels;
        eloChartInstance.data.datasets[0].data = points;
        eloChartInstance.options.plugins.tooltip.callbacks.label = (context) => {
            const idx = context.dataIndex;
            if (hasHistory && history[idx]) {
                const h = history[idx];
                return `Elo ${h.elo} (${h.delta >= 0 ? "+" : ""}${h.delta}) vs ${h.opponent} [${h.result}]`;
            }
            return `Elo ${context.parsed.y}`;
        };
        eloChartInstance.update("none");
        return;
    }

    const grad = ctx.createLinearGradient(0, 0, 0, 320);
    grad.addColorStop(0, "rgba(34, 197, 94, 0.25)");
    grad.addColorStop(1, "rgba(34, 197, 94, 0.0)");

    eloChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels,
            datasets: [{
                label: "Rating",
                data: points,
                borderColor: "#22c55e",
                borderWidth: 2.5,
                backgroundColor: grad,
                fill: true,
                tension: 0.3,
                pointBackgroundColor: "#facc15",
                pointBorderColor: "#0c0d10",
                pointRadius: 3.5,
                pointHoverRadius: 6,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: "#1b1e25",
                    borderColor: "rgba(255,255,255,0.14)",
                    borderWidth: 1,
                    callbacks: {
                        label(context) {
                            const idx = context.dataIndex;
                            if (hasHistory && history[idx]) {
                                const h = history[idx];
                                return `Elo ${h.elo} (${h.delta >= 0 ? "+" : ""}${h.delta}) vs ${h.opponent} [${h.result}]`;
                            }
                            return `Elo ${context.parsed.y}`;
                        },
                    },
                },
            },
            scales: {
                x: { grid: { color: "rgba(255,255,255,0.05)" }, ticks: { color: "#8f96a3" } },
                y: { grid: { color: "rgba(255,255,255,0.05)" }, ticks: { color: "#8f96a3" } },
            },
        },
    });
}

function renderMatchLogs(matches) {
    const tbody = document.getElementById("matches-body");
    tbody.innerHTML = "";
    if (!matches || matches.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No games recorded yet.</td></tr>`;
        return;
    }

    matches.slice(0, 10).forEach((m) => {
        const tr = document.createElement("tr");

        const resTd = document.createElement("td");
        const pill = document.createElement("span");
        pill.className = `pill ${m.result === "Win" ? "pill-win" : m.result === "Loss" ? "pill-loss" : "pill-draw"}`;
        pill.textContent = m.result;
        resTd.appendChild(pill);
        tr.appendChild(resTd);

        const oppTd = document.createElement("td");
        const strong = document.createElement("strong");
        strong.textContent = m.opponent;
        oppTd.appendChild(strong);
        tr.appendChild(oppTd);

        const colTd = document.createElement("td");
        colTd.style.color = "#9ca3af";
        colTd.textContent = m.color;
        tr.appendChild(colTd);

        const deltaTd = document.createElement("td");
        deltaTd.className = m.delta > 0 ? "delta-positive" : m.delta < 0 ? "delta-negative" : "";
        deltaTd.textContent = m.delta > 0 ? `+${m.delta}` : `${m.delta}`;
        tr.appendChild(deltaTd);

        const reasonTd = document.createElement("td");
        reasonTd.style.cssText = "font-size:0.84rem;color:#9ca3af;";
        reasonTd.textContent = m.reason;
        tr.appendChild(reasonTd);

        const dateTd = document.createElement("td");
        dateTd.style.cssText = "font-size:0.82rem;color:#8f96a3;";
        dateTd.textContent = formatLocalDate(m.date);
        tr.appendChild(dateTd);

        const actTd = document.createElement("td");
        actTd.className = "num-col";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "nav-btn";
        btn.textContent = "Replay";
        btn.onclick = () => watchReplay(m.match_id);
        actTd.appendChild(btn);
        tr.appendChild(actTd);

        tbody.appendChild(tr);
    });
}

async function loadGlobalLeaderboard() {
    try {
        const res = await fetch("/api/leaderboard?limit=50", { cache: "no-store" });
        if (!res.ok) return;
        cachedLeaderboard = await res.json();
        renderLeaderboardRows();
    } catch (_) {}
}

function renderLeaderboardRows() {
    const tbody = document.getElementById("leaderboard-body");
    const q = (document.getElementById("leaderboard-search")?.value || "").trim().toLowerCase();
    tbody.innerHTML = "";

    const ranked = cachedLeaderboard.map((u, idx) => ({ ...u, rank: idx + 1 }));
    const filtered = q ? ranked.filter((u) => u.username.toLowerCase().includes(q)) : ranked;

    if (filtered.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${q ? "No matching players." : "No registered players yet."}</td></tr>`;
        return;
    }

    filtered.forEach((u) => {
        const isMe = u.username === myUsername;
        const winRate = u.matches > 0 ? Math.round((u.wins / u.matches) * 100) : 0;
        const tr = document.createElement("tr");
        if (isMe) tr.className = "highlight-row";

        const rankTd = document.createElement("td");
        rankTd.className = `rank-col ${u.rank <= 3 ? `rank-${u.rank}` : ""}`;
        rankTd.textContent = `#${u.rank}`;
        tr.appendChild(rankTd);

        const userTd = document.createElement("td");
        const strongUser = document.createElement("strong");
        strongUser.style.color = isMe ? "#86efac" : "#f3f4f6";
        strongUser.textContent = u.username;
        userTd.appendChild(strongUser);
        if (u.is_bot) {
            const badge = document.createElement("span");
            badge.className = "bot-badge";
            badge.textContent = "BOT";
            userTd.appendChild(badge);
        }
        tr.appendChild(userTd);

        const matchesTd = document.createElement("td");
        matchesTd.style.color = "#9ca3af";
        matchesTd.textContent = u.matches;
        tr.appendChild(matchesTd);

        const winsTd = document.createElement("td");
        winsTd.style.color = "#86efac";
        winsTd.textContent = u.wins;
        tr.appendChild(winsTd);

        const wrTd = document.createElement("td");
        wrTd.style.color = "#9ca3af";
        wrTd.textContent = `${winRate}%`;
        tr.appendChild(wrTd);

        const eloTd = document.createElement("td");
        eloTd.className = "num-col elo-val";
        eloTd.textContent = u.elo;
        tr.appendChild(eloTd);

        tbody.appendChild(tr);
    });
}

function watchReplay(matchId) {
    window.location.href = `/game?replay_id=${encodeURIComponent(matchId)}`;
}

document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && autoRefreshEnabled) {
        refreshAll(false);
    }
});

window.addEventListener("focus", () => {
    if (autoRefreshEnabled) refreshAll(false);
});

window.addEventListener("beforeunload", () => {
    stopAutoRefresh();
    if (tickTimer) clearInterval(tickTimer);
});

window.onload = initDashboard;
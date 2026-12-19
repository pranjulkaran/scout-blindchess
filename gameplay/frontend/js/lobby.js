const token = localStorage.getItem("pomdp_token");
let myUsername = "";
let selectedSide = "random";
let selectedTier = "intermediate";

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

function selectSide(side) {
    selectedSide = side;
    document.querySelectorAll("#side-group button").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.side === side);
    });
}

function selectTier(tier) {
    selectedTier = tier;
    document.querySelectorAll("#tier-group button").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tier === tier);
    });
}

async function initLobby() {
    if (!token) {
        window.location.href = "/";
        return;
    }
    try {
        const res = await fetch(`/api/auth/me?token=${encodeURIComponent(token)}`);
        if (!res.ok) {
            logout();
            return;
        }
        const data = await res.json();
        myUsername = data.username;
        document.getElementById("my-username").textContent = data.username;
        document.getElementById("my-elo").textContent = data.is_guest ? "Guest" : `${data.elo} Elo`;
        document.getElementById("my-avatar").textContent = data.username.slice(0, 1).toUpperCase();

        await Promise.all([checkActiveMatch(), loadReplays()]);
    } catch (_) {
        logout();
    }
}

async function checkActiveMatch() {
    if (!token) return;
    try {
        const res = await fetch(`/api/match/active?token=${encodeURIComponent(token)}`);
        if (!res.ok) return;
        const info = await res.json();
        const banner = document.getElementById("resume-banner");
        if (info && info.active) {
            const turnText = info.is_your_turn ? "Your turn" : "Opponent's turn";
            document.getElementById("resume-meta").textContent =
                `vs ${info.opponent} · ${info.phase} phase · ${turnText}`;
            banner.hidden = false;
        } else {
            banner.hidden = true;
        }
    } catch (_) {}
}

function resumeActiveMatch() {
    window.location.href = "/game";
}

async function loadReplays() {
    if (!myUsername) return;
    try {
        const res = await fetch(`/api/user/analytics?username=${encodeURIComponent(myUsername)}`);
        if (!res.ok) return;
        const d = await res.json();
        const list = (d.match_logs || []).slice(0, 10);
        const container = document.getElementById("replays-container");
        container.innerHTML = "";

        if (list.length === 0) {
            container.innerHTML = `<div class="empty-state">No matches yet. Start a game to see replays here.</div>`;
            return;
        }

        list.forEach((m) => {
            const row = document.createElement("div");
            row.className = "replay-row";

            const meta = document.createElement("div");
            meta.className = "replay-meta";

            const title = document.createElement("div");
            title.className = "replay-title";

            const oppSpan = document.createElement("span");
            oppSpan.textContent = `vs ${m.opponent}`;

            const pill = document.createElement("span");
            const cls = m.result === "Win" ? "win" : m.result === "Loss" ? "loss" : "draw";
            pill.className = `pill ${cls}`;
            pill.textContent = m.result;

            title.appendChild(oppSpan);
            title.appendChild(pill);

            const sub = document.createElement("div");
            sub.className = "replay-sub";
            const deltaText = m.delta ? ` · ${m.delta > 0 ? "+" : ""}${m.delta}` : "";
            sub.textContent = `${formatLocalDate(m.date)} · ${m.reason}${deltaText}`;

            meta.appendChild(title);
            meta.appendChild(sub);

            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "replay-btn";
            btn.textContent = "Replay";
            btn.onclick = () => viewReplay(m.match_id);

            row.appendChild(meta);
            row.appendChild(btn);
            container.appendChild(row);
        });
    } catch (_) {}
}

function launchGame(mode) {
    let url = `/game?mode=${encodeURIComponent(mode)}&pref=${encodeURIComponent(selectedSide)}`;
    if (mode === "bot") {
        url += `&tier=${encodeURIComponent(selectedTier)}`;
    }
    window.location.href = url;
}

function viewReplay(matchId) {
    window.location.href = `/game?replay_id=${encodeURIComponent(matchId)}`;
}

function logout() {
    localStorage.removeItem("pomdp_token");
    localStorage.removeItem("pomdp_username");
    window.location.href = "/";
}

document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
        checkActiveMatch();
    }
});

window.onload = initLobby;
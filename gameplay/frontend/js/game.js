const authToken = localStorage.getItem("pomdp_token");
const urlParams = new URLSearchParams(window.location.search);
let mode = urlParams.get("mode");
let replayId = urlParams.get("replay_id");

let ws = null;
let reconnectTimer = null;
let heartbeatTimer = null;
let reconnectAttempts = 0;
let manualClose = false;

let isWaitingForServer = false;
let serverWaitTimeout = null;
let gameActive = false;
let isBotMatch = false;
let lastEventSeq = -1;

let currentBoard = null;
let currentTurn = null;
let currentPhase = null;
let scoutBudget = 3;
let scoutsUsed = 0;
let legalActionSet = new Set();
let selectedSquare = null;
let playerColor = 0;
let cachedValidOrigins = new Set();
let cachedScoutOrigins = new Set();
let autoSelectSq = null;

let povHistory = [];
let fullReplayHistory = [];
let isViewingHistory = false;
let currentHistoryIdx = -1;
let replayAutoPlayTimer = null;
let pendingPromoMove = null;
let rematchTimer = null;
let rematchDeadlineMs = 0;

let liveBoardSnapshot = null;
let liveTurnSnapshot = 0;

let previousBoardState = null;
let lastKnownPlyCount = -1;
let lastLocalMoveWasCapture = false;
let pendingMoveStep = -1;
let replayPreviousIdx = -1;
let soundEnabled = localStorage.getItem("pomdp_sound") !== "0";

const SoundEngine = {
    moveAudio: new Audio("/assets/sounds/move.mp3"),
    captureAudio: new Audio("/assets/sounds/capture.mp3"),
    audioCtx: null,

    init() {
        this.moveAudio.load();
        this.captureAudio.load();
    },

    playFallbackTone(isCapture) {
        try {
            if (!this.audioCtx) {
                const AC = window.AudioContext || window.webkitAudioContext;
                if (!AC) return;
                this.audioCtx = new AC();
            }
            if (this.audioCtx.state === "suspended") this.audioCtx.resume();

            const osc = this.audioCtx.createOscillator();
            const gain = this.audioCtx.createGain();
            osc.connect(gain);
            gain.connect(this.audioCtx.destination);

            osc.frequency.setValueAtTime(isCapture ? 320 : 440, this.audioCtx.currentTime);
            osc.frequency.exponentialRampToValueAtTime(isCapture ? 140 : 260, this.audioCtx.currentTime + (isCapture ? 0.09 : 0.06));
            gain.gain.setValueAtTime(isCapture ? 0.28 : 0.18, this.audioCtx.currentTime);
            gain.gain.linearRampToValueAtTime(0.01, this.audioCtx.currentTime + (isCapture ? 0.09 : 0.06));
            osc.start();
            osc.stop(this.audioCtx.currentTime + (isCapture ? 0.09 : 0.06));
        } catch (_) {}
    },

    play(isCapture = false) {
        if (!soundEnabled) return;
        const base = isCapture ? this.captureAudio : this.moveAudio;
        if (base && base.src) {
            base.cloneNode(true).play().catch(() => this.playFallbackTone(isCapture));
        } else {
            this.playFallbackTone(isCapture);
        }
    },

    playSynced(isCapture = false) {
        requestAnimationFrame(() => setTimeout(() => this.play(isCapture), 5));
    },
};
SoundEngine.init();

const PIECE_IMAGES = {
    1: "/assets/pieces/white_pawn.svg",
    2: "/assets/pieces/white_knight.svg",
    3: "/assets/pieces/white_bishop.svg",
    4: "/assets/pieces/white_rook.svg",
    5: "/assets/pieces/white_queen.svg",
    6: "/assets/pieces/white_king.svg",
    "-1": "/assets/pieces/black_pawn.svg",
    "-2": "/assets/pieces/black_knight.svg",
    "-3": "/assets/pieces/black_bishop.svg",
    "-4": "/assets/pieces/black_rook.svg",
    "-5": "/assets/pieces/black_queen.svg",
    "-6": "/assets/pieces/black_king.svg",
};

function showToast(message, kind = "info", durationMs = 3200) {
    const wrap = document.getElementById("toast-container");
    if (!wrap) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    wrap.appendChild(el);
    setTimeout(() => el.remove(), durationMs);
}

function setConnectionStatus(state, label) {
    const dot = document.getElementById("conn-dot");
    const txt = document.getElementById("conn-label");
    if (dot) {
        dot.classList.remove("ok", "err");
        if (state === "ok") dot.classList.add("ok");
        else if (state === "err") dot.classList.add("err");
    }
    if (txt) txt.textContent = label;
}

function toggleSound() {
    soundEnabled = !soundEnabled;
    localStorage.setItem("pomdp_sound", soundEnabled ? "1" : "0");
    document.getElementById("sound-btn").textContent = soundEnabled ? "🔊" : "🔇";
}

function closeModal(id) {
    const el = document.getElementById(id);
    if (el) el.hidden = true;
}

function openNewGameModal() {
    document.getElementById("ng-abandon-note").hidden = !gameActive;
    document.getElementById("new-game-modal").hidden = false;
}

function getStandardStartingBoard() {
    return [
        [4, 2, 3, 5, 6, 3, 2, 4], [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
        [-1, -1, -1, -1, -1, -1, -1, -1], [-4, -2, -3, -5, -6, -3, -2, -4],
    ];
}

function setServerLock(locked) {
    isWaitingForServer = locked;
    if (serverWaitTimeout) {
        clearTimeout(serverWaitTimeout);
        serverWaitTimeout = null;
    }
    if (locked) {
        // Safety watchdog: never leave UI permanently locked if a packet drops
        serverWaitTimeout = setTimeout(() => {
            isWaitingForServer = false;
            showToast("Syncing with server...", "info", 2200);
            forceResync();
        }, 8000);
    }
}

function sendWS(payload) {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        setServerLock(false);
        showToast("Connection lost — reconnecting...", "error");
        return false;
    }
    try {
        ws.send(JSON.stringify(payload));
        return true;
    } catch (_) {
        setServerLock(false);
        showToast("Failed to send action. Reconnecting...", "error");
        return false;
    }
}

function forceResync() {
    setServerLock(false);
    if (replayId) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "CLIENT_READY" }));
    } else {
        connectWebSocket();
    }
}

function initBoardGrid() {
    const boardEl = document.getElementById("board");
    boardEl.innerHTML = "";
    for (let visualRow = 0; visualRow < 8; visualRow++) {
        for (let visualCol = 0; visualCol < 8; visualCol++) {
            const tile = document.createElement("div");
            tile.id = `tile-${visualCol}-${visualRow}`;
            tile.className = `tile ${(visualCol + visualRow) % 2 === 0 ? "light" : "dark"}`;
            boardEl.appendChild(tile);
        }
    }

    boardEl.onclick = (e) => {
        if (isViewingHistory || currentTurn !== playerColor || isWaitingForServer || !gameActive) return;
        const tile = e.target.closest(".tile");
        if (!tile || tile.dataset.sq === undefined) return;
        handleSquareClick(parseInt(tile.dataset.sq, 10));
    };
    updateBoardCoordinates();
}

function updateBoardCoordinates() {
    const isFlipped = playerColor === 1;
    const ranksEl = document.getElementById("ranks-container");
    const filesEl = document.getElementById("files-container");
    ranksEl.innerHTML = "";
    filesEl.innerHTML = "";
    (isFlipped ? [1, 2, 3, 4, 5, 6, 7, 8] : [8, 7, 6, 5, 4, 3, 2, 1]).forEach((r) => {
        const d = document.createElement("div");
        d.textContent = r;
        ranksEl.appendChild(d);
    });
    (isFlipped ? ["h", "g", "f", "e", "d", "c", "b", "a"] : ["a", "b", "c", "d", "e", "f", "g", "h"]).forEach((f) => {
        const d = document.createElement("div");
        d.textContent = f;
        filesEl.appendChild(d);
    });
}

function renderStandardPreview() {
    currentBoard = getStandardStartingBoard();
    const isFlipped = playerColor === 1;
    for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
            const val = currentBoard[y][x];
            const visualY = isFlipped ? y : 7 - y;
            const visualX = isFlipped ? 7 - x : x;
            const tile = document.getElementById(`tile-${visualX}-${visualY}`);
            if (!tile) continue;
            tile.dataset.sq = y * 8 + x;
            tile.dataset.pieceVal = val;
            tile.className = `tile ${(visualY + visualX) % 2 === 0 ? "light" : "dark"}`;
            tile.innerHTML = "";
            if (val !== 0 && PIECE_IMAGES[val]) {
                const p = document.createElement("div");
                p.className = "piece";
                p.style.backgroundImage = `url(${PIECE_IMAGES[val]})`;
                tile.appendChild(p);
            }
        }
    }
}

function updateScoutPips() {
    const el = document.getElementById("my-scout-pips");
    if (!el) return;
    el.innerHTML = "";
    if (!gameActive || currentTurn !== playerColor) return;

    if (currentPhase === "SCOUT") {
        const remaining = Math.max(0, scoutBudget - scoutsUsed);
        for (let i = 0; i < scoutBudget; i++) {
            const pip = document.createElement("span");
            pip.className = "scout-pip" + (i < remaining ? " ready" : "");
            el.appendChild(pip);
        }
    } else if (currentPhase === "MOVE") {
        const tag = document.createElement("span");
        tag.className = "scout-phase-tag";
        tag.textContent = "MOVE";
        el.appendChild(tag);
    }
}

function updateTurnIndicators(activeColor) {
    document.getElementById("my-turn-dot").classList.toggle("active-turn", activeColor === playerColor);
    document.getElementById("opp-turn-dot").classList.toggle("active-turn", activeColor !== playerColor);
}

function renderBoard() {
    if (!currentBoard) return;
    const isFlipped = playerColor === 1;
    const isLockedTurn = isViewingHistory || currentTurn !== playerColor || !gameActive;

    for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
            const val = currentBoard[y][x];
            const sq = y * 8 + x;
            const visualY = isFlipped ? y : 7 - y;
            const visualX = isFlipped ? 7 - x : x;
            const tile = document.getElementById(`tile-${visualX}-${visualY}`);
            if (!tile) continue;

            tile.dataset.sq = sq;
            const expectedFog = val === -128;
            const cachedVal = tile.dataset.pieceVal !== undefined ? parseInt(tile.dataset.pieceVal, 10) : null;
            const hasFog = tile.classList.contains("fog");

            if (cachedVal !== val || hasFog !== expectedFog) {
                tile.dataset.pieceVal = val;
                tile.innerHTML = "";
                tile.className = `tile ${(visualY + visualX) % 2 === 0 ? "light" : "dark"}`;
                if (expectedFog) {
                    tile.classList.add("fog");
                } else if (val !== 0 && PIECE_IMAGES[val]) {
                    const p = document.createElement("div");
                    p.className = "piece";
                    p.style.backgroundImage = `url(${PIECE_IMAGES[val]})`;
                    tile.appendChild(p);
                }
            }

            tile.classList.remove(
                "my-turn-glow", "scout-hint", "origin-hint", "selected",
                "capturable-hint", "valid-move-hint", "replay-scout-dot", "last-move"
            );

            if (!isLockedTurn) {
                if (val !== 0 && val !== -128 && Math.sign(val) === (playerColor === 0 ? 1 : -1)) {
                    if (cachedValidOrigins.has(sq) || cachedScoutOrigins.has(sq)) {
                        tile.classList.add("my-turn-glow");
                    }
                }
                if (currentPhase === "SCOUT" && cachedScoutOrigins.has(sq)) {
                    tile.classList.add("scout-hint");
                } else if (cachedValidOrigins.has(sq) && selectedSquare !== sq) {
                    tile.classList.add("origin-hint");
                }
            }
        }
    }

    if (!isLockedTurn && selectedSquare !== null) {
        const selY = isFlipped ? Math.floor(selectedSquare / 8) : 7 - Math.floor(selectedSquare / 8);
        const selX = isFlipped ? 7 - (selectedSquare % 8) : selectedSquare % 8;
        document.getElementById(`tile-${selX}-${selY}`)?.classList.add("selected");

        for (let t = 0; t < 64; t++) {
            if (legalActionSet.has(selectedSquare * 64 + t) && selectedSquare !== t) {
                const targetY = isFlipped ? Math.floor(t / 8) : 7 - Math.floor(t / 8);
                const targetX = isFlipped ? 7 - (t % 8) : t % 8;
                const targetTile = document.getElementById(`tile-${targetX}-${targetY}`);
                if (targetTile) {
                    const targetVal = currentBoard[Math.floor(t / 8)][t % 8];
                    if (targetVal !== 0 && targetVal !== -128 && Math.sign(targetVal) !== (playerColor === 0 ? 1 : -1)) {
                        targetTile.classList.add("capturable-hint");
                    } else {
                        targetTile.classList.add("valid-move-hint");
                    }
                }
            }
        }
    }
}

function sqToNotation(sq) {
    return ["a", "b", "c", "d", "e", "f", "g", "h"][sq % 8] + (Math.floor(sq / 8) + 1);
}

function notationFromAction(actionIdx) {
    if (actionIdx === -1) return "Pass";
    const fromSq = Math.floor(actionIdx / 64);
    const toSq = actionIdx % 64;
    if (fromSq === toSq) return `Scout ${sqToNotation(fromSq)}`;
    return `${sqToNotation(fromSq)} → ${sqToNotation(toSq)}`;
}

function handleSquareClick(sq) {
    if (isViewingHistory || currentTurn !== playerColor || isWaitingForServer || !gameActive) return;

    if (selectedSquare !== null) {
        const actionIdx = selectedSquare * 64 + sq;
        if (legalActionSet.has(actionIdx) && selectedSquare !== sq) {
            const pieceVal = currentBoard[Math.floor(selectedSquare / 8)][selectedSquare % 8];
            const isPawn = Math.abs(pieceVal) === 1;
            const destRank = Math.floor(sq / 8);
            const isPromoting = (pieceVal === 1 && destRank === 7) || (pieceVal === -1 && destRank === 0);

            if (isPawn && isPromoting) {
                pendingPromoMove = { from: selectedSquare, to: sq, action: actionIdx };
                document.getElementById("promo-modal").hidden = false;
                return;
            }
            executeLocalMove(selectedSquare, sq, actionIdx, "Q");
            return;
        }
    }

    if (currentPhase === "SCOUT" && cachedScoutOrigins.has(sq)) {
        const scoutIdx = sq * 65;
        if (legalActionSet.has(scoutIdx)) {
            autoSelectSq = sq;
            selectedSquare = sq;
            renderBoard();
            setServerLock(true);
            sendWS({ type: "HUMAN_MOVE", action_idx: scoutIdx });
            return;
        }
    }

    selectedSquare = cachedValidOrigins.has(sq) ? (selectedSquare === sq ? null : sq) : null;
    renderBoard();
}

function submitPromo(pieceStr) {
    closeModal("promo-modal");
    if (pendingPromoMove) {
        executeLocalMove(pendingPromoMove.from, pendingPromoMove.to, pendingPromoMove.action, pieceStr);
        pendingPromoMove = null;
    }
}

function executeLocalMove(fromSq, toSq, actionIdx, promoteTo) {
    if (currentBoard) {
        const targetVal = currentBoard[Math.floor(toSq / 8)][toSq % 8];
        lastLocalMoveWasCapture = targetVal !== 0 && targetVal !== -128 && Math.sign(targetVal) !== (playerColor === 0 ? 1 : -1);
        pendingMoveStep = lastKnownPlyCount + 1;
    }
    setServerLock(true);
    sendWS({ type: "HUMAN_MOVE", action_idx: actionIdx, promote_to: promoteTo || "Q" });
    selectedSquare = null;
}

function renderHistoryList() {
    const container = document.getElementById("history-container");
    const header = document.getElementById("history-header");
    container.innerHTML = "";

    if (fullReplayHistory.length > 0) {
        document.getElementById("history-panel-title").textContent = "Full Replay";
        header.style.gridTemplateColumns = "36px 1fr 1fr";
        header.innerHTML = '<div style="text-align:right;">#</div><div>WHITE</div><div>BLACK</div>';

        const grouped = [];
        fullReplayHistory.forEach((h, idx) => {
            const turnIdx = Math.floor(idx / 2);
            if (!grouped[turnIdx]) {
                grouped[turnIdx] = { turnNum: turnIdx + 1, whiteIdx: null, blackIdx: null, whiteTxt: "", blackTxt: "" };
            }
            if (h.turnColor === 0) {
                grouped[turnIdx].whiteIdx = idx;
                grouped[turnIdx].whiteTxt = notationFromAction(h.actionIdx);
            } else {
                grouped[turnIdx].blackIdx = idx;
                grouped[turnIdx].blackTxt = notationFromAction(h.actionIdx);
            }
        });

        grouped.forEach((turn) => {
            const row = document.createElement("div");
            row.className = "history-row";

            const num = document.createElement("div");
            num.className = "history-num";
            num.textContent = `${turn.turnNum}.`;

            const white = document.createElement("div");
            white.className = "history-move" + (turn.whiteTxt ? "" : " empty") + (isViewingHistory && currentHistoryIdx === turn.whiteIdx ? " active-step" : "");
            white.textContent = turn.whiteTxt || "...";
            if (turn.whiteIdx !== null) white.onclick = () => viewPastState(turn.whiteIdx);

            const black = document.createElement("div");
            black.className = "history-move" + (turn.blackTxt ? "" : " empty") + (isViewingHistory && currentHistoryIdx === turn.blackIdx ? " active-step" : "");
            black.textContent = turn.blackTxt || "...";
            if (turn.blackIdx !== null) black.onclick = () => viewPastState(turn.blackIdx);

            row.appendChild(num);
            row.appendChild(white);
            row.appendChild(black);
            container.appendChild(row);
        });
    } else {
        document.getElementById("history-panel-title").textContent = "My Actions";
        header.style.gridTemplateColumns = "40px 1fr 56px";
        header.innerHTML = '<div style="text-align:right;">#</div><div>ACTION</div><div style="text-align:right;">TYPE</div>';

        povHistory.forEach((item, idx) => {
            const row = document.createElement("div");
            row.className = "history-row" + (isViewingHistory && currentHistoryIdx === idx ? " active-row" : "");
            row.style.gridTemplateColumns = "40px 1fr 56px";
            row.onclick = () => viewPastState(idx);

            const num = document.createElement("div");
            num.className = "history-num";
            num.textContent = `${idx + 1}.`;

            const moveText = document.createElement("div");
            moveText.className = "history-move" + (isViewingHistory && currentHistoryIdx === idx ? " active-step" : "");
            moveText.textContent = notationFromAction(item.action_idx);

            const tag = document.createElement("div");
            tag.style.cssText = "font-size:0.7rem;color:var(--blue);text-align:right;font-family:monospace;font-weight:700;";
            tag.textContent = item.phase || "MOVE";

            row.appendChild(num);
            row.appendChild(moveText);
            row.appendChild(tag);
            container.appendChild(row);
        });
    }

    if (!isViewingHistory) {
        const wrap = document.getElementById("history-scroll-wrap");
        wrap.scrollTop = wrap.scrollHeight;
    }
}

function stopReplayAutoPlay() {
    if (replayAutoPlayTimer) {
        clearInterval(replayAutoPlayTimer);
        replayAutoPlayTimer = null;
    }
    const btn = document.getElementById("btn-play");
    if (btn) {
        btn.textContent = "▶";
        btn.classList.remove("active");
    }
}

function toggleReplayAutoPlay() {
    const activeDataset = fullReplayHistory.length > 0 ? fullReplayHistory : povHistory;
    if (activeDataset.length === 0) return;
    if (replayAutoPlayTimer) {
        stopReplayAutoPlay();
        return;
    }
    if (!isViewingHistory) viewPastState(0);
    const btn = document.getElementById("btn-play");
    btn.textContent = "⏸";
    btn.classList.add("active");
    replayAutoPlayTimer = setInterval(() => {
        if (currentHistoryIdx < activeDataset.length - 1) {
            viewPastState(currentHistoryIdx + 1);
        } else {
            stopReplayAutoPlay();
        }
    }, 550);
}

function viewPastState(idx) {
    const activeDataset = fullReplayHistory.length > 0 ? fullReplayHistory : povHistory;
    if (idx < 0 || idx >= activeDataset.length) return;

    if (!isViewingHistory && currentBoard) {
        liveBoardSnapshot = JSON.parse(JSON.stringify(currentBoard));
        liveTurnSnapshot = currentTurn;
    }

    const isMovingForward = replayPreviousIdx !== -1 && idx === replayPreviousIdx + 1;
    replayPreviousIdx = idx;

    isViewingHistory = true;
    currentHistoryIdx = idx;
    document.getElementById("history-banner").hidden = false;
    document.getElementById("step-label").textContent = `${idx + 1}/${activeDataset.length}`;

    if (fullReplayHistory.length > 0) {
        renderAuthoritativeReplayBoard(idx);
        if (isMovingForward) {
            const step = fullReplayHistory[idx];
            const actionIdx = step.actionIdx;
            if (actionIdx !== undefined && actionIdx >= 0) {
                const fromSq = Math.floor(actionIdx / 64);
                const toSq = actionIdx % 64;
                if (fromSq !== toSq) {
                    const prevStep = fullReplayHistory[idx - 1];
                    let isCapture = false;
                    if (prevStep && prevStep.stateBits) {
                        const targetMask = 1n << BigInt(toSq);
                        for (let b = 0; b < 12; b++) {
                            try {
                                const bb = BigInt.asUintN(64, BigInt(String(prevStep.stateBits[b])));
                                if ((bb & targetMask) !== 0n) {
                                    isCapture = true;
                                    break;
                                }
                            } catch (_) {}
                        }
                    }
                    SoundEngine.playSynced(isCapture);
                }
            }
        }
    } else {
        const item = povHistory[idx];
        currentBoard = item.board;
        renderBoard();
        if (item.action_idx !== undefined && item.action_idx >= 0) {
            highlightActionOnBoard(item.action_idx);
        }
    }
    renderHistoryList();
}

function highlightActionOnBoard(actionIdx) {
    if (actionIdx === undefined || actionIdx < 0) return;
    const fromSq = Math.floor(actionIdx / 64);
    const toSq = actionIdx % 64;
    const isFlipped = playerColor === 1;

    const fromTile = document.getElementById(`tile-${isFlipped ? 7 - (fromSq % 8) : fromSq % 8}-${isFlipped ? Math.floor(fromSq / 8) : 7 - Math.floor(fromSq / 8)}`);
    const toTile = document.getElementById(`tile-${isFlipped ? 7 - (toSq % 8) : toSq % 8}-${isFlipped ? Math.floor(toSq / 8) : 7 - Math.floor(toSq / 8)}`);

    if (fromSq === toSq) {
        if (fromTile) {
            fromTile.classList.add("last-move");
            if (!fromTile.querySelector(".replay-scout-dot")) {
                const dot = document.createElement("div");
                dot.className = "replay-scout-dot";
                fromTile.appendChild(dot);
            }
        }
    } else {
        if (fromTile) fromTile.classList.add("last-move");
        if (toTile) toTile.classList.add("last-move");
    }
}

function renderAuthoritativeReplayBoard(idx) {
    if (idx < 0 || idx >= fullReplayHistory.length) return;
    const step = fullReplayHistory[idx];
    const isFlipped = playerColor === 1;
    updateTurnIndicators(step.turnColor !== undefined ? step.turnColor : 0);

    for (let visualRow = 0; visualRow < 8; visualRow++) {
        for (let visualCol = 0; visualCol < 8; visualCol++) {
            const tile = document.getElementById(`tile-${visualCol}-${visualRow}`);
            if (tile) {
                tile.innerHTML = "";
                tile.dataset.pieceVal = null;
                tile.className = `tile ${(visualCol + visualRow) % 2 === 0 ? "light" : "dark"}`;
            }
        }
    }

    if (step.stateBits && step.stateBits.length >= 12) {
        const pieceValues = [1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6];
        for (let i = 0; i < 12; i++) {
            let bb;
            try { bb = BigInt.asUintN(64, BigInt(String(step.stateBits[i]))); } catch (_) { continue; }
            const pVal = pieceValues[i];
            while (bb !== 0n) {
                const lsb = bb & -bb;
                let sqNum = 0;
                let tmp = lsb;
                while (tmp > 1n) { tmp >>= 1n; sqNum++; }
                bb &= bb - 1n;

                const y = Math.floor(sqNum / 8);
                const x = sqNum % 8;
                const tile = document.getElementById(`tile-${isFlipped ? 7 - x : x}-${isFlipped ? y : 7 - y}`);
                if (tile && PIECE_IMAGES[pVal]) {
                    tile.dataset.pieceVal = pVal;
                    const p = document.createElement("div");
                    p.className = "piece";
                    p.style.backgroundImage = `url(${PIECE_IMAGES[pVal]})`;
                    tile.appendChild(p);
                }
            }
        }
    }

    (step.scoutSquares || []).forEach((sq) => {
        const y = Math.floor(sq / 8);
        const x = sq % 8;
        const tile = document.getElementById(`tile-${isFlipped ? 7 - x : x}-${isFlipped ? y : 7 - y}`);
        if (tile && !tile.querySelector(".replay-scout-dot")) {
            const dot = document.createElement("div");
            dot.className = "replay-scout-dot";
            tile.appendChild(dot);
        }
    });

    if (step.actionIdx !== undefined && step.actionIdx >= 0) highlightActionOnBoard(step.actionIdx);
}

function resumeLive() {
    stopReplayAutoPlay();
    if (!gameActive) {
        const activeDataset = fullReplayHistory.length > 0 ? fullReplayHistory : povHistory;
        if (activeDataset.length > 0) viewPastState(activeDataset.length - 1);
        return;
    }
    isViewingHistory = false;
    currentHistoryIdx = -1;
    document.getElementById("history-banner").hidden = true;
    document.getElementById("step-label").textContent = "LIVE";

    if (liveBoardSnapshot) {
        currentBoard = liveBoardSnapshot;
        currentTurn = liveTurnSnapshot;
    }
    updateTurnIndicators(currentTurn);
    renderBoard();
    renderHistoryList();
}

function navigateHistory(dir) {
    const activeDataset = fullReplayHistory.length > 0 ? fullReplayHistory : povHistory;
    if (activeDataset.length === 0) return;

    const targetIdx = !isViewingHistory ? activeDataset.length - 1 : currentHistoryIdx + dir;
    if (targetIdx >= 0 && targetIdx < activeDataset.length) viewPastState(targetIdx);
    else if (targetIdx >= activeDataset.length) resumeLive();
    else viewPastState(0);
}

async function loadReplayData(id) {
    try {
        const query = authToken ? `?token=${encodeURIComponent(authToken)}` : "";
        const res = await fetch(`/api/replays/${encodeURIComponent(id)}${query}`);
        if (!res.ok) {
            showToast(res.status === 403 ? "You cannot view this replay." : "Replay not found.", "error");
            return;
        }
        const data = await res.json();
        if (data && data.history) {
            fullReplayHistory = data.history.map((h, i) => ({
                step: i,
                turnNum: Math.floor(i / 2) + 1,
                stateBits: (h.state_bits || h.raw_state || []).map(String),
                actionIdx: h.action_idx,
                turnColor: h.turn,
                scoutSquares: h.scout_squares || [],
                analytics: h.analytics,
            }));

            const whiteName = data.white_user || data.white_agent || "White";
            const blackName = data.black_user || data.black_agent || "Black";
            const myName = localStorage.getItem("pomdp_username") || "";
            playerColor = blackName === myName ? 1 : 0;

            document.getElementById("my-name-display").textContent = playerColor === 1 ? blackName : whiteName;
            document.getElementById("opp-name-display").textContent = playerColor === 1 ? whiteName : blackName;
            document.getElementById("my-avatar").textContent = (playerColor === 1 ? blackName : whiteName).slice(0, 1);
            document.getElementById("opp-avatar").textContent = (playerColor === 1 ? whiteName : blackName).slice(0, 1);
            document.getElementById("my-elo-display").textContent = "Replay";
            document.getElementById("opp-elo-display").textContent = "Replay";

            document.getElementById("tel-status").textContent = "Archive Replay";
            document.getElementById("btn-live").hidden = true;
            setConnectionStatus("ok", "Replay");
            isViewingHistory = true;
            updateBoardCoordinates();
            renderHistoryList();
            viewPastState(0);
        }
    } catch (_) {
        showToast("Failed to load replay.", "error");
    }
}

function resetForNewGame() {
    clearInterval(rematchTimer);
    stopReplayAutoPlay();
    rematchTimer = null;
    rematchDeadlineMs = 0;
    gameActive = false;
    isBotMatch = false;
    setServerLock(false);
    lastEventSeq = -1;
    isViewingHistory = false;
    currentHistoryIdx = -1;
    povHistory = [];
    fullReplayHistory = [];
    selectedSquare = null;
    autoSelectSq = null;
    liveBoardSnapshot = null;
    legalActionSet.clear();
    cachedValidOrigins.clear();
    cachedScoutOrigins.clear();
    pendingPromoMove = null;
    lastKnownPlyCount = -1;
    previousBoardState = null;
    lastLocalMoveWasCapture = false;
    pendingMoveStep = -1;
    replayPreviousIdx = -1;
    scoutsUsed = 0;

    closeModal("game-over-modal");
    closeModal("promo-modal");
    closeModal("new-game-modal");
    document.getElementById("history-banner").hidden = true;
    document.getElementById("rematch-status").hidden = true;
    document.getElementById("btn-live").hidden = false;
    const btn = document.getElementById("rematch-btn");
    btn.disabled = false;
    btn.textContent = "Rematch";
    document.getElementById("history-container").innerHTML = "";
    document.getElementById("step-label").textContent = "LIVE";
    document.getElementById("tel-status").textContent = "Starting...";
    document.getElementById("opp-turn-dot").classList.remove("active-turn");
    document.getElementById("my-turn-dot").classList.remove("active-turn");
    updateScoutPips();
    renderStandardPreview();
    renderHistoryList();
}

function startNewGame(newMode) {
    closeModal("new-game-modal");
    const pref = document.getElementById("ng-side").value || "random";
    const tier = document.getElementById("ng-bot-tier").value || "intermediate";

    if (gameActive) {
        sendWS({ type: "RESIGN" });
    }

    const cleanUrl = new URL(window.location);
    cleanUrl.searchParams.delete("replay_id");
    cleanUrl.searchParams.delete("mode");
    cleanUrl.searchParams.delete("pref");
    cleanUrl.searchParams.delete("tier");
    window.history.replaceState({}, "", cleanUrl);

    mode = null;
    replayId = null;
    resetForNewGame();
    document.getElementById("resign-btn").hidden = false;

    if (ws && ws.readyState === WebSocket.OPEN) {
        if (newMode === "pvp") {
            document.getElementById("tel-status").textContent = "Matchmaking...";
            sendWS({ type: "FIND_MATCH", side_preference: pref });
        } else {
            document.getElementById("tel-status").textContent = "Starting bot...";
            sendWS({ type: "PLAY_BOT", tier, side_preference: pref });
        }
    } else {
        window.location.href = `/game?mode=${newMode}&pref=${pref}${newMode === "bot" ? `&tier=${tier}` : ""}`;
    }
}

function startRematchCountdown(seconds, message) {
    clearInterval(rematchTimer);
    rematchDeadlineMs = Date.now() + Math.max(0, seconds) * 1000;
    const status = document.getElementById("rematch-status");
    const button = document.getElementById("rematch-btn");
    status.hidden = false;
    const tick = () => {
        const left = Math.max(0, Math.ceil((rematchDeadlineMs - Date.now()) / 1000));
        status.textContent = `${message} · ${left}s left`;
        button.textContent = left ? "Rematch" : "Expired";
        button.disabled = !left;
        if (!left) clearInterval(rematchTimer);
    };
    tick();
    rematchTimer = setInterval(tick, 250);
}

function requestRematch() {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        showToast("Not connected to server.", "error");
        return;
    }
    const tier = document.getElementById("ng-bot-tier").value || "intermediate";
    const pref = document.getElementById("ng-side").value || "random";

    if (isBotMatch) {
        resetForNewGame();
        sendWS({ type: "PLAY_BOT", tier, side_preference: pref });
    } else {
        sendWS({ type: "REMATCH_REQUEST", side_preference: pref });
        const btn = document.getElementById("rematch-btn");
        btn.textContent = "Waiting...";
        btn.disabled = true;
        startRematchCountdown(30, "Rematch requested");
    }
}

function resignMatch() {
    if (!gameActive) return;
    if (confirm("Resign the current match?")) {
        sendWS({ type: "RESIGN" });
    }
}

function handleServerMessage(e) {
    let data;
    try { data = JSON.parse(e.data); } catch (_) { return; }

    if (data.type === "PONG") {
        setConnectionStatus("ok", "Live");
        return;
    }

    if (data.type === "ERROR") {
        setServerLock(false);
        showToast(data.message || "Server rejected action.", "error");
        return;
    }

    if (data.type === "NO_ACTIVE_SESSION") {
        setServerLock(false);
        if (mode === "pvp") {
            const pref = urlParams.get("pref") || "random";
            document.getElementById("tel-status").textContent = "Matchmaking...";
            sendWS({ type: "FIND_MATCH", side_preference: pref });
        } else if (mode === "bot") {
            const pref = urlParams.get("pref") || "random";
            const tier = urlParams.get("tier") || "intermediate";
            document.getElementById("tel-status").textContent = "Starting bot...";
            sendWS({ type: "PLAY_BOT", tier, side_preference: pref });
        } else if (!gameActive) {
            document.getElementById("tel-status").textContent = "No active game";
        }
        if (mode) {
            const cleanUrl = new URL(window.location);
            cleanUrl.searchParams.delete("mode");
            cleanUrl.searchParams.delete("pref");
            cleanUrl.searchParams.delete("tier");
            window.history.replaceState({}, "", cleanUrl);
            mode = null;
        }
        return;
    }

    if (data.type === "QUEUE_STATUS") {
        document.getElementById("tel-status").textContent = "Finding opponent...";
        return;
    }

    if (data.type === "NEW_GAME_RESET") {
        resetForNewGame();
        return;
    }

    if (data.type === "STATE_UPDATE") {
        setServerLock(false);
        if (data.event_seq !== undefined && data.event_seq < lastEventSeq) return;
        if (data.event_seq !== undefined) lastEventSeq = data.event_seq;
        gameActive = !data.game_over;
        isBotMatch = Boolean(data.is_bot_match);
        scoutBudget = data.scout_budget || 3;
        scoutsUsed = data.scouts_used || 0;

        if (data.status_note) showToast(data.status_note, "info", 4000);

        let soundToPlay = null;
        if (data.step > lastKnownPlyCount && lastKnownPlyCount !== -1) {
            let isCapture = false;
            const mySign = playerColor === 0 ? 1 : -1;
            let myOldCount = 0;
            let myNewCount = 0;
            if (previousBoardState) {
                for (let y = 0; y < 8; y++) {
                    for (let x = 0; x < 8; x++) {
                        if (previousBoardState[y][x] !== 0 && previousBoardState[y][x] !== -128 && Math.sign(previousBoardState[y][x]) === mySign) myOldCount++;
                        if (data.board[y][x] !== 0 && data.board[y][x] !== -128 && Math.sign(data.board[y][x]) === mySign) myNewCount++;
                    }
                }
            }
            if (myNewCount < myOldCount || (data.step === pendingMoveStep && lastLocalMoveWasCapture)) {
                isCapture = true;
            }
            soundToPlay = isCapture;
        }

        lastKnownPlyCount = data.step;
        previousBoardState = JSON.parse(JSON.stringify(data.board));
        currentBoard = data.board;
        legalActionSet = new Set(data.legal_actions || []);
        currentTurn = data.turn;
        currentPhase = data.phase;
        playerColor = data.your_color;
        if (data.obs_history) povHistory = data.obs_history;

        cachedValidOrigins.clear();
        cachedScoutOrigins.clear();
        legalActionSet.forEach((act) => {
            const from = Math.floor(act / 64);
            const to = act % 64;
            if (from === to) cachedScoutOrigins.add(from);
            else cachedValidOrigins.add(from);
        });

        if (autoSelectSq !== null) {
            selectedSquare = cachedValidOrigins.has(autoSelectSq) ? autoSelectSq : null;
            autoSelectSq = null;
        } else if (currentPhase === "MOVE" && selectedSquare !== null && !cachedValidOrigins.has(selectedSquare)) {
            selectedSquare = null;
        } else if (currentTurn !== playerColor) {
            selectedSquare = null;
        }

        const oppName = (playerColor === 0 ? data.black_user : data.white_user) || "Opponent";
        const oppElo = playerColor === 0 ? data.black_elo : data.white_elo;
        const myName = (playerColor === 0 ? data.white_user : data.black_user) || "You";
        const myElo = playerColor === 0 ? data.white_elo : data.black_elo;

        document.getElementById("opp-name-display").textContent = oppName;
        document.getElementById("opp-elo-display").textContent = `${oppElo} Elo`;
        document.getElementById("opp-avatar").textContent = oppName.slice(0, 1);

        document.getElementById("my-name-display").textContent = myName;
        document.getElementById("my-elo-display").textContent = `${myElo} Elo`;
        document.getElementById("my-avatar").textContent = myName.slice(0, 1);

        document.getElementById("tel-status").textContent = currentTurn === playerColor ? "Your turn" : (isBotMatch ? "Bot thinking..." : "Opponent's turn");
        document.getElementById("tel-turn").textContent = currentTurn === 0 ? "White" : "Black";
        document.getElementById("tel-phase").textContent = currentPhase;
        document.getElementById("tel-color").textContent = playerColor === 0 ? "White" : "Black";
        document.getElementById("tel-step").textContent = String(data.step ?? 0);

        updateTurnIndicators(currentTurn);
        updateScoutPips();
        updateBoardCoordinates();
        renderHistoryList();

        if (!isViewingHistory) {
            renderBoard();
            if (soundToPlay !== null) SoundEngine.playSynced(soundToPlay);
        }
        return;
    }

    if (data.type === "GAME_OVER") {
        gameActive = false;
        setServerLock(false);
        const isDraw = data.winner === -1;
        const won = data.winner === playerColor;
        const badge = document.getElementById("go-badge");
        badge.textContent = isDraw ? "Draw" : won ? "Victory" : "Defeat";
        document.getElementById("go-title").textContent = isDraw ? "Draw" : won ? "You Won" : "You Lost";
        document.getElementById("go-reason").textContent = data.reason;
        document.getElementById("resign-btn").hidden = true;
        document.getElementById("game-over-modal").hidden = false;
        updateScoutPips();
        return;
    }

    if (data.type === "MATCH_REVEAL" && data.replay && data.replay.history) {
        fullReplayHistory = data.replay.history.map((h, i) => ({
            step: i,
            turnNum: Math.floor(i / 2) + 1,
            stateBits: (h.state_bits || h.raw_state || []).map(String),
            actionIdx: h.action_idx,
            turnColor: h.turn,
            scoutSquares: h.scout_squares || [],
        }));
        renderHistoryList();
        return;
    }

    if (data.type === "REMATCH_OFFERED") {
        startRematchCountdown(data.seconds ?? 30, `${data.from_user || "Opponent"} wants a rematch`);
    } else if (data.type === "REMATCH_STATUS") {
        startRematchCountdown(data.seconds ?? 30, "Rematch window active");
    } else if (data.type === "REMATCH_EXPIRED") {
        clearInterval(rematchTimer);
        const st = document.getElementById("rematch-status");
        st.hidden = false;
        st.textContent = "Rematch window expired.";
        const btn = document.getElementById("rematch-btn");
        btn.disabled = false;
        btn.textContent = "Rematch";
    }
}

function startHeartbeat() {
    stopHeartbeat();
    heartbeatTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            try { ws.send(JSON.stringify({ type: "PING" })); } catch (_) {}
        }
    }, 15000);
}

function stopHeartbeat() {
    if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
    }
}

function scheduleReconnect() {
    if (manualClose || replayId || reconnectTimer) return;
    const delay = Math.min(8000, 800 * Math.pow(1.6, reconnectAttempts));
    reconnectAttempts += 1;
    setConnectionStatus("err", "Reconnecting...");
    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connectWebSocket();
    }, delay);
}

function connectWebSocket() {
    if (manualClose || replayId || !authToken) return;
    if (ws) {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        try { ws.close(); } catch (_) {}
        ws = null;
    }

    setConnectionStatus("pending", "Connecting...");
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${proto}//${window.location.host}/ws`, ["pomdp-v1", authToken]);
    ws = socket;

    socket.onopen = () => {
        if (ws !== socket) return;
        reconnectAttempts = 0;
        setConnectionStatus("ok", "Live");
        startHeartbeat();
        socket.send(JSON.stringify({ type: "CLIENT_READY" }));
    };

    socket.onmessage = (e) => {
        if (ws !== socket) return;
        handleServerMessage(e);
    };

    socket.onerror = () => {
        if (ws !== socket) return;
        setServerLock(false);
        setConnectionStatus("err", "Connection issue");
    };

    socket.onclose = () => {
        if (ws !== socket) return;
        stopHeartbeat();
        setServerLock(false);
        if (!manualClose && !replayId) {
            scheduleReconnect();
        }
    };
}

function initArena() {
    document.getElementById("sound-btn").textContent = soundEnabled ? "🔊" : "🔇";
    initBoardGrid();

    const initPref = urlParams.get("pref");
    const initTier = urlParams.get("tier");
    if (initPref) document.getElementById("ng-side").value = initPref;
    if (initTier) document.getElementById("ng-bot-tier").value = initTier;

    if (replayId) {
        document.getElementById("resign-btn").hidden = true;
        loadReplayData(replayId);
        return;
    }

    if (!authToken) {
        window.location.href = "/";
        return;
    }

    renderStandardPreview();
    connectWebSocket();
}

window.addEventListener("beforeunload", () => {
    manualClose = true;
    stopHeartbeat();
    if (reconnectTimer) clearTimeout(reconnectTimer);
    if (ws) try { ws.close(); } catch (_) {}
});

window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "ArrowRight") navigateHistory(1);
    else if (e.key === "ArrowLeft") navigateHistory(-1);
    else if (e.key === " ") { e.preventDefault(); toggleReplayAutoPlay(); }
    else if (e.key === "Escape") {
        closeModal("new-game-modal");
        closeModal("game-over-modal");
    }
});

window.onload = initArena;
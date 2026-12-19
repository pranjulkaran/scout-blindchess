# Backend REST & WebSocket API Reference

## 1. Security, Headers & Environment Variables

All `/api`, `/game`, `/lobby`, `/dashboard`, and `/leaderboard` responses include:
`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and `Cache-Control: no-store, private, max-age=0`.

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `ADMIN_SECRET_KEY` | *(required for admin)* | Secret header value (`X-Admin-Key`, min 32 chars, constant-time verified) |
| `ALLOWED_ORIGINS` | `""` | Comma-separated extra allowed WebSocket origins (in addition to localhost/127.0.0.1) |
| `ALLOW_TRYCLOUDFLARE` | `1` | Allow `https://*.trycloudflare.com` WebSocket origins |
| `ALLOW_SAME_IP_MATCH` | `0` | Allow PvP matching between clients from the same IP (`1` for local LAN testing) |
| `SCOUT_BUDGET` | `3` | Initial live `scout_budget` (`1–16`) |
| `MAX_GAME_PLIES` | `0` | Initial ply cap (`0` = unlimited) |
| `LOG_LEVEL` | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

Auth routes (`/api/auth/guest`, `/api/auth/register`, `/api/auth/login`) are IP rate-limited via token bucket (`rate=0.5/s, capacity=10`).

---

## 2. REST Endpoints

### Health & Rules
#### `GET /api/health`
```json
{ "status": "ok", "active_rooms": 2, "queue_size": 0, "recent_traces": 0, "timestamp": 1734590000.12 }
```

#### `GET /api/config/rules`
Public read-only active rule config applied to newly started matches.
```json
{ "scout_budget": 3, "max_game_plies": 0 }
```

---

### Authentication
#### `POST /api/auth/guest`
Creates an unranked guest session (`is_guest: true`, excluded from global leaderboard and rated Elo).
```json
{ "token": "<64-hex>", "username": "Guest_a1b2c3", "elo": 1200, "is_guest": true }
```

#### `POST /api/auth/register`
Body: `{ "username": "3–24 chars", "password": "6–72 chars" }` (NFKC-normalized, bcrypt-hashed asynchronously). Returns `200` with token payload or `400`.

#### `POST /api/auth/login`
Body: `{ "username": "...", "password": "..." }`. Rotates session token on login. Returns `200` or `401`.

#### `GET /api/auth/me?token=<64-hex>`
Returns `{ "username": "...", "elo": 1200, "is_guest": false }` or `401`.

---

### Active Match Continuation
#### `GET /api/match/active`
Auth: `?token=<64-hex>` **or** header `Authorization: Bearer <64-hex>`.
```json
{
  "active": true,
  "match_id": "bot_1734590000_abcd1234",
  "mode": "bot",
  "tier": "intermediate",
  "opponent": "Intermediate Bot",
  "your_color": 0,
  "turn": 1,
  "is_your_turn": false,
  "phase": "SCOUT",
  "step": 6
}
```
Returns `{ "active": false }` if the user has no active match.

---

### Leaderboard, Analytics & Replays
#### `GET /api/leaderboard?limit=50`
Returns top verified players & bots (`1 ≤ limit ≤ 100`) with header `X-Updated-At` (ISO-8601 UTC):
```json
[{ "username": "Grandmaster Bot", "elo": 1800, "wins": 12, "matches": 15, "is_bot": true }]
```

#### `GET /api/user/analytics?username=<name>`
Returns rank, global percentile, peak/lowest Elo, W/L/D record, `rating_progression`, and last 10 `match_logs` (with `X-Updated-At`). Returns `404` if user not found.

#### `GET /api/replays/{match_id}?token=<64-hex>`
Serves gzip-compressed replay JSON (`Content-Encoding: gzip`). Authorized only for match participants or requests with valid `X-Admin-Key`.

---

### Admin Endpoints (`X-Admin-Key` required, hidden from OpenAPI)
#### `POST /api/admin/rules`
Updates live rules for all **newly started** matches (no restart required):
```json
{ "scout_budget": 4, "max_game_plies": 0 }
```
Constraints: `scout_budget` integer `1..16`; `max_game_plies` integer `>= 0` (`0` = unlimited).

#### `GET /api/admin/diagnostics`
Returns the last 50 structured error, AI timeout, disconnect timeout, and auto-pass traces (newest first):
```json
{
  "count": 1,
  "traces": [
    { "ts": "...", "match_id": "...", "event": "AUTO_PASS_NO_MOVES", "detail": "...", "ply": 42, "phase": "MOVE", "traceback": "" }
  ]
}
```

#### `GET /api/admin/meta_pool`
Returns all 15 `BotMetaProfile` slots, tiers, win/loss/draw stats, generation numbers, and full JSON hyperparameter configs.

---

## 3. WebSocket Protocol (`WS /ws`)

### Handshake & Limits
- **Subprotocol Auth:** Connect with `new WebSocket(url, ["pomdp-v1", token])` so session tokens never appear in URL query logs.
- **Origin Check:** Rejects disallowed origins with close code `1008`.
- **Frame Size:** Max `4096` bytes (`1009` on overflow).
- **Rate Limit:** Per-connection token bucket (`rate=10/s, capacity=20, max_strikes=4`; closes with `1008` when abusive).
- **Disconnect Grace:** `60s` window before forfeiting an active match; reconnecting increments `disconnect_generations` and cancels timeout.
- **Heartbeat:** Client sends `PING` every `15s`; server replies `PONG`.

### Client → Server Messages
| `type` | Payload | Notes |
| :--- | :--- | :--- |
| `PING` | `{ "type": "PING" }` | Keepalive probe |
| `CLIENT_READY` | `{ "type": "CLIENT_READY" }` | Reattaches active match & resumes AI turn if pending |
| `FIND_MATCH` | `{ "type": "FIND_MATCH", "side_preference": "white"\|"black"\|"random" }` | Enqueues for PvP (`90s` queue TTL) |
| `PLAY_BOT` | `{ "type": "PLAY_BOT", "tier": "basic"\|"intermediate"\|"advanced", "side_preference": "..." }` | Creates `AIMatchRoom` |
| `HUMAN_MOVE` | `{ "type": "HUMAN_MOVE", "action_idx": 0..4095, "promote_to": "Q"\|"R"\|"B"\|"N" }` | `sq * 65` for scout, `from * 64 + to` for move |
| `REMATCH_REQUEST` | `{ "type": "REMATCH_REQUEST", "side_preference": "..." }` | Instant for bot; `30s` mutual window for PvP |
| `RESIGN` | `{ "type": "RESIGN" }` | Immediately ends active match |

### Server → Client Messages
| `type` | Key Fields |
| :--- | :--- |
| `PONG` | `ts` |
| `NO_ACTIVE_SESSION` | Sent on `CLIENT_READY` if user has no active room |
| `QUEUE_STATUS` | `status: "WAITING_FOR_OPPONENT"` |
| `NEW_GAME_RESET` | `match_id` |
| `STATE_UPDATE` | `match_id`, `event_seq`, `board` (`8×8`, `-128` fog), `turn`, `legal_actions`, `phase`, `step`, `halfmove_clock`, `max_game_plies`, `your_color`, `is_bot_match`, `scout_budget`, `scouts_used`, `scouted_squares`, `white_user`, `black_user`, `white_elo`, `black_elo`, `game_over`, `obs_history` (rolling window max 120), `status_note`, `server_ts` |
| `GAME_OVER` | `winner` (`0`/`1`/`-1`), `reason`, `your_color` |
| `MATCH_REVEAL` | `replay.history` (authoritative `state_bits`, `action_idx`, `turn`, `scout_squares`; heavy belief arrays stripped for WS) |
| `REMATCH_OFFERED` / `REMATCH_STATUS` / `REMATCH_EXPIRED` | `seconds`, `from_user`, `requested` |
| `ERROR` | `message` (unlocks client action lock safely) |
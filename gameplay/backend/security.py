"""
@file backend/security.py
@brief Ingress validation, rate limiting, origin/subprotocol checks, and exact mathematical bounds checking.
"""
import hmac
import os
import re
import time
import unicodedata
from typing import Optional, Tuple, Any
from fastapi import Request, HTTPException, WebSocket #type:ignore

# Strict limits
MAX_MESSAGE_BYTES = 4096  # 4 KB frame limit
MAX_USERNAME_LEN = 24
MIN_USERNAME_LEN = 3
MAX_PASSWORD_LEN = 72     # Hard bcrypt truncation limit
MIN_PASSWORD_LEN = 6

# Disallows leading/trailing whitespace and consecutive internal spaces
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]+(?: [a-zA-Z0-9_\-\.]+)*$", re.ASCII)
HEX_TOKEN_REGEX = re.compile(r"^[0-9a-f]{64}$", re.ASCII)

ALLOWED_PROMOTIONS = {"Q", "R", "B", "N"}
ALLOWED_SIDE_PREFS = {"white", "black", "random"}
ALLOWED_BOT_TIERS = {"basic", "intermediate", "advanced"}
WS_SUBPROTOCOL = "pomdp-v1"

# Configure comma-separated origins via ALLOWED_ORIGINS env var for custom Cloudflare domains
_ENV_ORIGINS = {
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
}
ALLOWED_ORIGINS = {
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    *_ENV_ORIGINS,
}
ALLOW_TRYCLOUDFLARE = os.getenv("ALLOW_TRYCLOUDFLARE", "1") == "1"
ALLOW_SAME_IP_MATCH = os.getenv("ALLOW_SAME_IP_MATCH", "0") == "1"
_TRYCLOUDFLARE_ORIGIN_REGEX = re.compile(r"^https://[a-z0-9-]+\.trycloudflare\.com$", re.ASCII)


class TokenBucketRateLimiter:
    """
    Per-connection token bucket rate limiter with strike tracking.
    """
    def __init__(self, rate: float = 8.0, capacity: float = 16.0, max_strikes: int = 5):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_check = time.time()
        self.strikes = 0
        self.max_strikes = max_strikes

    def allow(self) -> bool:
        now = time.time()
        elapsed = now - self.last_check
        self.last_check = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        self.strikes += 1
        return False

    def is_abusive(self) -> bool:
        return self.strikes >= self.max_strikes


class HttpIpRateLimiter:
    """
    Per-IP token bucket dependency for HTTP auth routes to prevent guest/registration spam.
    """
    def __init__(self, rate: float = 0.5, capacity: float = 10.0):
        self.rate = rate
        self.capacity = capacity
        self.buckets: dict[str, tuple[float, float]] = {}

    def _prune(self, now: float):
        if len(self.buckets) > 4096:
            cutoff = now - 300.0
            self.buckets = {ip: entry for ip, entry in self.buckets.items() if entry[1] > cutoff}

    async def __call__(self, request: Request):
        now = time.time()
        self._prune(now)
        client_ip = get_trusted_client_ip(request)
        tokens, last_ts = self.buckets.get(client_ip, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last_ts) * self.rate)
        if tokens < 1.0:
            self.buckets[client_ip] = (tokens, now)
            raise HTTPException(status_code=429, detail="Too many requests. Please slow down.")
        self.buckets[client_ip] = (tokens - 1.0, now)


def get_trusted_client_ip(request: Request) -> str:
    """
    Only trusts Cloudflare forwarding headers when the immediate TCP peer is loopback or Docker bridge (cloudflared).
    Prevents LAN/direct X-Forwarded-For or CF-Connecting-IP spoofing.
    """
    peer_host = request.client.host if request.client else ""
    if peer_host in ("127.0.0.1", "::1", "172.17.0.1"):
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip and len(cf_ip) <= 45:
            return cf_ip
    return peer_host or "unknown"


def get_trusted_ws_ip(websocket: WebSocket) -> str:
    peer_host = websocket.client.host if websocket.client else ""
    if peer_host in ("127.0.0.1", "::1", "172.17.0.1"):
        cf_ip = websocket.headers.get("cf-connecting-ip", "").strip()
        if cf_ip and len(cf_ip) <= 45:
            return cf_ip
    return peer_host or "unknown"


def is_valid_ws_origin(origin: Optional[str]) -> bool:
    if not origin or len(origin) > 256:
        return False
    clean_origin = origin.strip().rstrip("/")
    if clean_origin in ALLOWED_ORIGINS:
        return True
    if ALLOW_TRYCLOUDFLARE and _TRYCLOUDFLARE_ORIGIN_REGEX.fullmatch(clean_origin):
        return True
    return False


def extract_ws_subprotocol_token(websocket: WebSocket) -> Optional[str]:
    """
    Extracts the 64-char hex session token from Sec-WebSocket-Protocol: ['pomdp-v1', '<token>']
    so credentials are never exposed in URL query strings or proxy access logs.
    """
    raw_proto = websocket.headers.get("sec-websocket-protocol", "")
    if not raw_proto or len(raw_proto) > 256:
        return None
    parts = [p.strip() for p in raw_proto.split(",") if p.strip()]
    if WS_SUBPROTOCOL not in parts:
        return None
    for part in parts:
        if part != WS_SUBPROTOCOL and HEX_TOKEN_REGEX.fullmatch(part):
            return part
    return None


def verify_admin_secret(provided: Optional[str], expected: str) -> bool:
    if not provided or not expected or len(expected) < 32:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def sanitize_username(username: Any) -> Optional[str]:
    if not isinstance(username, str) or len(username) > 64:
        return None
    # NFKC normalization blocks Unicode homoglyph / Spotify-style case-folding collisions
    normalized = unicodedata.normalize("NFKC", username).strip()
    if len(normalized) < MIN_USERNAME_LEN or len(normalized) > MAX_USERNAME_LEN:
        return None
    if not USERNAME_REGEX.fullmatch(normalized):
        return None
    return normalized


def sanitize_password(password: Any) -> Optional[str]:
    if not isinstance(password, str):
        return None
    cleaned = password.strip()
    if len(cleaned) < MIN_PASSWORD_LEN or len(cleaned) > MAX_PASSWORD_LEN:
        return None
    return cleaned[:72]


def sanitize_promotion(promo: Any) -> str:
    if isinstance(promo, str):
        clean = promo.strip().upper()
        if clean in ALLOWED_PROMOTIONS:
            return clean
    return "Q"


def validate_action_index(action_idx: Any) -> Optional[int]:
    """
    Strict mathematical bounds check for the 64x64 action space.
    Max index is (63 * 64) + 63 = 4095.
    """
    if not isinstance(action_idx, int) or isinstance(action_idx, bool):
        return None
    if action_idx < 0 or action_idx > 4095:
        return None
    return action_idx


def validate_move_payload(payload: dict) -> Tuple[bool, Optional[int], str]:
    action_idx = validate_action_index(payload.get("action_idx"))
    if action_idx is None:
        return False, None, "Q"

    raw_promo = payload.get("promote_to", "Q")
    if not isinstance(raw_promo, str):
        return False, None, "Q"

    clean_promo = sanitize_promotion(raw_promo)
    return True, action_idx, clean_promo


def sanitize_side_preference(side: Any) -> str:
    if isinstance(side, str) and side.lower() in ALLOWED_SIDE_PREFS:
        return side.lower()
    return "random"


def sanitize_bot_tier(tier: Any) -> str:
    if isinstance(tier, str) and tier.lower() in ALLOWED_BOT_TIERS:
        return tier.lower()
    return "basic"
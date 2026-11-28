"""Bounded, signed snapshots for request-local pool games."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from dataclasses import dataclass

from physics_v2.engine import TABLE, validate_task


MAX_HISTORY = 160
MAX_SNAPSHOT_BYTES = 131_072
MAX_TOKEN_CHARS = 175_000
SESSION_LIFETIME_SECONDS = 7 * 24 * 60 * 60
SESSION_CLOCK_SKEW_SECONDS = 60
_FIELDS = {"revision", "rack_seed", "balls", "phase", "placement", "groups",
           "turn", "winner", "message", "last", "history"}
_BALL_IDS = {"cue"} | {str(n) for n in range(1, 16)}
_TOKEN_PATTERN = re.compile(r"^v1\.([A-Za-z0-9_-]+)\.([0-9a-f]{64})$")


class InvalidSession(ValueError):
    pass


@dataclass(frozen=True)
class Session:
    snapshot: dict
    expires_at: int


def _key() -> bytes:
    value = os.environ.get("POOL_SESSION_SECRET", "")
    if not value:
        if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"):
            raise RuntimeError("POOL_SESSION_SECRET is required on Vercel")
        value = "local-development-only-pool-session-key"
    if len(value) < 32 and (os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV")):
        raise RuntimeError("POOL_SESSION_SECRET must contain at least 32 characters")
    return value.encode("utf-8")


def validate_snapshot(snapshot: object) -> dict:
    if not isinstance(snapshot, dict) or set(snapshot) != _FIELDS:
        raise InvalidSession("Invalid game session")
    history = snapshot["history"]
    if not isinstance(history, list) or len(history) > MAX_HISTORY or not all(
        isinstance(item, dict) for item in history
    ):
        raise InvalidSession("Invalid game session")
    revision = snapshot["revision"]
    if type(revision) is not int or revision != len(history) + 1:
        raise InvalidSession("Invalid game session")
    seed = snapshot["rack_seed"]
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
        raise InvalidSession("Invalid game session")
    balls = snapshot["balls"]
    if not isinstance(balls, list) or not 1 <= len(balls) <= 16:
        raise InvalidSession("Invalid game session")
    ids = []
    for ball in balls:
        if not isinstance(ball, dict) or set(ball) != {"id", "x", "y"}:
            raise InvalidSession("Invalid game session")
        if ball["id"] not in _BALL_IDS:
            raise InvalidSession("Invalid game session")
        for axis, upper in (("x", TABLE.w), ("y", TABLE.l)):
            value = ball[axis]
            if type(value) not in (int, float) or not math.isfinite(value) or not -0.08 < value < upper + 0.08:
                raise InvalidSession("Invalid game session")
        ids.append(ball["id"])
    if len(set(ids)) != len(ids) or "cue" not in ids:
        raise InvalidSession("Invalid game session")
    if snapshot["phase"] not in {"break", "regular"} or snapshot["placement"] not in {
        "none", "anywhere", "behind_line"
    }:
        raise InvalidSession("Invalid game session")
    groups = snapshot["groups"]
    if groups not in (["open", "open"], ["solids", "stripes"], ["stripes", "solids"]):
        raise InvalidSession("Invalid game session")
    if type(snapshot["turn"]) is not int or snapshot["turn"] not in (0, 1):
        raise InvalidSession("Invalid game session")
    if snapshot["winner"] is not None and (type(snapshot["winner"]) is not int or
                                            snapshot["winner"] not in (0, 1)):
        raise InvalidSession("Invalid game session")
    if not isinstance(snapshot["message"], str) or len(snapshot["message"]) > 1000:
        raise InvalidSession("Invalid game session")
    if snapshot["last"] != (history[-1] if history else None):
        raise InvalidSession("Invalid game session")
    if snapshot["phase"] == "break" and (len(balls) != 16 or
                                           snapshot["placement"] != "behind_line" or
                                           groups != ["open", "open"] or
                                           snapshot["turn"] != 0 or
                                           snapshot["winner"] is not None):
        raise InvalidSession("Invalid game session")
    if snapshot["phase"] == "regular" and snapshot["placement"] == "behind_line":
        raise InvalidSession("Invalid game session")
    if snapshot["winner"] is None:
        try:
            validate_task({"balls": balls, "phase": snapshot["phase"],
                           "placement": snapshot["placement"],
                           "group": groups[snapshot["turn"]]})
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidSession("Invalid game session") from exc
    return snapshot


def encode_session(snapshot: dict, expires_at: int | None = None) -> str:
    validate_snapshot(snapshot)
    expiry = int(time.time()) + SESSION_LIFETIME_SECONDS if expires_at is None else expires_at
    payload = json.dumps({"expires_at": expiry, "game": snapshot},
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_SNAPSHOT_BYTES:
        raise InvalidSession("Game is too long to save; start a new game")
    body = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    signature = hmac.new(_key(), b"v1." + body.encode("ascii"), hashlib.sha256).hexdigest()
    token = f"v1.{body}.{signature}"
    if len(token) > MAX_TOKEN_CHARS:
        raise InvalidSession("Game is too long to save; start a new game")
    return token


def decode_session(token: object) -> Session:
    if not isinstance(token, str) or len(token) > MAX_TOKEN_CHARS:
        raise InvalidSession("Invalid game session")
    match = _TOKEN_PATTERN.fullmatch(token)
    if match is None:
        raise InvalidSession("Invalid game session")
    body, signature = match.groups()
    expected = hmac.new(_key(), b"v1." + body.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise InvalidSession("Invalid game session")
    try:
        payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        if len(payload) > MAX_SNAPSHOT_BYTES:
            raise ValueError("Oversized session")
        envelope = json.loads(payload)
        if not isinstance(envelope, dict) or set(envelope) != {"expires_at", "game"}:
            raise ValueError("Invalid envelope")
        expires_at = envelope["expires_at"]
        now = int(time.time())
        if (type(expires_at) is not int or expires_at <= now or
                expires_at > now + SESSION_LIFETIME_SECONDS + SESSION_CLOCK_SKEW_SECONDS):
            raise ValueError("Expired session")
        return Session(validate_snapshot(envelope["game"]), expires_at)
    except (ValueError, TypeError, KeyError, UnicodeDecodeError) as exc:
        raise InvalidSession("Invalid or expired game session") from exc

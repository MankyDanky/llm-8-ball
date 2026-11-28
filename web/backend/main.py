"""Stateless API for the browser game and its Trajectory opponent."""

from __future__ import annotations

import json
import logging
import os

# Compiling Pooltool's Numba kernels can stall the first shot on a fresh
# serverless instance. These small games run quickly in Python without JIT.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from play.server import Game, InvalidBotShot
from session import (MAX_HISTORY, InvalidSession, _key, decode_session,
                     encode_session)


MAX_BODY_BYTES = 184_320
MAX_ACTION_BYTES = 4096
DEFAULT_DEPLOYMENT_ID = "dpy_ebf8889f6adb47908d434f812cc0a6de"

app = FastAPI(title="Pool API", docs_url=None, redoc_url=None, openapi_url=None)
logger = logging.getLogger(__name__)


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


def _reject_constant(_value: str):
    raise ValueError("Invalid JSON number")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


async def _payload(request: Request) -> dict:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Expected application/json")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_BODY_BYTES:
                raise HTTPException(413, "Request too large")
        except ValueError as exc:
            raise HTTPException(400, "Invalid content length") from exc
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Request too large")
    try:
        result = json.loads(body or b"{}", parse_constant=_reject_constant,
                            object_pairs_hook=_unique_pairs)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(400, "Invalid JSON request") from exc
    if not isinstance(result, dict):
        raise HTTPException(400, "Expected a JSON object")
    return result


def _deployment_id() -> str:
    value = os.environ.get("TRAJECTORY_DEPLOYMENT_ID", DEFAULT_DEPLOYMENT_ID)
    if not value.startswith("dpy_") or len(value) > 100:
        raise HTTPException(503, "Bot deployment is not configured")
    return value


def _response(game: Game, expires_at: int | None = None, *, state: dict | None = None) -> dict:
    try:
        token = encode_session(game.snapshot(), expires_at)
    except InvalidSession as exc:
        raise HTTPException(409, str(exc)) from exc
    return (game.state() if state is None else state) | {"session": token}


@app.get("/api/health")
def health() -> dict:
    try:
        _key()
        _deployment_id()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"ok": True}


@app.post("/api/reset")
async def reset(request: Request) -> dict:
    payload = await _payload(request)
    if set(payload) - {"rack_seed"}:
        raise HTTPException(400, "Reset accepts only an optional rack_seed")
    if "rack_seed" in payload and payload["rack_seed"] is None:
        raise HTTPException(400, "rack_seed must be a nonnegative safe integer")
    try:
        _key()
        game = Game(_deployment_id(), rack_seed=payload.get("rack_seed"))
        return _response(game)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/session")
async def resume(request: Request) -> dict:
    payload = await _payload(request)
    if set(payload) != {"session"}:
        raise HTTPException(400, "Session requires session")
    try:
        session = decode_session(payload["session"])
    except InvalidSession as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    game = Game.from_snapshot(session.snapshot, _deployment_id())
    return _response(game, session.expires_at)


@app.post("/api/shot")
async def shot(request: Request) -> dict:
    payload = await _payload(request)
    if set(payload) != {"session", "action"}:
        raise HTTPException(400, "Shot requires session and action")
    try:
        session = decode_session(payload["session"])
    except InvalidSession as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    action = payload["action"]
    if not isinstance(action, dict):
        raise HTTPException(400, "Action must be a JSON object")
    try:
        raw = json.dumps(action, separators=(",", ":"), allow_nan=False)
    except ValueError as exc:
        raise HTTPException(400, "Shot fields must be finite numbers") from exc
    if len(raw.encode("utf-8")) > MAX_ACTION_BYTES:
        raise HTTPException(413, "Action too large")
    game = Game.from_snapshot(session.snapshot, _deployment_id())
    if game.turn != 0:
        raise HTTPException(400, "It is the bot's turn")
    if len(game.history) >= MAX_HISTORY:
        raise HTTPException(409, "Game has reached its shot limit")
    try:
        state = await run_in_threadpool(game.play, raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception("Human shot simulation failed")
        raise HTTPException(502, "Shot simulation unavailable") from exc
    return _response(game, session.expires_at, state=state)


@app.post("/api/bot")
async def bot(request: Request) -> dict:
    payload = await _payload(request)
    if set(payload) != {"session"}:
        raise HTTPException(400, "Bot requires session")
    try:
        session = decode_session(payload["session"])
    except InvalidSession as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    game = Game.from_snapshot(session.snapshot, _deployment_id())
    if game.turn != 1:
        raise HTTPException(400, "It is your turn")
    if len(game.history) >= MAX_HISTORY:
        raise HTTPException(409, "Game has reached its shot limit")
    if not os.environ.get("TRAJECTORY_API_KEY"):
        raise HTTPException(503, "Trajectory API key is not configured")
    try:
        def play_bot() -> dict:
            task = game.task()
            user_prompt = game.bot_user_prompt(task)
            try:
                action = game.bot_action(task, user_prompt=user_prompt)
            except InvalidBotShot as exc:
                return game.forfeit_bot(str(exc)[:200])
            return game.play(json.dumps(action, separators=(",", ":")))

        state = await run_in_threadpool(play_bot)
    except Exception as exc:
        # SDK and physics errors are server faults. Keep the original session
        # usable so the browser can retry without corrupting the game.
        logger.exception("Bot turn failed")
        raise HTTPException(502, "Bot service unavailable") from exc
    return _response(game, session.expires_at, state=state)

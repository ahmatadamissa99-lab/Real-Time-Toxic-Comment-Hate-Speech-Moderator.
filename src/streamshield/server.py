"""StreamShield AI — Real-Time WebSocket & REST Moderation Service.

ASGI application built on Starlette + Uvicorn serving:
  - WS   /ws/stream                 Real-time bi-directional live chat moderation & simulator
  - POST /api/v1/moderate           Low-latency single-message classification & XAI
  - POST /api/v1/moderate/batch     Vectorized batch stream classification
  - GET  /api/v1/metrics            Live throughput, P50/P95/P99 latency & action counts
  - GET  /api/v1/evaluation         Held-out test F1, ROC-AUC & adversarial robustness stats
  - GET  /api/v1/audit              SQLite audit log of flagged/blocked chat events
  - POST /api/v1/audit/{id}/review  Human-in-the-loop moderator review feedback
  - POST /api/v1/policy             Live threshold & flood policy tuning
  - GET  /api/v1/health             Cloud readiness & liveness probe (AWS / Azure)
  - GET  /                          Interactive Real-Time Moderation Studio UI
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Ensure src/ is importable when running `uvicorn streamshield.server:app` or `python -m`
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from starlette.applications import Starlette  # noqa: E402
from starlette.middleware.cors import CORSMiddleware  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocket, WebSocketDisconnect  # noqa: E402

from streamshield import LABELS  # noqa: E402
from streamshield.classifier import ToxicStreamClassifier, load_or_train_classifier  # noqa: E402
from streamshield.policy import StreamModerationEngine  # noqa: E402
from streamshield.simulator import LiveStreamSimulator  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT_DIR / "static"


class ConnectionHub:
    """Manages active WebSocket moderator dashboards for live event broadcast."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message, ensure_ascii=False)
        async with self._lock:
            targets = list(self._clients)
        stale: list[WebSocket] = []
        for client in targets:
            try:
                await client.send_text(payload)
            except Exception:
                stale.append(client)
        if stale:
            async with self._lock:
                for client in stale:
                    self._clients.discard(client)


class AppState:
    def __init__(self) -> None:
        self.started_at = time.time()
        self.classifier: ToxicStreamClassifier = load_or_train_classifier()
        self.engine = StreamModerationEngine()
        self.hub = ConnectionHub()
        self.simulator = LiveStreamSimulator(seed=2026)
        self.sim_task: asyncio.Task[None] | None = None
        self.sim_running = False
        self.sim_scenario = "mixed"
        self.sim_rate_hz = 2.0


state: AppState | None = None


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState()
    return state


@asynccontextmanager
async def lifespan(_app: Starlette):
    app_state = get_state()
    yield
    if app_state.sim_task and not app_state.sim_task.done():
        app_state.sim_task.cancel()


async def _run_simulator(app_state: AppState) -> None:
    try:
        while app_state.sim_running:
            sim_msg = app_state.simulator.next_message(app_state.sim_scenario)
            clf_out = app_state.classifier.predict(sim_msg.text, explain=True)
            event = app_state.engine.evaluate(
                clf_out,
                username=sim_msg.username,
                channel=sim_msg.channel,
            )
            await app_state.hub.broadcast(
                {
                    "type": "moderation_event",
                    "event": event,
                    "metrics": app_state.engine.get_metrics(),
                    "simulator": {
                        "running": app_state.sim_running,
                        "scenario": app_state.sim_scenario,
                        "rate_hz": app_state.sim_rate_hz,
                    },
                }
            )
            delay = 1.0 / max(0.25, min(app_state.sim_rate_hz, 20.0))
            await asyncio.sleep(delay)
    except asyncio.CancelledError:
        pass


async def index(_request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def health(_request: Request) -> JSONResponse:
    app_state = get_state()
    return JSONResponse(
        {
            "status": "healthy",
            "service": "streamshield-moderator",
            "version": "1.0.0",
            "model_loaded": app_state.classifier is not None,
            "labels": list(LABELS),
            "uptime_sec": round(time.time() - app_state.started_at, 2),
        }
    )


async def moderate_single(request: Request) -> JSONResponse:
    app_state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Field 'text' is required and cannot be empty"}, status_code=422)

    username = str(body.get("username", "api_user"))[:48]
    channel = str(body.get("channel", "#api-stream"))[:48]
    explain = bool(body.get("explain", True))

    clf_out = app_state.classifier.predict(text, explain=explain)
    event = app_state.engine.evaluate(clf_out, username=username, channel=channel)

    await app_state.hub.broadcast(
        {
            "type": "moderation_event",
            "event": event,
            "metrics": app_state.engine.get_metrics(),
        }
    )
    return JSONResponse(event)


async def moderate_batch(request: Request) -> JSONResponse:
    app_state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    items = body.get("messages")
    if not isinstance(items, list) or not items:
        return JSONResponse({"error": "Field 'messages' must be a non-empty list"}, status_code=422)
    if len(items) > 500:
        return JSONResponse({"error": "Maximum batch size is 500 messages"}, status_code=422)

    texts = [str(m.get("text", "") if isinstance(m, dict) else m) for m in items]
    usernames = [
        str(m.get("username", "batch_user"))[:48] if isinstance(m, dict) else "batch_user"
        for m in items
    ]
    channels = [
        str(m.get("channel", "#batch"))[:48] if isinstance(m, dict) else "#batch"
        for m in items
    ]

    t0 = time.perf_counter()
    outputs = app_state.classifier.predict_batch(texts, explain=False)
    events = [
        app_state.engine.evaluate(out, username=u, channel=c)
        for out, u, c in zip(outputs, usernames, channels)
    ]
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return JSONResponse(
        {
            "count": len(events),
            "total_latency_ms": total_ms,
            "avg_per_message_ms": round(total_ms / max(len(events), 1), 3),
            "results": events,
        }
    )


async def get_metrics(_request: Request) -> JSONResponse:
    app_state = get_state()
    metrics = app_state.engine.get_metrics()
    metrics["simulator"] = {
        "running": app_state.sim_running,
        "scenario": app_state.sim_scenario,
        "rate_hz": app_state.sim_rate_hz,
    }
    return JSONResponse(metrics)


async def get_evaluation(_request: Request) -> JSONResponse:
    app_state = get_state()
    return JSONResponse(app_state.classifier.evaluation_report)


async def get_audit(request: Request) -> JSONResponse:
    app_state = get_state()
    limit = min(200, max(1, int(request.query_params.get("limit", "50"))))
    action_filter = request.query_params.get("action") or None
    rows = app_state.engine.audit.list_recent(limit=limit, action_filter=action_filter)
    return JSONResponse({"events": rows})


async def review_audit_event(request: Request) -> JSONResponse:
    app_state = get_state()
    event_id = request.path_params["event_id"]
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    decision = str(body.get("decision", "")).upper()
    if decision not in {"CONFIRMED_VIOLATION", "FALSE_POSITIVE"}:
        return JSONResponse(
            {"error": "decision must be 'CONFIRMED_VIOLATION' or 'FALSE_POSITIVE'"},
            status_code=422,
        )

    ok = app_state.engine.record_human_feedback(event_id, decision)
    if not ok:
        return JSONResponse({"error": "Event not found"}, status_code=404)

    await app_state.hub.broadcast(
        {
            "type": "review_updated",
            "event_id": event_id,
            "decision": decision,
        }
    )
    return JSONResponse({"status": "updated", "event_id": event_id, "decision": decision})


async def update_policy(request: Request) -> JSONResponse:
    app_state = get_state()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    app_state.engine.policy.update(body)
    updated_policy = app_state.engine.policy.to_dict()
    await app_state.hub.broadcast({"type": "policy_updated", "policy": updated_policy})
    return JSONResponse({"status": "updated", "policy": updated_policy})


async def ws_stream(websocket: WebSocket) -> None:
    app_state = get_state()
    await app_state.hub.connect(websocket)
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "snapshot",
                    "metrics": app_state.engine.get_metrics(),
                    "evaluation": app_state.classifier.evaluation_report,
                    "simulator": {
                        "running": app_state.sim_running,
                        "scenario": app_state.sim_scenario,
                        "rate_hz": app_state.sim_rate_hz,
                    },
                },
                ensure_ascii=False,
            )
        )

        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"type": "error", "message": "Invalid JSON"}))
                continue

            msg_type = msg.get("type", "chat")
            if msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            elif msg_type == "chat":
                text = str(msg.get("text", "")).strip()
                if not text:
                    continue
                username = str(msg.get("username", "live_viewer"))[:48]
                channel = str(msg.get("channel", "#live-main"))[:48]
                clf_out = app_state.classifier.predict(text, explain=True)
                event = app_state.engine.evaluate(clf_out, username=username, channel=channel)
                await app_state.hub.broadcast(
                    {
                        "type": "moderation_event",
                        "event": event,
                        "metrics": app_state.engine.get_metrics(),
                    }
                )
            elif msg_type == "simulator_start":
                app_state.sim_scenario = str(msg.get("scenario", "mixed"))
                app_state.sim_rate_hz = float(msg.get("rate_hz", 2.0))
                if not app_state.sim_running:
                    app_state.sim_running = True
                    app_state.sim_task = asyncio.create_task(_run_simulator(app_state))
                await app_state.hub.broadcast(
                    {
                        "type": "simulator_status",
                        "simulator": {
                            "running": app_state.sim_running,
                            "scenario": app_state.sim_scenario,
                            "rate_hz": app_state.sim_rate_hz,
                        },
                    }
                )
            elif msg_type == "simulator_stop":
                app_state.sim_running = False
                if app_state.sim_task and not app_state.sim_task.done():
                    app_state.sim_task.cancel()
                await app_state.hub.broadcast(
                    {
                        "type": "simulator_status",
                        "simulator": {
                            "running": False,
                            "scenario": app_state.sim_scenario,
                            "rate_hz": app_state.sim_rate_hz,
                        },
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        await app_state.hub.disconnect(websocket)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/v1/health", health, methods=["GET"]),
    Route("/api/v1/moderate", moderate_single, methods=["POST"]),
    Route("/api/v1/moderate/batch", moderate_batch, methods=["POST"]),
    Route("/api/v1/metrics", get_metrics, methods=["GET"]),
    Route("/api/v1/evaluation", get_evaluation, methods=["GET"]),
    Route("/api/v1/audit", get_audit, methods=["GET"]),
    Route("/api/v1/audit/{event_id}/review", review_audit_event, methods=["POST"]),
    Route("/api/v1/policy", update_policy, methods=["POST"]),
    WebSocketRoute("/ws/stream", ws_stream),
]

if STATIC_DIR.exists():
    routes.append(Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"))

app = Starlette(debug=False, routes=routes, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

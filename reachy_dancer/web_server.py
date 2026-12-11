"""Lightweight FastAPI + WebSocket server for live tuning and telemetry."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from reachy_dancer.audio_analyzer import AudioFeatures
from reachy_dancer.choreography import TargetPose
from reachy_dancer.config import ConfigStore

logger = logging.getLogger("reachy_dancer.web")
STATIC_DIR = Path(__file__).parent / "static"


class TelemetryStore:
    """Thread-safe holder for the latest audio features, pose, and status."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._features = AudioFeatures()
        self._pose = TargetPose()
        self._active_style = "groove"
        self._choreo_state: dict[str, Any] = {
            "active_style": "groove",
            "prev_style": None,
            "style_blend": 1.0,
            "clock_weight": 0.25,
            "phrase_segment": "core",
            "bar_in_phrase": 1,
            "beat_in_bar": 1,
            "drop_impulse": 0.0,
        }
        self._mic_active = "reachy"
        self._mic_error: str | None = None
        self._loop_ticks = 0
        self._audio_chunks = 0
        self._last_error: str | None = None

    def update(
        self,
        features: AudioFeatures,
        pose: TargetPose,
        active_style: str,
        mic_active: str,
        mic_error: str | None = None,
        loop_ticks: int = 0,
        audio_chunks: int = 0,
        last_error: str | None = None,
        choreo_state: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._features = features
            self._pose = pose
            self._active_style = active_style
            if choreo_state is not None:
                self._choreo_state = dict(choreo_state)
            else:
                self._choreo_state["active_style"] = active_style
            self._mic_active = mic_active
            self._mic_error = mic_error
            self._loop_ticks = loop_ticks
            self._audio_chunks = audio_chunks
            self._last_error = last_error

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "features": asdict(self._features),
                "pose": self._pose.to_dict(),
                "active_style": self._active_style,
                "choreo": dict(self._choreo_state),
                "mic_active": self._mic_active,
                "mic_error": self._mic_error,
                "debug": {
                    "loop_ticks": self._loop_ticks,
                    "audio_chunks": self._audio_chunks,
                    "last_error": self._last_error,
                },
            }


class ConfigPatch(BaseModel):
    enabled: bool | None = None
    mic_source: str | None = None
    style_mode: str | None = None
    sensitivity: float | None = None
    noise_gate: float | None = None
    energy_scale: float | None = None
    latency_offset_ms: float | None = None


def register_routes(
    app: FastAPI,
    config_store: ConfigStore,
    telemetry: TelemetryStore,
    include_index: bool = True,
) -> None:
    """Attach Reachy Dancer API and WebSocket routes to an existing FastAPI app."""
    if include_index:

        @app.get("/", response_class=HTMLResponse)
        async def index() -> HTMLResponse:
            html_path = STATIC_DIR / "index.html"
            return HTMLResponse(
                content=html_path.read_text(encoding="utf-8"),
                headers={"Cache-Control": "no-store"},
            )

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        snap = telemetry.snapshot()
        snap["config"] = config_store.snapshot().to_dict()
        return snap

    @app.get("/api/debug")
    async def get_debug() -> dict[str, Any]:
        snap = telemetry.snapshot()
        snap["config"] = config_store.snapshot().to_dict()
        return snap

    @app.post("/api/config")
    async def patch_config(patch: ConfigPatch) -> dict[str, Any]:
        updates = {k: v for k, v in patch.model_dump().items() if v is not None}
        updated = config_store.update(**updates)
        return {"config": updated.to_dict()}

    @app.websocket("/ws")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                snap = telemetry.snapshot()
                snap["config"] = config_store.snapshot().to_dict()
                await websocket.send_json(snap)
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    # If ReachyMiniApp already mounted StaticFiles at "/", keep it at the end
    # so /api/* and /ws routes match before the catch-all static mount.
    root_mounts = [
        r for r in app.router.routes if getattr(r, "path", None) in ("", "/") and type(r).__name__ == "Mount"
    ]
    if root_mounts:
        other_routes = [r for r in app.router.routes if r not in root_mounts]
        app.router.routes[:] = other_routes + root_mounts


def create_app(config_store: ConfigStore, telemetry: TelemetryStore) -> FastAPI:
    app = FastAPI(title="Reachy Dancer", version="0.1.0")
    register_routes(app, config_store, telemetry, include_index=True)
    return app


class WebServerThread:
    """Runs uvicorn in a background daemon thread with clean shutdown."""

    def __init__(
        self,
        config_store: ConfigStore,
        telemetry: TelemetryStore,
        host: str = "0.0.0.0",
        port: int = 8042,
    ) -> None:
        self._app = create_app(config_store, telemetry)
        log_level = "debug" if os.environ.get("REACHY_DANCER_DEBUG") == "1" else "info"
        self._config = uvicorn.Config(
            self._app,
            host=host,
            port=port,
            log_level=log_level,
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=2.0)

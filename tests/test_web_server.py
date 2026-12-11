"""Tests for ConfigStore and FastAPI web server routes."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from reachy_dancer.config import ConfigStore
from reachy_dancer.web_server import STATIC_DIR, TelemetryStore, create_app, register_routes


def test_api_state_and_config_patch() -> None:
    store = ConfigStore()
    telemetry = TelemetryStore()
    client = TestClient(create_app(store, telemetry))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Reachy Dancer" in resp.text

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state_json = state_resp.json()
    assert state_json["config"]["mic_source"] == "reachy"
    assert state_json["choreo"]["active_style"] == "groove"
    assert state_json["choreo"]["phrase_segment"] == "core"
    assert state_json["choreo"]["style_blend"] == 1.0

    patch_resp = client.post(
        "/api/config",
        json={"mic_source": "system", "style_mode": "buildup", "latency_offset_ms": 65.0},
    )
    assert patch_resp.status_code == 200
    cfg = patch_resp.json()["config"]
    assert cfg["mic_source"] == "system"
    assert cfg["style_mode"] == "buildup"
    assert cfg["latency_offset_ms"] == 65.0

    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
        assert "features" in msg
        assert "pose" not in msg
        assert "choreo" in msg
        assert msg["config"]["mic_source"] == "system"

    reset_resp = client.post("/api/phrase/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"ok": True}
    assert telemetry.consume_phrase_reset() is True
    assert telemetry.consume_phrase_reset() is False


def test_register_routes_with_premouunted_static_root() -> None:
    app = FastAPI()
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    store = ConfigStore()
    telemetry = TelemetryStore()
    register_routes(app, store, telemetry, include_index=False)

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/state").status_code == 200
    with client.websocket_connect("/ws") as ws:
        assert "features" in ws.receive_json()

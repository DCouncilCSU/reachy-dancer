"""ReachyMiniApp entrypoint and local simulator CLI for Reachy Dancer."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import Any

import numpy as np

from reachy_dancer.audio_analyzer import AudioAnalyzer
from reachy_dancer.audio_sources import AudioSource, ReachyMicSource, SystemMicSource
from reachy_dancer.choreography import ChoreographyEngine, TargetPose
from reachy_dancer.config import ConfigStore, DanceConfig
from reachy_dancer.web_server import TelemetryStore, WebServerThread, register_routes

logger = logging.getLogger("reachy_dancer")

try:
    from reachy_mini import ReachyMini, ReachyMiniApp
    from reachy_mini.utils import create_head_pose

    HAS_REACHY_SDK = True
except ImportError:
    HAS_REACHY_SDK = False

    class ReachyMiniApp:  # type: ignore[no-redef]
        """Fallback base class when running --sim without reachy_mini installed."""

        custom_app_url: str | None = None

        def run(self, reachy_mini: Any, stop_event: threading.Event) -> None:
            raise NotImplementedError

    def create_head_pose(**_kwargs: Any) -> np.ndarray:  # type: ignore[misc]
        return np.eye(4, dtype=np.float32)


class _SimReachy:
    """Minimal mock robot used when running with --sim on a dev machine."""

    media = None

    def set_target(self, **_kwargs: Any) -> None:
        return None


class ReachyDancerApp(ReachyMiniApp):
    """On-board / local Reachy Mini app that dances to live microphone audio."""

    custom_app_url: str | None = "http://0.0.0.0:8042"

    def __init__(self, initial_config: DanceConfig | None = None) -> None:
        super().__init__()
        self.config_store = ConfigStore(initial_config)
        self.telemetry = TelemetryStore()

    def run(self, reachy_mini: Any, stop_event: threading.Event) -> None:
        cfg = self.config_store.snapshot()
        settings_app = getattr(self, "settings_app", None)
        web: WebServerThread | None = None
        if settings_app is not None:
            register_routes(settings_app, self.config_store, self.telemetry, include_index=False)
            logger.info("Registered Reachy Dancer routes on ReachyMiniApp settings_app")
        else:
            web = WebServerThread(self.config_store, self.telemetry, port=cfg.web_port)
            web.start()
            logger.info("Reachy Dancer UI listening on http://0.0.0.0:%d", cfg.web_port)

        analyzer = AudioAnalyzer(sample_rate=16000)
        choreo = ChoreographyEngine()

        active_source_name: str | None = None
        source: AudioSource | None = None
        mic_error: str | None = None
        loop_ticks = 0
        audio_chunks = 0
        last_error: str | None = None

        loop_dt = 1.0 / max(20.0, cfg.control_hz)
        last_tick = time.monotonic()

        try:
            while not stop_event.is_set():
                loop_ticks += 1
                cfg = self.config_store.snapshot()

                # Switch audio source dynamically if user toggled it in the UI
                if cfg.mic_source != active_source_name:
                    if source is not None:
                        source.stop()
                        source = None
                    active_source_name = cfg.mic_source
                    mic_error = None
                    try:
                        source = self._open_source(active_source_name, reachy_mini)
                        source.start()
                        analyzer.set_sample_rate(source.sample_rate)
                        logger.info("Opened %s mic at %d Hz", active_source_name, source.sample_rate)
                    except Exception as exc:
                        mic_error = f"{active_source_name} mic unavailable: {exc}"
                        logger.warning(mic_error)
                        source = None

                try:
                    chunk = source.read() if source is not None else None
                except Exception as exc:
                    mic_error = f"{active_source_name} read error: {exc}"
                    logger.warning(mic_error)
                    chunk = None

                if chunk is not None and chunk.size > 0:
                    audio_chunks += 1
                    if audio_chunks == 1:
                        logger.info("First audio chunk received: shape=%s", chunk.shape)
                    features = analyzer.process_chunk(
                        chunk,
                        sensitivity=cfg.sensitivity,
                        noise_gate=cfg.noise_gate,
                        latency_offset_ms=cfg.latency_offset_ms,
                    )
                else:
                    # Feed silence so envelopes/phase decay cleanly if mic is idle
                    features = analyzer.process_chunk(
                        np.zeros(0, dtype=np.float32),
                        sensitivity=cfg.sensitivity,
                        noise_gate=cfg.noise_gate,
                        latency_offset_ms=cfg.latency_offset_ms,
                    )

                now = time.monotonic()
                dt = now - last_tick
                last_tick = now

                pose = choreo.step(features, cfg, dt=dt)
                try:
                    self._send_pose(reachy_mini, pose)
                    last_error = None
                except Exception as exc:
                    last_error = f"set_target error: {exc}"
                    if loop_ticks % 50 == 1:
                        logger.exception("Failed sending pose to robot")

                self.telemetry.update(
                    features=features,
                    pose=pose,
                    active_style=choreo.active_style,
                    choreo_state=choreo.state_dict(),
                    mic_active=active_source_name or "none",
                    mic_error=mic_error,
                    loop_ticks=loop_ticks,
                    audio_chunks=audio_chunks,
                    last_error=last_error,
                )

                elapsed = time.monotonic() - now
                sleep_for = max(0.002, loop_dt - elapsed)
                if stop_event.wait(timeout=sleep_for):
                    break
        finally:
            if source is not None:
                source.stop()
            self._send_pose(reachy_mini, TargetPose())
            if web is not None:
                web.stop()

    @staticmethod
    def _open_source(name: str, reachy_mini: Any) -> AudioSource:
        if name == "reachy" and getattr(reachy_mini, "media", None) is not None:
            return ReachyMicSource(reachy_mini)
        if name == "system":
            return SystemMicSource()
        raise RuntimeError("Reachy media interface is not available")

    @staticmethod
    def _send_pose(reachy_mini: Any, pose: TargetPose) -> None:
        head = create_head_pose(
            x=pose.x_mm,
            y=pose.y_mm,
            z=pose.z_mm,
            roll=pose.roll_deg,
            pitch=pose.pitch_deg,
            yaw=pose.yaw_deg,
            degrees=True,
            mm=True,
        )
        antennas = np.deg2rad([pose.antenna_right_deg, pose.antenna_left_deg])
        body_yaw = float(np.deg2rad(pose.body_yaw_deg))
        reachy_mini.set_target(head=head, antennas=antennas, body_yaw=body_yaw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reachy Dancer")
    parser.add_argument("--sim", action="store_true", help="Run without a physical robot (uses system mic)")
    parser.add_argument("--port", type=int, default=8042, help="Web UI port (default: 8042)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.sim or not HAS_REACHY_SDK:
        stop_event = threading.Event()
        cfg = DanceConfig(mic_source="system", web_port=args.port)
        app = ReachyDancerApp(initial_config=cfg)
        try:
            app.run(_SimReachy(), stop_event)
        except KeyboardInterrupt:
            stop_event.set()
        return

    app = ReachyDancerApp(initial_config=DanceConfig(web_port=args.port))
    try:
        app.wrapped_run()  # type: ignore[attr-defined]
    except KeyboardInterrupt:
        app.stop()  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()

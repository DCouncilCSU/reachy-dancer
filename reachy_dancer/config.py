"""Thread-safe runtime configuration for Reachy Dancer."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Literal

MicSource = Literal["reachy", "system"]
StyleMode = Literal["auto", "groove", "sway", "buildup", "hype", "float"]


@dataclass
class DanceConfig:
    """Mutable runtime settings controlled from the web UI or CLI."""

    enabled: bool = True
    mic_source: MicSource = "reachy"
    style_mode: StyleMode = "auto"
    sensitivity: float = 1.0
    noise_gate: float = 0.015
    energy_scale: float = 1.0
    latency_offset_ms: float = 40.0
    control_hz: float = 50.0
    web_port: int = 8042

    def update(self, **kwargs: object) -> "DanceConfig":
        """Validate and apply partial updates."""
        if "enabled" in kwargs:
            self.enabled = bool(kwargs["enabled"])
        if "mic_source" in kwargs and kwargs["mic_source"] in ("reachy", "system"):
            self.mic_source = kwargs["mic_source"]  # type: ignore[assignment]
        if "style_mode" in kwargs and kwargs["style_mode"] in (
            "auto",
            "groove",
            "sway",
            "buildup",
            "hype",
            "float",
        ):
            self.style_mode = kwargs["style_mode"]  # type: ignore[assignment]
        if "sensitivity" in kwargs:
            self.sensitivity = float(max(0.2, min(3.0, float(kwargs["sensitivity"]))))  # type: ignore[arg-type]
        if "noise_gate" in kwargs:
            self.noise_gate = float(max(0.001, min(0.2, float(kwargs["noise_gate"]))))  # type: ignore[arg-type]
        if "energy_scale" in kwargs:
            self.energy_scale = float(max(0.1, min(1.5, float(kwargs["energy_scale"]))))  # type: ignore[arg-type]
        if "latency_offset_ms" in kwargs:
            self.latency_offset_ms = float(
                max(-150.0, min(250.0, float(kwargs["latency_offset_ms"])))  # type: ignore[arg-type]
            )
        return self

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ConfigStore:
    """Thread-safe wrapper around DanceConfig."""

    def __init__(self, initial: DanceConfig | None = None) -> None:
        self._lock = threading.Lock()
        self._config = initial or DanceConfig()

    def snapshot(self) -> DanceConfig:
        with self._lock:
            return DanceConfig(**asdict(self._config))

    def update(self, **kwargs: object) -> DanceConfig:
        with self._lock:
            self._config.update(**kwargs)
            return DanceConfig(**asdict(self._config))

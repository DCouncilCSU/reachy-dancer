"""Procedural choreography engine mapping musical features to Reachy Mini poses."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from reachy_dancer.audio_analyzer import AudioFeatures
from reachy_dancer.config import DanceConfig

GROOVE_ROTATION = ("groove", "sway")


@dataclass(frozen=True)
class StyleParams:
    """Parameters defining a procedural dance style."""

    speed: float # Movement speed.
    z_base: float # Base vertical (Z) position.
    z_beat: float # Vertical movement triggered by beats.
    pitch_beat: float # Pitch movement triggered by beats.
    roll_sway: float # Lateral roll motion.
    yaw_sway: float # Sideways sway motion.
    body_sway: float # Body rotation around the vertical axis.
    y_sway: float # Lateral movement triggered by beats.
    ant_beat: float # Antenna movement triggered by beats.
    ant_snare: float # Antenna movement triggered by snares.
    sway_freq: float  # 1.0 = half-time (2 beats), 0.5 = quarter-time (4 beats)


STYLE_TABLE: dict[str, StyleParams] = {
    "groove": StyleParams(
        speed=10.0, z_base=3.0, z_beat=-5.0, pitch_beat=11.0,
        roll_sway=6.0, yaw_sway=10.0, body_sway=14.0, y_sway=0.0,
        ant_beat=10.0, ant_snare=10.0, sway_freq=1.0,
    ),
    "sway": StyleParams(
        speed=9.0, z_base=4.0, z_beat=-4.0, pitch_beat=7.5,
        roll_sway=11.5, yaw_sway=14.0, body_sway=-18.0, y_sway=6.0,
        ant_beat=12.0, ant_snare=8.0, sway_freq=1.0,
    ),
    "hype": StyleParams(
        speed=13.0, z_base=4.0, z_beat=-6.0, pitch_beat=12.5,
        roll_sway=11.5, yaw_sway=16.0, body_sway=22.0, y_sway=6.0,
        ant_beat=14.0, ant_snare=14.0, sway_freq=0.5,
    ),
}


@dataclass
class TargetPose:
    """Target robot pose in millimeter / degree coordinates."""

    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    antenna_right_deg: float = 0.0
    antenna_left_deg: float = 0.0
    body_yaw_deg: float = 0.0

    def clamped(self) -> "TargetPose":
        """Clamp all axes to collision-safe physical limits for Reachy Mini."""
        pitch = max(-14.0, min(14.0, self.pitch_deg))
        roll = max(-14.0, min(14.0, self.roll_deg))
        # Lift minimum Z when head is pitched/rolled to avoid head-to-body collar contact
        min_z = -2.0 + 0.25 * (abs(pitch) + abs(roll))
        z_mm = max(min_z, min(14.0, self.z_mm))
        return TargetPose(
            x_mm=max(-8.0, min(8.0, self.x_mm)),
            y_mm=max(-8.0, min(8.0, self.y_mm)),
            z_mm=z_mm,
            roll_deg=roll,
            pitch_deg=pitch,
            yaw_deg=max(-24.0, min(24.0, self.yaw_deg)),
            antenna_right_deg=max(-45.0, min(45.0, self.antenna_right_deg)),
            antenna_left_deg=max(-45.0, min(45.0, self.antenna_left_deg)),
            body_yaw_deg=max(-30.0, min(30.0, self.body_yaw_deg)),
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class ChoreographyEngine:
    """Stateful 50Hz procedural dance generator with smooth pose damping."""

    def __init__(self) -> None:
        self._current = TargetPose()
        self._active_style = "groove"
        self._snare_impulse = 0.0
        self._kick_impulse = 0.0
        self._time = 0.0
        self._style_change_time = -10.0
        self._style_change_beat = -100

    @property
    def active_style(self) -> str:
        return self._active_style

    
    def step(self, features: AudioFeatures, config: DanceConfig, dt: float) -> TargetPose:
        """Computes the next smoothed TargetPose based on the current audio features."""
        dt = max(0.001, min(0.1, dt))
        self._time += dt

        if not config.enabled or not features.is_active:
            self._snare_impulse *= math.exp(-10.0 * dt)
            self._kick_impulse *= math.exp(-10.0 * dt)
            return self._smooth_toward(TargetPose(), dt=dt, speed=5.0)

        self._snare_impulse = 1.0 if features.snare_onset else self._snare_impulse * math.exp(-12.0 * dt)
        self._kick_impulse = 1.0 if features.kick_onset else self._kick_impulse * math.exp(-10.0 * dt)

        self._active_style = self._select_style(features, config)
        amp = config.energy_scale * (0.65 + 0.45 * min(1.0, features.energy + 0.35 * features.kick))
        target = self._generate_pose(self._active_style, features, amp).clamped()

        speed = 4.5 if self._active_style == "float" else STYLE_TABLE[self._active_style].speed
        return self._smooth_toward(target, dt=dt, speed=speed)

    def _select_style(self, features: AudioFeatures, config: DanceConfig) -> str:
        """Selects the active style based on the current audio features."""
        if config.style_mode != "auto":
            return config.style_mode

        if features.section in ("breakdown", "quiet") or features.time_since_beat >= 2.5:
            desired = "float"
        elif features.section == "drop":
            desired = "hype"
        else:
            phrase_slot = features.beat_count // 16
            desired = GROOVE_ROTATION[phrase_slot % len(GROOVE_ROTATION)]

        if desired == self._active_style:
            return self._active_style

        beats_held = features.beat_count - self._style_change_beat
        time_held = self._time - self._style_change_time
        if time_held >= 4.0 and (beats_held >= 8 or self._active_style == "float"):
            self._style_change_time = self._time
            self._style_change_beat = features.beat_count
            return desired

        return self._active_style

    
    def _generate_pose(self, style: str, f: AudioFeatures, amp: float) -> TargetPose:
        """Generates the target pose for the given style."""
        # Slow, non-repeating organic drift across phrases
        drift_yaw = 6.0 * math.sin(self._time * 0.23) + 3.0 * math.sin(self._time * 0.41)
        drift_roll = 3.0 * math.sin(self._time * 0.31)
        drift_pitch = 2.5 * math.cos(self._time * 0.19)
        drift_ant = 5.0 * math.sin(self._time * 0.29)

        if style == "float":
            slow_t = self._time * 0.9
            return TargetPose(
                z_mm=6.0 + 3.0 * amp * math.sin(slow_t),
                roll_deg=amp * (9.0 * math.sin(slow_t * 0.7) + 0.5 * drift_roll),
                pitch_deg=amp * (-5.0 + 4.0 * math.cos(slow_t * 0.55) + 0.5 * drift_pitch),
                yaw_deg=amp * (15.0 * math.sin(slow_t * 0.45) + 0.5 * drift_yaw),
                antenna_right_deg=28.0 + 6.0 * amp * math.sin(slow_t + 0.4),
                antenna_left_deg=28.0 + 6.0 * amp * math.sin(slow_t - 0.4),
                body_yaw_deg=10.0 * amp * math.sin(slow_t * 0.35),
            )

        p = STYLE_TABLE.get(style, STYLE_TABLE["groove"])
        theta = 2.0 * math.pi * f.beat_phase
        sway_angle = math.pi * p.sway_freq * ((f.beat_count % int(round(2.0 / p.sway_freq))) + f.beat_phase)

        kick_punch = f.beat_pulse * (0.5 + 0.5 * f.kick) + 0.4 * self._kick_impulse
        snare_snap = self._snare_impulse * (1.0 if (f.beat_count % 2 == 0) else -1.0)
        sway_sin = math.sin(sway_angle)

        return TargetPose(
            y_mm=amp * p.y_sway * sway_sin,
            z_mm=p.z_base + amp * p.z_beat * kick_punch,
            roll_deg=amp * (p.roll_sway * sway_sin + drift_roll),
            pitch_deg=amp * (p.pitch_beat * kick_punch + drift_pitch),
            yaw_deg=amp * (p.yaw_sway * sway_sin + drift_yaw),
            antenna_right_deg=amp * (p.ant_beat * math.sin(theta) + p.ant_snare * snare_snap + drift_ant),
            antenna_left_deg=amp * (p.ant_beat * math.sin(theta) - p.ant_snare * snare_snap - 0.6 * drift_ant),
            body_yaw_deg=amp * (p.body_sway * sway_sin + 0.5 * drift_yaw),
        )

    @staticmethod
    def _slew_step(current: float, target: float, alpha: float, max_delta: float) -> float:
        """Makes movement smooth and natural."""
        delta = max(-max_delta, min(max_delta, alpha * (target - current)))
        return current + delta

    def _smooth_toward(self, target: TargetPose, dt: float, speed: float) -> TargetPose:
        """Smoothly interpolates between the current pose and the target pose using slew rate limiting to prevent jerky movements."""
        alpha = 1.0 - math.exp(-speed * dt)
        max_mm = 45.0 * dt
        max_head_deg = 110.0 * dt
        max_body_deg = 85.0 * dt
        max_ant_deg = 160.0 * dt
        c = self._current
        self._current = TargetPose(
            x_mm=self._slew_step(c.x_mm, target.x_mm, alpha, max_mm),
            y_mm=self._slew_step(c.y_mm, target.y_mm, alpha, max_mm),
            z_mm=self._slew_step(c.z_mm, target.z_mm, alpha, max_mm),
            roll_deg=self._slew_step(c.roll_deg, target.roll_deg, alpha, max_head_deg),
            pitch_deg=self._slew_step(c.pitch_deg, target.pitch_deg, alpha, max_head_deg),
            yaw_deg=self._slew_step(c.yaw_deg, target.yaw_deg, alpha, max_head_deg),
            antenna_right_deg=self._slew_step(c.antenna_right_deg, target.antenna_right_deg, alpha, max_ant_deg),
            antenna_left_deg=self._slew_step(c.antenna_left_deg, target.antenna_left_deg, alpha, max_ant_deg),
            body_yaw_deg=self._slew_step(c.body_yaw_deg, target.body_yaw_deg, alpha, max_body_deg),
        ).clamped()
        return self._current

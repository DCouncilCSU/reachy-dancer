"""Procedural choreography engine mapping musical features to Reachy Mini poses."""

from __future__ import annotations

import math
from dataclasses import dataclass

from reachy_dancer.audio_analyzer import AudioFeatures
from reachy_dancer.config import DanceConfig

GROOVE_ROTATION = ("groove", "sway")


@dataclass(frozen=True)
class SmoothingProfile:
    """Asymmetric attack/release speeds for transient vs sway axes."""

    transient_attack: float
    transient_release: float
    sway_speed: float

    def lerp(self, other: "SmoothingProfile", t: float) -> "SmoothingProfile":
        u = 1.0 - t
        return SmoothingProfile(
            transient_attack=u * self.transient_attack + t * other.transient_attack,
            transient_release=u * self.transient_release + t * other.transient_release,
            sway_speed=u * self.sway_speed + t * other.sway_speed,
        )


SMOOTHING_PROFILES: dict[str, SmoothingProfile] = {
    "groove": SmoothingProfile(transient_attack=18.0, transient_release=9.5, sway_speed=9.0),
    "sway": SmoothingProfile(transient_attack=14.0, transient_release=8.5, sway_speed=7.5),
    "buildup": SmoothingProfile(transient_attack=16.0, transient_release=9.0, sway_speed=8.0),
    "hype": SmoothingProfile(transient_attack=22.0, transient_release=11.0, sway_speed=11.5),
    "float": SmoothingProfile(transient_attack=6.5, transient_release=4.5, sway_speed=4.2),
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

    def lerp(self, other: "TargetPose", t: float) -> "TargetPose":
        """Linearly interpolate between self (t=0) and other (t=1)."""
        u = 1.0 - t
        return TargetPose(
            x_mm=u * self.x_mm + t * other.x_mm,
            y_mm=u * self.y_mm + t * other.y_mm,
            z_mm=u * self.z_mm + t * other.z_mm,
            roll_deg=u * self.roll_deg + t * other.roll_deg,
            pitch_deg=u * self.pitch_deg + t * other.pitch_deg,
            yaw_deg=u * self.yaw_deg + t * other.yaw_deg,
            antenna_right_deg=u * self.antenna_right_deg + t * other.antenna_right_deg,
            antenna_left_deg=u * self.antenna_left_deg + t * other.antenna_left_deg,
            body_yaw_deg=u * self.body_yaw_deg + t * other.body_yaw_deg,
        )

    def __add__(self, other: "TargetPose") -> "TargetPose":
        return TargetPose(
            x_mm=self.x_mm + other.x_mm,
            y_mm=self.y_mm + other.y_mm,
            z_mm=self.z_mm + other.z_mm,
            roll_deg=self.roll_deg + other.roll_deg,
            pitch_deg=self.pitch_deg + other.pitch_deg,
            yaw_deg=self.yaw_deg + other.yaw_deg,
            antenna_right_deg=self.antenna_right_deg + other.antenna_right_deg,
            antenna_left_deg=self.antenna_left_deg + other.antenna_left_deg,
            body_yaw_deg=self.body_yaw_deg + other.body_yaw_deg,
        )


class ChoreographyEngine:
    """Stateful 50Hz procedural dance generator with layered musical mapping."""

    # Inter-axis phase lags (radians) for overlapping action: body leads, head and antennas trail
    _HEAD_YAW_LAG = 0.45
    _ROLL_LAG = 0.75
    _ANTENNA_LAG = 1.05

    def __init__(self) -> None:
        self._current = TargetPose()
        self._active_style = "groove"
        self._prev_style: str | None = None
        self._style_blend = 1.0
        self._snare_impulse = 0.0
        self._snare_sign = 1.0
        self._kick_impulse = 0.0
        self._drop_impulse = 0.0
        self._clock_weight = 0.25
        self._beat_count = 0
        self._phrase_beat = 0
        self._time = 0.0
        self._style_change_time = -10.0
        self._style_change_beat = -100

    @property
    def active_style(self) -> str:
        return self._active_style

    def state_dict(self) -> dict[str, object]:
        """Return internal choreography state for live UI telemetry."""
        beat_in_phrase = self._phrase_beat % 32
        if beat_in_phrase < 16:
            phrase_segment = "core"
        elif beat_in_phrase < 24:
            phrase_segment = "variation"
        else:
            phrase_segment = "turnaround"
        return {
            "active_style": self._active_style,
            "prev_style": self._prev_style,
            "style_blend": round(self._style_blend, 3),
            "clock_weight": round(self._clock_weight, 3),
            "phrase_segment": phrase_segment,
            "bar_in_phrase": (beat_in_phrase // 4) + 1,
            "beat_in_bar": (beat_in_phrase % 4) + 1,
            "drop_impulse": round(self._drop_impulse, 3),
        }

    def step(self, features: AudioFeatures, config: DanceConfig, dt: float) -> TargetPose:
        """Compute the next smoothed TargetPose given current audio features."""
        dt = max(0.001, min(0.1, dt))
        self._time += dt

        if not config.enabled or not features.is_active:
            self._snare_impulse *= math.exp(-10.0 * dt)
            self._kick_impulse *= math.exp(-10.0 * dt)
            self._drop_impulse *= math.exp(-6.0 * dt)
            neutral_profile = SmoothingProfile(transient_attack=5.0, transient_release=5.0, sway_speed=5.0)
            return self._smooth_toward(TargetPose(), dt=dt, profile=neutral_profile)

        if features.snare_onset:
            self._snare_sign = -self._snare_sign
            self._snare_impulse = 1.0
        else:
            self._snare_impulse *= math.exp(-12.0 * dt)

        self._kick_impulse = 1.0 if features.kick_onset else self._kick_impulse * math.exp(-10.0 * dt)
        self._drop_impulse *= math.exp(-4.5 * dt)

        # Smooth clock_weight so confidence shifts (e.g. tempo re-acquisition) never cause visual jumps
        target_clock_weight = 0.25 + 0.75 * max(0.0, min(1.0, features.bpm_confidence))
        clock_alpha = 1.0 - math.exp(-4.0 * dt)
        self._clock_weight += clock_alpha * (target_clock_weight - self._clock_weight)
        self._beat_count = features.beat_count
        self._phrase_beat = features.phrase_beat % 32

        next_style = self._select_style(features, config)
        if next_style != self._active_style:
            self._prev_style = self._active_style
            self._active_style = next_style
            self._style_blend = 0.0
            if next_style == "hype":
                self._drop_impulse = 1.0

        if self._style_blend < 1.0:
            beat_sec = 60.0 / max(60.0, features.bpm)
            crossfade_sec = max(0.4, min(1.2, 1.5 * beat_sec))
            self._style_blend = min(1.0, self._style_blend + dt / crossfade_sec)
            if self._style_blend >= 1.0:
                self._prev_style = None

        amp = config.energy_scale * (0.65 + 0.45 * min(1.0, features.energy + 0.35 * features.kick))
        target = self._compose_pose(self._active_style, features, amp, self._clock_weight)
        profile = SMOOTHING_PROFILES.get(self._active_style, SMOOTHING_PROFILES["groove"])

        if self._prev_style is not None and self._style_blend < 1.0:
            prev_target = self._compose_pose(self._prev_style, features, amp, self._clock_weight)
            smooth_t = self._style_blend * self._style_blend * (3.0 - 2.0 * self._style_blend)
            target = prev_target.lerp(target, smooth_t)
            prev_profile = SMOOTHING_PROFILES.get(self._prev_style, SMOOTHING_PROFILES["groove"])
            profile = prev_profile.lerp(profile, smooth_t)

        return self._smooth_toward(target.clamped(), dt=dt, profile=profile)

    def _select_style(self, features: AudioFeatures, config: DanceConfig) -> str:
        if config.style_mode != "auto":
            return config.style_mode

        if features.section in ("breakdown", "quiet") or features.time_since_beat >= 2.5:
            desired = "float"
        elif features.section == "drop":
            desired = "hype"
        elif features.section == "buildup":
            desired = "buildup"
        else:
            phrase_slot = (features.phrase_beat % 32) // 16
            desired = GROOVE_ROTATION[phrase_slot % len(GROOVE_ROTATION)]

        if desired == self._active_style:
            return self._active_style

        beats_held = features.beat_count - self._style_change_beat
        time_held = self._time - self._style_change_time

        # Allow buildup -> hype to hit the drop promptly instead of waiting a full 4s dwell
        fast_drop = self._active_style == "buildup" and desired == "hype" and time_held >= 1.5 and beats_held >= 2
        normal_switch = time_held >= 4.0 and (beats_held >= 8 or self._active_style == "float")
        if fast_drop or normal_switch:
            self._style_change_time = self._time
            self._style_change_beat = features.beat_count
            return desired

        return self._active_style

    def _compose_pose(self, style: str, f: AudioFeatures, amp: float, clock_weight: float) -> TargetPose:
        """Compose a TargetPose from style groove, 3-band accents, and 32-beat phrase arc."""
        # 32-beat phrase structure: bars 1-4 core, bars 5-6 B-variation, bars 7-8 turnaround
        beat_in_phrase = f.phrase_beat % 32
        is_b_section = 16 <= beat_in_phrase < 24
        turnaround_ramp = (
            max(0.0, min(1.0, (beat_in_phrase - 24 + f.beat_phase) / 8.0))
            if beat_in_phrase >= 24
            else 0.0
        )
        turnaround_hit = math.exp(-5.0 * f.beat_phase) if beat_in_phrase == 31 else 0.0
        phrase_amp = amp * (1.0 + 0.15 * turnaround_ramp)

        if style == "float":
            return self._pose_float(f, phrase_amp)
        if style == "sway":
            base = self._pose_sway(f, phrase_amp, clock_weight, is_b_section)
            accents = self._band_accents(f, phrase_amp, clock_weight, kick_scale=0.75, snare_scale=0.85, hihat_scale=1.0)
        elif style == "buildup":
            base = self._pose_buildup(f, phrase_amp, clock_weight)
            accents = self._band_accents(f, phrase_amp, clock_weight, kick_scale=0.55, snare_scale=1.0, hihat_scale=1.35)
        elif style == "hype":
            base = self._pose_hype(f, phrase_amp, clock_weight, is_b_section)
            accents = self._band_accents(f, phrase_amp, clock_weight, kick_scale=1.25, snare_scale=1.35, hihat_scale=1.15)
        else:
            base = self._pose_groove(f, phrase_amp, clock_weight, is_b_section)
            accents = self._band_accents(f, phrase_amp, clock_weight, kick_scale=1.0, snare_scale=1.0, hihat_scale=1.0)

        turnaround_pose = TargetPose(
            x_mm=phrase_amp * 2.2 * turnaround_hit,
            z_mm=phrase_amp * 2.0 * turnaround_hit,
            pitch_deg=phrase_amp * (-3.5) * turnaround_hit,
            antenna_right_deg=phrase_amp * 10.0 * turnaround_hit,
            antenna_left_deg=phrase_amp * 10.0 * turnaround_hit,
        )
        return base + accents + turnaround_pose

    def _organic_drift(self) -> tuple[float, float, float, float]:
        """Slow, non-repeating organic drift across phrases (yaw, roll, pitch, antenna)."""
        drift_yaw = 5.0 * math.sin(self._time * 0.23) + 2.5 * math.sin(self._time * 0.41)
        drift_roll = 2.5 * math.sin(self._time * 0.31)
        drift_pitch = 2.0 * math.cos(self._time * 0.19)
        drift_ant = 4.5 * math.sin(self._time * 0.29)
        return drift_yaw, drift_roll, drift_pitch, drift_ant

    @staticmethod
    def _downbeat_rebound(beat_phase: float) -> float:
        """Sharp downbeat hit at phase 0.0 with a gentle upbeat rebound around phase 0.5."""
        downbeat = math.exp(-6.0 * beat_phase)
        rebound = math.sin(math.pi * beat_phase) ** 2
        return downbeat - 0.35 * rebound

    @staticmethod
    def _sway_angle(f: AudioFeatures, sway_freq: float) -> float:
        period_beats = max(1, int(round(2.0 / sway_freq)))
        return math.pi * sway_freq * ((f.phrase_beat % period_beats) + f.beat_phase)

    def _band_accents(
        self,
        f: AudioFeatures,
        amp: float,
        clock_weight: float,
        kick_scale: float,
        snare_scale: float,
        hihat_scale: float,
    ) -> TargetPose:
        """Audio-driven 3-band accents (kick, snare, hi-hat) layered over base groove."""
        kick_drive = 0.55 * f.kick + 0.55 * self._kick_impulse
        snare_drive = (0.45 * f.snare + 0.75 * self._snare_impulse) * self._snare_sign

        # High-frequency antenna shimmer driven by hi-hat envelope
        hat_osc = math.sin(8.0 * math.pi * f.beat_phase * clock_weight + self._time * 16.0)
        hihat_flutter = f.hihat * hat_osc * hihat_scale

        return TargetPose(
            x_mm=amp * (3.2 * kick_scale * kick_drive - 1.8 * snare_scale * abs(snare_drive)),
            y_mm=amp * (1.2 * snare_scale * snare_drive),
            z_mm=amp * (-2.6 * kick_scale * kick_drive),
            roll_deg=amp * (3.8 * snare_scale * snare_drive + 1.2 * hihat_flutter),
            pitch_deg=amp * (5.2 * kick_scale * kick_drive - 1.5 * snare_scale * abs(snare_drive)),
            yaw_deg=amp * (3.5 * snare_scale * snare_drive + 1.0 * hihat_flutter),
            antenna_right_deg=amp * (11.0 * snare_scale * snare_drive + 6.5 * hihat_flutter),
            antenna_left_deg=amp * (-11.0 * snare_scale * snare_drive - 6.5 * hihat_flutter),
            body_yaw_deg=0.0,
        )

    def _pose_groove(self, f: AudioFeatures, amp: float, clock_weight: float, is_b_section: bool) -> TargetPose:
        """Pocket bounce: crisp downbeat nod with forward accent and counter-rotated sway."""
        drift_yaw, drift_roll, drift_pitch, drift_ant = self._organic_drift()
        sway = self._sway_angle(f, sway_freq=1.0)
        bounce = self._downbeat_rebound(f.beat_phase) * clock_weight
        theta = 2.0 * math.pi * f.beat_phase * (2.0 if is_b_section else 1.0)
        counter_sign = -1.0 if is_b_section else 1.0

        body_sin = math.sin(sway) * clock_weight
        yaw_sin = math.sin(sway - self._HEAD_YAW_LAG) * clock_weight * counter_sign
        roll_sin = math.sin(sway - self._ROLL_LAG) * clock_weight
        ant_trail = math.sin(sway - self._ANTENNA_LAG) * clock_weight

        return TargetPose(
            x_mm=amp * (2.2 * bounce),
            y_mm=amp * (1.8 * body_sin),
            z_mm=3.0 + amp * (-3.8 * bounce),
            roll_deg=amp * (5.5 * roll_sin + drift_roll),
            pitch_deg=amp * (7.5 * bounce + drift_pitch),
            yaw_deg=amp * (9.5 * yaw_sin + drift_yaw),
            antenna_right_deg=amp * (8.5 * math.sin(theta) * clock_weight + 4.0 * ant_trail + drift_ant),
            antenna_left_deg=amp * (8.5 * math.sin(theta) * clock_weight - 4.0 * ant_trail - 0.6 * drift_ant),
            body_yaw_deg=amp * (14.0 * body_sin + 0.5 * drift_yaw),
        )

    def _pose_sway(self, f: AudioFeatures, amp: float, clock_weight: float, is_b_section: bool) -> TargetPose:
        """Figure-8 pendulum: lateral 1x sway paired with 2x vertical arc and lagging head."""
        drift_yaw, drift_roll, drift_pitch, drift_ant = self._organic_drift()
        sway = self._sway_angle(f, sway_freq=1.0)
        fig8_dir = -1.0 if is_b_section else 1.0

        body_sin = math.sin(sway) * clock_weight
        yaw_sin = math.sin(sway - self._HEAD_YAW_LAG) * clock_weight
        roll_sin = math.sin(sway - self._ROLL_LAG) * clock_weight
        ant_sin = math.sin(sway - self._ANTENNA_LAG) * clock_weight
        fig8_z = -math.cos(2.0 * sway) * clock_weight

        return TargetPose(
            x_mm=amp * (1.6 * math.cos(sway) * clock_weight),
            y_mm=amp * (6.2 * body_sin * fig8_dir),
            z_mm=4.5 + amp * (3.2 * fig8_z),
            roll_deg=amp * (10.5 * roll_sin * fig8_dir + drift_roll),
            pitch_deg=amp * (3.5 * self._downbeat_rebound(f.beat_phase) * clock_weight + drift_pitch),
            yaw_deg=amp * (13.0 * yaw_sin * fig8_dir + drift_yaw),
            antenna_right_deg=amp * (11.0 * ant_sin + drift_ant),
            antenna_left_deg=amp * (-11.0 * ant_sin - 0.6 * drift_ant),
            body_yaw_deg=amp * (-18.0 * body_sin * fig8_dir + 0.4 * drift_yaw),
        )

    def _pose_buildup(self, f: AudioFeatures, amp: float, clock_weight: float) -> TargetPose:
        """Tension riser: lifts head and pitch while narrowing sway and ramping antenna shimmer."""
        drift_yaw, drift_roll, _, drift_ant = self._organic_drift()
        riser = max(0.0, min(1.0, 0.35 + 0.65 * f.phrase_progress + 0.25 * f.energy))
        sway = self._sway_angle(f, sway_freq=1.0)
        narrow = 1.0 - 0.55 * riser

        body_sin = math.sin(sway) * clock_weight * narrow
        yaw_sin = math.sin(sway - self._HEAD_YAW_LAG) * clock_weight * narrow
        roll_sin = math.sin(sway - self._ROLL_LAG) * clock_weight * narrow
        flutter = math.sin(4.0 * math.pi * f.beat_phase + self._time * 10.0) * riser

        return TargetPose(
            x_mm=amp * (-2.2 * riser),
            y_mm=amp * (2.0 * body_sin),
            z_mm=3.5 + amp * (6.5 * riser - 1.5 * f.beat_pulse * clock_weight),
            roll_deg=amp * (4.5 * roll_sin + 0.5 * drift_roll),
            pitch_deg=amp * (-7.5 * riser + 2.5 * f.beat_pulse * clock_weight),
            yaw_deg=amp * (6.5 * yaw_sin + 0.4 * drift_yaw),
            antenna_right_deg=12.0 * riser + amp * (10.0 * flutter + 0.5 * drift_ant),
            antenna_left_deg=12.0 * riser + amp * (-10.0 * flutter - 0.5 * drift_ant),
            body_yaw_deg=amp * (9.0 * body_sin),
        )

    def _pose_hype(self, f: AudioFeatures, amp: float, clock_weight: float, is_b_section: bool) -> TargetPose:
        """Drop punch: wide 2-beat body turns, deep downbeat/rebound bounce, bold accents."""
        drift_yaw, drift_roll, drift_pitch, drift_ant = self._organic_drift()
        sway = self._sway_angle(f, sway_freq=0.5)
        bounce = self._downbeat_rebound(f.beat_phase) * clock_weight
        theta = 2.0 * math.pi * f.beat_phase * (2.0 if is_b_section else 1.0)
        turn_sign = -1.0 if is_b_section else 1.0

        body_sin = math.sin(sway) * clock_weight * turn_sign
        yaw_sin = math.sin(sway - self._HEAD_YAW_LAG) * clock_weight * turn_sign
        roll_sin = math.sin(sway - self._ROLL_LAG) * clock_weight * turn_sign

        return TargetPose(
            x_mm=amp * (3.0 * bounce + 2.4 * self._drop_impulse),
            y_mm=amp * (5.5 * body_sin),
            z_mm=4.5 + amp * (-4.8 * bounce - 2.8 * self._drop_impulse),
            roll_deg=amp * (10.0 * roll_sin + drift_roll),
            pitch_deg=amp * (8.5 * bounce + 3.8 * self._drop_impulse + drift_pitch),
            yaw_deg=amp * (15.0 * yaw_sin + drift_yaw),
            antenna_right_deg=amp * (12.0 * math.sin(theta) * clock_weight + 9.0 * self._drop_impulse + drift_ant),
            antenna_left_deg=amp * (12.0 * math.sin(theta) * clock_weight + 9.0 * self._drop_impulse - 0.6 * drift_ant),
            body_yaw_deg=amp * (22.0 * body_sin + 0.5 * drift_yaw),
        )

    def _pose_float(self, f: AudioFeatures, amp: float) -> TargetPose:
        """Breakdown drift: weightless slow motion with gentle pad/vocal envelope response."""
        drift_yaw, drift_roll, drift_pitch, _ = self._organic_drift()
        slow_t = self._time * 0.9
        pad_lift = 0.5 * f.snare + 0.5 * f.hihat
        hat_shimmer = f.hihat * math.sin(self._time * 12.0)

        return TargetPose(
            x_mm=amp * (1.8 * math.sin(slow_t * 0.6) + 1.2 * pad_lift),
            y_mm=amp * (2.5 * math.sin(slow_t * 0.5)),
            z_mm=6.0 + 3.0 * amp * math.sin(slow_t) + 1.5 * amp * pad_lift,
            roll_deg=amp * (9.0 * math.sin(slow_t * 0.7) + 0.5 * drift_roll),
            pitch_deg=amp * (-5.0 + 4.0 * math.cos(slow_t * 0.55) - 2.0 * pad_lift + 0.5 * drift_pitch),
            yaw_deg=amp * (15.0 * math.sin(slow_t * 0.45) + 0.5 * drift_yaw),
            antenna_right_deg=26.0 + amp * (6.0 * math.sin(slow_t + 0.4) + 5.0 * pad_lift + 3.5 * hat_shimmer),
            antenna_left_deg=26.0 + amp * (6.0 * math.sin(slow_t - 0.4) + 5.0 * pad_lift - 3.5 * hat_shimmer),
            body_yaw_deg=10.0 * amp * math.sin(slow_t * 0.35),
        )

    @staticmethod
    def _slew_step(current: float, target: float, alpha: float, max_delta: float) -> float:
        delta = max(-max_delta, min(max_delta, alpha * (target - current)))
        return current + delta

    @classmethod
    def _asymmetric_step(
        cls,
        current: float,
        target: float,
        dt: float,
        attack_speed: float,
        release_speed: float,
        max_delta: float,
    ) -> float:
        """Faster tracking when moving away from neutral (attack), smoother on return (release)."""
        speed = attack_speed if abs(target) > abs(current) else release_speed
        alpha = 1.0 - math.exp(-speed * dt)
        return cls._slew_step(current, target, alpha, max_delta)

    def _smooth_toward(self, target: TargetPose, dt: float, profile: SmoothingProfile) -> TargetPose:
        sway_alpha = 1.0 - math.exp(-profile.sway_speed * dt)
        max_mm = 45.0 * dt
        max_head_deg = 110.0 * dt
        max_body_deg = 85.0 * dt
        max_ant_deg = 160.0 * dt
        c = self._current
        # Downward z_mm motion is the kick punch (fast attack); upward is rebound (smooth release)
        z_speed = profile.transient_attack if target.z_mm < c.z_mm else profile.transient_release
        z_alpha = 1.0 - math.exp(-z_speed * dt)
        self._current = TargetPose(
            x_mm=self._asymmetric_step(c.x_mm, target.x_mm, dt, profile.transient_attack, profile.transient_release, max_mm),
            y_mm=self._slew_step(c.y_mm, target.y_mm, sway_alpha, max_mm),
            z_mm=self._slew_step(c.z_mm, target.z_mm, z_alpha, max_mm),
            roll_deg=self._slew_step(c.roll_deg, target.roll_deg, sway_alpha, max_head_deg),
            pitch_deg=self._asymmetric_step(
                c.pitch_deg, target.pitch_deg, dt, profile.transient_attack, profile.transient_release, max_head_deg
            ),
            yaw_deg=self._slew_step(c.yaw_deg, target.yaw_deg, sway_alpha, max_head_deg),
            antenna_right_deg=self._asymmetric_step(
                c.antenna_right_deg,
                target.antenna_right_deg,
                dt,
                profile.transient_attack,
                profile.transient_release,
                max_ant_deg,
            ),
            antenna_left_deg=self._asymmetric_step(
                c.antenna_left_deg,
                target.antenna_left_deg,
                dt,
                profile.transient_attack,
                profile.transient_release,
                max_ant_deg,
            ),
            body_yaw_deg=self._slew_step(c.body_yaw_deg, target.body_yaw_deg, sway_alpha, max_body_deg),
        ).clamped()
        return self._current

"""Tests for procedural ChoreographyEngine."""

from reachy_dancer.audio_analyzer import AudioFeatures
from reachy_dancer.choreography import ChoreographyEngine, TargetPose
from reachy_dancer.config import DanceConfig


def test_returns_to_neutral_when_silent() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True)
    active = AudioFeatures(is_active=True, kick=0.9, snare=0.5, energy=0.8, beat_phase=0.0, beat_pulse=1.0, section="drop")

    pose = TargetPose()
    for _ in range(25):
        pose = engine.step(active, cfg, dt=0.02)
    assert abs(pose.pitch_deg) > 1.0 or abs(pose.antenna_right_deg) > 1.0

    silent = AudioFeatures(is_active=False, section="silent")
    for _ in range(100):
        pose = engine.step(silent, cfg, dt=0.02)
    assert abs(pose.pitch_deg) < 0.2
    assert abs(pose.roll_deg) < 0.2
    assert abs(pose.antenna_right_deg) < 0.2


def test_poses_stay_within_safe_limits() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, energy_scale=1.5, style_mode="hype")
    extreme = AudioFeatures(
        is_active=True,
        kick=1.0,
        snare=1.0,
        hihat=1.0,
        kick_onset=True,
        snare_onset=True,
        energy=1.0,
        beat_phase=0.0,
        beat_pulse=1.0,
        section="drop",
    )
    for idx in range(60):
        extreme.beat_phase = (idx * 0.05) % 1.0
        pose = engine.step(extreme, cfg, dt=0.02)
        assert -14.0 <= pose.roll_deg <= 14.0
        assert -14.0 <= pose.pitch_deg <= 14.0
        assert -24.0 <= pose.yaw_deg <= 24.0
        assert -45.0 <= pose.antenna_right_deg <= 45.0
        assert -30.0 <= pose.body_yaw_deg <= 30.0
        assert -2.0 <= pose.z_mm <= 14.0
        assert pose.z_mm >= (-2.0 + 0.25 * (abs(pose.pitch_deg) + abs(pose.roll_deg)) - 1e-6)


def test_auto_style_switches_with_section() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, style_mode="auto")

    engine.step(AudioFeatures(is_active=True, energy=0.15, section="quiet", beat_count=0), cfg, dt=0.02)
    assert engine.active_style == "float"

    # Rapid section change within 1 second should NOT immediately flip style
    for _ in range(25):
        engine.step(AudioFeatures(is_active=True, energy=0.9, section="drop", beat_count=2), cfg, dt=0.02)
    assert engine.active_style == "float"

    # After >= 4 seconds, style transitions to hype
    for _ in range(200):
        engine.step(AudioFeatures(is_active=True, energy=0.9, section="drop", beat_count=10), cfg, dt=0.02)
    assert engine.active_style == "hype"

    # Musical breakdown: active audio but no beat for >= 2.5s after holding >= 8 beats
    pose = TargetPose()
    for _ in range(220):
        pose = engine.step(
            AudioFeatures(is_active=True, energy=0.35, time_since_beat=2.6, section="breakdown", beat_count=18),
            cfg,
            dt=0.02,
        )
    assert engine.active_style == "float"
    assert pose.antenna_right_deg > 10.0
    assert pose.antenna_left_deg > 10.0

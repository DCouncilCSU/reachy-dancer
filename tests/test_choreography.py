"""Behavioral tests for expressive ChoreographyEngine."""

from reachy_dancer.audio_analyzer import AudioFeatures
from reachy_dancer.choreography import SMOOTHING_PROFILES, ChoreographyEngine, TargetPose
from reachy_dancer.config import DanceConfig


def _assert_safe_pose(pose: TargetPose) -> None:
    assert -8.0 <= pose.x_mm <= 8.0
    assert -8.0 <= pose.y_mm <= 8.0
    assert -14.0 <= pose.roll_deg <= 14.0
    assert -14.0 <= pose.pitch_deg <= 14.0
    assert -24.0 <= pose.yaw_deg <= 24.0
    assert -45.0 <= pose.antenna_right_deg <= 45.0
    assert -45.0 <= pose.antenna_left_deg <= 45.0
    assert -30.0 <= pose.body_yaw_deg <= 30.0
    assert -2.0 <= pose.z_mm <= 14.0
    assert pose.z_mm >= (-2.0 + 0.25 * (abs(pose.pitch_deg) + abs(pose.roll_deg)) - 1e-6)


def test_returns_smoothly_to_neutral_when_silent_or_paused() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True)
    active = AudioFeatures(is_active=True, kick=0.9, snare=0.5, energy=0.8, beat_pulse=1.0)

    pose = TargetPose()
    for _ in range(25):
        pose = engine.step(active, cfg, dt=0.02)
    assert abs(pose.pitch_deg) > 1.0 or abs(pose.antenna_right_deg) > 1.0

    silent = AudioFeatures(is_active=False)
    for _ in range(100):
        pose = engine.step(silent, cfg, dt=0.02)
    assert abs(pose.pitch_deg) < 0.2
    assert abs(pose.roll_deg) < 0.2
    assert abs(pose.antenna_right_deg) < 0.2


def test_transient_responses_kick_snare_and_hihat() -> None:
    cfg = DanceConfig(enabled=True, style_mode="groove")

    # Kick drives forward x_mm and downward pitch
    kick_engine = ChoreographyEngine()
    kick_feat = AudioFeatures(is_active=True, kick=1.0, kick_onset=True, energy=0.75, beat_pulse=1.0)
    kick_pose = TargetPose()
    for _ in range(15):
        kick_pose = kick_engine.step(kick_feat, cfg, dt=0.02)
    assert kick_pose.x_mm > 1.0
    assert kick_pose.pitch_deg > 2.0

    # Snare onsets alternate antenna direction
    snare_engine = ChoreographyEngine()
    hit1 = snare_engine.step(
        AudioFeatures(is_active=True, snare=0.9, snare_onset=True, energy=0.6),
        cfg,
        dt=0.02,
    )
    diff1 = hit1.antenna_right_deg - hit1.antenna_left_deg
    for _ in range(25):
        snare_engine.step(AudioFeatures(is_active=True, snare=0.0, energy=0.3), cfg, dt=0.02)
    hit2 = snare_engine.step(
        AudioFeatures(is_active=True, snare=0.9, snare_onset=True, energy=0.6),
        cfg,
        dt=0.02,
    )
    diff2 = hit2.antenna_right_deg - hit2.antenna_left_deg
    assert diff1 * diff2 < 0.0

    # Hi-hat activity adds antenna motion compared to quiet hi-hat
    quiet_hat = ChoreographyEngine()
    bright_hat = ChoreographyEngine()
    max_diff = 0.0
    for _ in range(30):
        p0 = quiet_hat.step(AudioFeatures(is_active=True, energy=0.4, hihat=0.0), cfg, dt=0.02)
        p1 = bright_hat.step(AudioFeatures(is_active=True, energy=0.4, hihat=1.0), cfg, dt=0.02)
        max_diff = max(max_diff, abs(p1.antenna_right_deg - p0.antenna_right_deg))
    assert max_diff > 1.5


def test_energy_scales_motion_and_moves_without_beat() -> None:
    cfg = DanceConfig(enabled=True, style_mode="groove")
    low_engine = ChoreographyEngine()
    high_engine = ChoreographyEngine()

    low_peak = 0.0
    high_peak = 0.0
    for _ in range(80):
        # No kick_onset, no beat_pulse — pure continuous energy response
        p_low = low_engine.step(AudioFeatures(is_active=True, energy=0.15), cfg, dt=0.02)
        p_high = high_engine.step(AudioFeatures(is_active=True, energy=0.95), cfg, dt=0.02)
        low_peak = max(low_peak, abs(p_low.body_yaw_deg))
        high_peak = max(high_peak, abs(p_high.body_yaw_deg))

    assert low_peak > 1.0
    assert high_peak > low_peak * 1.4


def test_styles_have_distinct_movement_character() -> None:
    feat = AudioFeatures(is_active=True, kick=0.6, snare=0.4, hihat=0.5, energy=0.65, beat_pulse=0.5)
    means: dict[str, tuple[float, float, float]] = {}

    for style in ("groove", "sway", "buildup", "hype", "float"):
        engine = ChoreographyEngine()
        cfg = DanceConfig(enabled=True, style_mode=style)
        poses = [engine.step(feat, cfg, dt=0.02) for _ in range(100)]
        mean_z = sum(p.z_mm for p in poses[40:]) / 60.0
        mean_ant = sum(0.5 * (p.antenna_right_deg + p.antenna_left_deg) for p in poses[40:]) / 60.0
        max_y = max(abs(p.y_mm) for p in poses[40:])
        means[style] = (mean_z, mean_ant, max_y)

    # Float lifts antennas noticeably higher than groove
    assert means["float"][1] > means["groove"][1] + 10.0
    # Buildup lifts head higher than groove
    assert means["buildup"][0] > means["groove"][0] + 1.5
    # Sway travels farther laterally in y_mm than groove
    assert means["sway"][2] > means["groove"][2] + 1.5


def test_auto_style_adapts_smoothly_to_energy_and_calm() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, style_mode="auto")

    # Calm / no recent hits -> float
    engine.step(AudioFeatures(is_active=True, energy=0.12, time_since_hit=3.0), cfg, dt=0.02)
    assert engine.active_style == "float"

    # Brief spike within 0.5s should not chatter immediately
    for _ in range(25):
        engine.step(AudioFeatures(is_active=True, energy=0.9, time_since_hit=0.0), cfg, dt=0.02)
    assert engine.active_style == "float"

    # Sustained high energy transitions to hype
    for _ in range(200):
        engine.step(AudioFeatures(is_active=True, energy=0.9, time_since_hit=0.0), cfg, dt=0.02)
    assert engine.active_style == "hype"

    # Dropping back to calm transitions to float with raised antennas
    pose = TargetPose()
    for _ in range(220):
        pose = engine.step(AudioFeatures(is_active=True, energy=0.15, time_since_hit=2.8), cfg, dt=0.02)
    assert engine.active_style == "float"
    assert pose.antenna_right_deg > 10.0
    assert pose.antenna_left_deg > 10.0


def test_all_styles_stay_bounded_without_excessive_step_jumps() -> None:
    dt = 0.02
    max_mm_step = 45.0 * dt + 1e-6
    max_head_step = 110.0 * dt + 1e-6
    max_body_step = 85.0 * dt + 1e-6
    max_ant_step = 160.0 * dt + 1e-6

    for style in ("auto", "groove", "sway", "buildup", "hype", "float"):
        engine = ChoreographyEngine()
        cfg = DanceConfig(enabled=True, energy_scale=1.5, style_mode=style)
        prev = TargetPose()
        for idx in range(150):
            feat = AudioFeatures(
                is_active=True,
                kick=1.0 if idx % 10 == 0 else 0.2,
                snare=1.0 if idx % 10 == 5 else 0.2,
                hihat=0.9,
                kick_onset=(idx % 10 == 0),
                snare_onset=(idx % 10 == 5),
                energy=0.95 if idx < 75 else 0.15,
                energy_delta=0.2 if idx < 75 else -0.2,
                bpm=150.0 if idx < 75 else 90.0,
                beat_pulse=1.0 if idx % 10 == 0 else 0.2,
                time_since_hit=0.0 if idx < 75 else 3.0,
            )
            pose = engine.step(feat, cfg, dt=dt)
            _assert_safe_pose(pose)

            assert abs(pose.x_mm - prev.x_mm) <= max_mm_step
            assert abs(pose.y_mm - prev.y_mm) <= max_mm_step
            assert abs(pose.roll_deg - prev.roll_deg) <= max_head_step
            assert abs(pose.pitch_deg - prev.pitch_deg) <= max_head_step
            assert abs(pose.yaw_deg - prev.yaw_deg) <= max_head_step
            assert abs(pose.body_yaw_deg - prev.body_yaw_deg) <= max_body_step
            assert abs(pose.antenna_right_deg - prev.antenna_right_deg) <= max_ant_step
            assert abs(pose.antenna_left_deg - prev.antenna_left_deg) <= max_ant_step
            prev = pose


def test_downward_z_kick_attack_is_faster_than_upward_release() -> None:
    profile = SMOOTHING_PROFILES["hype"]
    down_engine = ChoreographyEngine()
    down_engine._current = TargetPose(z_mm=6.0)
    down_pose = down_engine._smooth_toward(TargetPose(z_mm=2.0), dt=0.02, profile=profile)
    down_delta = abs(6.0 - down_pose.z_mm)

    up_engine = ChoreographyEngine()
    up_engine._current = TargetPose(z_mm=2.0)
    up_pose = up_engine._smooth_toward(TargetPose(z_mm=6.0), dt=0.02, profile=profile)
    up_delta = abs(up_pose.z_mm - 2.0)

    assert down_delta > up_delta

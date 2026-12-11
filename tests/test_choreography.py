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


def test_buildup_section_selects_buildup_and_rises_with_phrase() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, style_mode="auto")

    early = AudioFeatures(
        is_active=True,
        energy=0.55,
        bpm_confidence=0.9,
        beat_phase=0.25,
        beat_pulse=0.2,
        beat_count=4,
        phrase_progress=0.1,
        section="buildup",
    )
    for _ in range(30):
        early_pose = engine.step(early, cfg, dt=0.02)
    assert engine.active_style == "buildup"

    late = AudioFeatures(
        is_active=True,
        energy=0.75,
        bpm_confidence=0.9,
        beat_phase=0.25,
        beat_pulse=0.2,
        beat_count=28,
        phrase_progress=0.95,
        section="buildup",
    )
    for _ in range(40):
        late_pose = engine.step(late, cfg, dt=0.02)
    assert late_pose.z_mm > early_pose.z_mm
    assert late_pose.pitch_deg < early_pose.pitch_deg


def test_kick_uses_x_mm_and_hihat_drives_antennas() -> None:
    cfg = DanceConfig(enabled=True, style_mode="groove")

    kick_engine = ChoreographyEngine()
    kick_feat = AudioFeatures(
        is_active=True,
        kick=1.0,
        kick_onset=True,
        energy=0.8,
        bpm_confidence=0.9,
        beat_phase=0.0,
        beat_pulse=1.0,
        section="groove",
    )
    for _ in range(15):
        kick_pose = kick_engine.step(kick_feat, cfg, dt=0.02)
    assert kick_pose.x_mm > 1.0

    quiet_hat_engine = ChoreographyEngine()
    bright_hat_engine = ChoreographyEngine()
    max_diff = 0.0
    for idx in range(30):
        base = AudioFeatures(
            is_active=True,
            energy=0.4,
            hihat=0.0,
            bpm_confidence=0.8,
            beat_phase=(idx * 0.04) % 1.0,
            section="groove",
        )
        bright = AudioFeatures(
            is_active=True,
            energy=0.4,
            hihat=1.0,
            bpm_confidence=0.8,
            beat_phase=(idx * 0.04) % 1.0,
            section="groove",
        )
        p0 = quiet_hat_engine.step(base, cfg, dt=0.02)
        p1 = bright_hat_engine.step(bright, cfg, dt=0.02)
        max_diff = max(max_diff, abs(p1.antenna_right_deg - p0.antenna_right_deg))
    assert max_diff > 1.5


def test_bpm_confidence_scales_periodic_sway() -> None:
    cfg = DanceConfig(enabled=True, style_mode="sway")
    low_engine = ChoreographyEngine()
    high_engine = ChoreographyEngine()

    for idx in range(40):
        low_pose = low_engine.step(
            AudioFeatures(
                is_active=True,
                energy=0.5,
                bpm_confidence=0.0,
                beat_phase=0.5,
                beat_count=0,
                section="groove",
            ),
            cfg,
            dt=0.02,
        )
        high_pose = high_engine.step(
            AudioFeatures(
                is_active=True,
                energy=0.5,
                bpm_confidence=1.0,
                beat_phase=0.5,
                beat_count=0,
                section="groove",
            ),
            cfg,
            dt=0.02,
        )
    assert abs(high_pose.body_yaw_deg) > abs(low_pose.body_yaw_deg) * 1.5


def test_all_styles_stay_within_safe_limits_across_phrase() -> None:
    for style in ("groove", "sway", "buildup", "hype", "float"):
        engine = ChoreographyEngine()
        cfg = DanceConfig(enabled=True, energy_scale=1.5, style_mode=style)
        for beat in range(32):
            for step_idx in range(4):
                phase = step_idx * 0.25
                pose = engine.step(
                    AudioFeatures(
                        is_active=True,
                        kick=1.0 if step_idx == 0 else 0.2,
                        snare=1.0 if beat % 2 == 1 and step_idx == 0 else 0.2,
                        hihat=0.9,
                        kick_onset=(step_idx == 0),
                        snare_onset=(beat % 2 == 1 and step_idx == 0),
                        energy=0.95,
                        bpm=126.0,
                        bpm_confidence=0.95,
                        beat_phase=phase,
                        beat_pulse=1.0 if step_idx == 0 else 0.15,
                        beat_count=beat,
                        phrase_beat=beat,
                        phrase_progress=(beat + phase) / 32.0,
                        section="drop" if style == "hype" else style,
                    ),
                    cfg,
                    dt=0.02,
                )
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


def test_backbeat_snare_onsets_alternate_antenna_direction() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, style_mode="groove")

    # Beat 1 (odd backbeat) snare hit
    hit1 = engine.step(
        AudioFeatures(is_active=True, snare=0.9, snare_onset=True, energy=0.6, bpm_confidence=0.0, beat_count=1, section="groove"),
        cfg,
        dt=0.02,
    )
    diff1 = hit1.antenna_right_deg - hit1.antenna_left_deg

    # Decay between hits
    for _ in range(25):
        engine.step(
            AudioFeatures(is_active=True, snare=0.0, snare_onset=False, energy=0.3, bpm_confidence=0.0, beat_count=2, section="groove"),
            cfg,
            dt=0.02,
        )

    # Beat 3 (also odd backbeat) snare hit should flip to the opposite direction
    hit2 = engine.step(
        AudioFeatures(is_active=True, snare=0.9, snare_onset=True, energy=0.6, bpm_confidence=0.0, beat_count=3, section="groove"),
        cfg,
        dt=0.02,
    )
    diff2 = hit2.antenna_right_deg - hit2.antenna_left_deg
    assert diff1 * diff2 < 0.0


def test_buildup_transitions_promptly_to_hype_on_drop() -> None:
    engine = ChoreographyEngine()
    cfg = DanceConfig(enabled=True, style_mode="auto")

    # Enter buildup for 1.8 seconds (~4 beats)
    for idx in range(90):
        engine.step(
            AudioFeatures(
                is_active=True,
                energy=0.65,
                bpm_confidence=0.85,
                beat_count=idx // 20,
                phrase_progress=0.8,
                section="buildup",
            ),
            cfg,
            dt=0.02,
        )
    assert engine.active_style == "buildup"

    # Drop hits -> should switch promptly without waiting a full 4s dwell
    engine.step(
        AudioFeatures(
            is_active=True,
            kick=1.0,
            kick_onset=True,
            energy=0.95,
            bpm_confidence=0.85,
            beat_count=5,
            section="drop",
        ),
        cfg,
        dt=0.02,
    )
    assert engine.active_style == "hype"
    assert engine.state_dict()["drop_impulse"] > 0.9


def test_downward_z_kick_attack_is_faster_than_upward_release() -> None:
    from reachy_dancer.choreography import SMOOTHING_PROFILES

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



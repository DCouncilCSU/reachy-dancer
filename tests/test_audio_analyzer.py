"""Tests for multi-band AudioAnalyzer and PLL beat clock."""

import numpy as np
import pytest

from reachy_dancer.audio_analyzer import AudioAnalyzer


def _make_kick_track(sample_rate: int = 16000, bpm: float = 120.0, seconds: float = 6.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    signal = np.zeros_like(t)
    beat_period = 60.0 / bpm
    for beat_idx in range(int(seconds / beat_period)):
        start = int(beat_idx * beat_period * sample_rate)
        length = min(int(0.12 * sample_rate), len(signal) - start)
        if length <= 0:
            break
        local_t = np.arange(length, dtype=np.float32) / sample_rate
        # 75 Hz kick drum with exponential decay
        env = np.exp(-28.0 * local_t)
        signal[start : start + length] += 0.6 * env * np.sin(2.0 * np.pi * 75.0 * local_t)
    return signal


def test_noise_gate_blocks_quiet_hum() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    quiet = 0.002 * np.sin(2.0 * np.pi * 80.0 * np.arange(4096, dtype=np.float32) / 16000.0)
    features = analyzer.process_chunk(quiet, noise_gate=0.015)
    assert features.is_active is False
    assert features.section == "silent"


def test_detects_kick_band_and_120_bpm() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    track = _make_kick_track(sample_rate=16000, bpm=120.0, seconds=6.0)

    chunk_size = 512
    last = None
    for i in range(0, len(track), chunk_size):
        last = analyzer.process_chunk(track[i : i + chunk_size], sensitivity=1.2, noise_gate=0.01)

    assert last is not None
    assert last.is_active is True
    assert last.kick > last.hihat
    assert 114.0 <= last.bpm <= 130.0
    assert last.beat_count >= 8


def test_house_126_bpm_with_offbeat_hihats_locks_to_tempo() -> None:
    sample_rate = 16000
    seconds = 7.0
    bpm = 126.0
    beat_period = 60.0 / bpm
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    signal = _make_kick_track(sample_rate=sample_rate, bpm=bpm, seconds=seconds)

    rng = np.random.default_rng(42)
    # Add off-beat hi-hats (at +0.5 beat) and claps on beats 2 & 4
    for beat_idx in range(int(seconds / beat_period)):
        off_start = int((beat_idx + 0.5) * beat_period * sample_rate)
        hat_len = min(int(0.05 * sample_rate), len(signal) - off_start)
        if hat_len > 0:
            env = np.exp(-60.0 * np.arange(hat_len, dtype=np.float32) / sample_rate)
            noise = rng.standard_normal(hat_len).astype(np.float32)
            # High-frequency shimmer
            signal[off_start : off_start + hat_len] += 0.15 * env * np.diff(noise, prepend=0.0)

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    last = None
    max_kick = 0.0
    for i in range(0, len(signal), 512):
        last = analyzer.process_chunk(signal[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        max_kick = max(max_kick, last.kick)

    assert last is not None
    assert 122.0 <= last.bpm <= 130.0
    assert max_kick > 0.5


def test_sustained_bass_without_percussion_does_not_trigger_kick() -> None:
    sample_rate = 16000
    seconds = 3.5
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    # Continuous 80 Hz synth bass pad with no drum transients
    bass_pad = 0.35 * np.sin(2.0 * np.pi * 80.0 * t)

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    last = None
    onsets = 0
    for i in range(0, len(bass_pad), 512):
        last = analyzer.process_chunk(bass_pad[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        if i > sample_rate and last.kick_onset:
            onsets += 1

    assert last is not None
    assert last.is_active is True
    assert last.kick < 0.25
    assert onsets == 0
    assert last.section == "breakdown"


def test_locked_bpm_relaxes_eval_cadence_and_resists_brief_noise() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    # Lock onto a steady 124 BPM kick track for 6 seconds
    lock_track = _make_kick_track(sample_rate=sample_rate, bpm=124.0, seconds=6.0)
    last = None
    for i in range(0, len(lock_track), 512):
        last = analyzer.process_chunk(lock_track[i : i + 512], sensitivity=1.0, noise_gate=0.01)

    assert last is not None
    assert last.bpm_confidence >= 0.75
    locked_bpm = last.bpm
    assert 122.0 <= locked_bpm <= 126.0

    # Over the next 6 seconds of steady audio, relaxed 3s cadence should run <= 3 evals (vs 12 at 0.5s)
    evals_before = analyzer._tempo_eval_count
    steady_track = _make_kick_track(sample_rate=sample_rate, bpm=124.0, seconds=6.0)
    for i in range(0, len(steady_track), 512):
        last = analyzer.process_chunk(steady_track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    evals_during_lock = analyzer._tempo_eval_count - evals_before
    assert evals_during_lock <= 3
    assert last is not None
    assert abs(last.bpm - locked_bpm) < 0.8

    # A brief 1.5s off-tempo disturbance should not yank the locked BPM
    disturbance = _make_kick_track(sample_rate=sample_rate, bpm=136.0, seconds=1.5)
    for i in range(0, len(disturbance), 512):
        last = analyzer.process_chunk(disturbance[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert abs(last.bpm - locked_bpm) < 2.0


def test_locked_bpm_tracks_sustained_tempo_change() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    # Lock onto 120 BPM first
    first_track = _make_kick_track(sample_rate=sample_rate, bpm=120.0, seconds=7.0)
    last = None
    for i in range(0, len(first_track), 512):
        last = analyzer.process_chunk(first_track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert 118.0 <= last.bpm <= 122.5

    # Sustain a new 132 BPM track long enough for candidate confirmation and smooth drift
    second_track = _make_kick_track(sample_rate=sample_rate, bpm=132.0, seconds=18.0)
    for i in range(0, len(second_track), 512):
        last = analyzer.process_chunk(second_track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.bpm >= 127.0


def test_multihop_chunk_latches_onset_and_empty_chunk_clears_it() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    # Prime the analyzer with 0.5s of quiet noise so flux history is initialized
    silence = np.zeros(8000, dtype=np.float32)
    analyzer.process_chunk(silence, noise_gate=0.01)

    # Build a 1024-sample (4-hop) chunk with a strong kick in the first 256 samples only
    chunk = np.zeros(1024, dtype=np.float32)
    local_t = np.arange(512, dtype=np.float32) / sample_rate
    chunk[:512] = 0.7 * np.exp(-28.0 * local_t) * np.sin(2.0 * np.pi * 75.0 * local_t)

    feat = analyzer.process_chunk(chunk, sensitivity=1.0, noise_gate=0.01)
    assert feat.kick_onset is True

    # An empty chunk between mic reads must NOT re-emit the stale one-shot onset
    idle_feat = analyzer.process_chunk(np.zeros(0, dtype=np.float32), sensitivity=1.0, noise_gate=0.01)
    assert idle_feat.kick_onset is False
    assert idle_feat.snare_onset is False


def test_pll_backward_phase_pull_does_not_double_count_beats() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    analyzer._bpm = 120.0
    analyzer._beat_phase = 0.20
    analyzer._beat_count = 5

    # Late kick at phase ~0.23 pulls phase backward, which must NOT increment beat_count
    analyzer._advance_beat_clock(kick_onset=True, is_active=True)
    assert analyzer._beat_count == 5
    assert analyzer._beat_phase < 0.20

    # True forward wrap across 1.0 DOES increment beat_count
    analyzer._beat_phase = 0.99
    analyzer._advance_beat_clock(kick_onset=False, is_active=True)
    assert analyzer._beat_count == 6
    assert analyzer._beat_phase < 0.1


def test_snare_refractory_prevents_multiple_onsets_per_hit() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    rng = np.random.default_rng(7)

    # Feed 0.4s silence, then one 100ms snare-band burst (600 Hz + mid noise)
    lead = np.zeros(int(0.4 * sample_rate), dtype=np.float32)
    burst_len = int(0.10 * sample_rate)
    t = np.arange(burst_len, dtype=np.float32) / sample_rate
    burst = 0.6 * np.exp(-18.0 * t) * (np.sin(2.0 * np.pi * 600.0 * t) + 0.4 * rng.standard_normal(burst_len).astype(np.float32))
    tail = np.zeros(int(0.2 * sample_rate), dtype=np.float32)
    signal = np.concatenate((lead, burst, tail))

    snare_hits = 0
    for i in range(0, len(signal), 256):
        feat = analyzer.process_chunk(signal[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        if feat.snare_onset:
            snare_hits += 1
    assert snare_hits == 1


def test_latency_offset_shifts_phase_pulse_and_phrase_progress() -> None:
    import math

    analyzer = AudioAnalyzer(sample_rate=16000)
    track = _make_kick_track(sample_rate=16000, bpm=120.0, seconds=2.0)
    base = analyzer.process_chunk(track, sensitivity=1.0, noise_gate=0.01, latency_offset_ms=0.0)
    shifted = analyzer.process_chunk(np.zeros(0, dtype=np.float32), sensitivity=1.0, noise_gate=0.01, latency_offset_ms=100.0)

    expected_shift = (100.0 / 1000.0) * (base.bpm / 60.0)
    unwrapped = base.beat_phase + expected_shift
    expected_delta = math.floor(unwrapped)
    expected_phase = unwrapped - expected_delta
    expected_phrase_beat = (base.phrase_beat + expected_delta) % 32
    assert shifted.beat_phase == pytest.approx(expected_phase, abs=1e-5)
    assert shifted.phrase_beat == expected_phrase_beat
    assert shifted.phrase_progress == pytest.approx((expected_phrase_beat + shifted.beat_phase) / 32.0, abs=1e-5)

    # Specifically verify wrap-around across beat boundary does not step phrase_progress backward
    from dataclasses import replace

    near_wrap = replace(base, bpm=120.0, beat_phase=0.90, phrase_beat=7, phrase_progress=(7 + 0.90) / 32.0)
    wrapped = AudioAnalyzer._with_latency_offset(near_wrap, latency_offset_ms=100.0)
    assert wrapped.phrase_beat == 8
    assert wrapped.beat_phase == pytest.approx(0.10, abs=1e-5)
    assert wrapped.phrase_progress > near_wrap.phrase_progress


def test_48khz_sample_rate_switch_locks_to_126_bpm() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    analyzer.set_sample_rate(48000)
    assert analyzer.sample_rate == 48000
    assert analyzer.fft_size == 2048

    track = _make_kick_track(sample_rate=48000, bpm=126.0, seconds=7.0)
    last = None
    for i in range(0, len(track), 1024):
        last = analyzer.process_chunk(track[i : i + 1024], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert 122.0 <= last.bpm <= 130.0
    assert last.bpm_confidence >= 0.50


def test_silence_decays_bpm_confidence() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    track = _make_kick_track(sample_rate=sample_rate, bpm=124.0, seconds=6.0)
    last = None
    for i in range(0, len(track), 512):
        last = analyzer.process_chunk(track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    locked_conf = last.bpm_confidence
    assert locked_conf >= 0.70

    # 6 seconds of silence should decay confidence significantly
    silence = np.zeros(int(6.0 * sample_rate), dtype=np.float32)
    for i in range(0, len(silence), 512):
        last = analyzer.process_chunk(silence[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.is_active is False
    assert last.bpm_confidence < locked_conf * 0.5


def test_phrase_reanchors_after_silence_and_does_not_freewheel() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    # Play 5 seconds at 120 BPM (~10 beats) so phrase_beat advances well past 0
    intro = _make_kick_track(sample_rate=sample_rate, bpm=120.0, seconds=5.0)
    last = None
    for i in range(0, len(intro), 512):
        last = analyzer.process_chunk(intro[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.beat_count >= 7
    assert last.phrase_beat > 0

    # Feed 3 seconds of silence: beat_count and phrase_beat must stop advancing once inactive
    silence = np.zeros(int(3.0 * sample_rate), dtype=np.float32)
    for i in range(0, len(silence), 512):
        last = analyzer.process_chunk(silence[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.is_active is False
    beat_count_after_silence = last.beat_count
    phrase_after_silence = last.phrase_beat

    # Another 2 seconds of silence must not freewheel either counter
    more_silence = np.zeros(int(2.0 * sample_rate), dtype=np.float32)
    for i in range(0, len(more_silence), 512):
        last = analyzer.process_chunk(more_silence[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.beat_count == beat_count_after_silence
    assert last.phrase_beat == phrase_after_silence

    # First kick after silence must re-anchor phrase_beat to 0 while keeping beat_count monotonic
    drop_kick = _make_kick_track(sample_rate=sample_rate, bpm=120.0, seconds=0.6)
    anchored = False
    for i in range(0, len(drop_kick), 256):
        last = analyzer.process_chunk(drop_kick[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        if last.kick_onset:
            assert last.phrase_beat == 0
            assert last.beat_phase < 0.15
            assert last.beat_count >= beat_count_after_silence
            anchored = True
            break
    assert anchored


def test_snare_backbeat_parity_corrects_one_beat_offset() -> None:
    sample_rate = 16000
    bpm = 120.0
    seconds = 16.0
    beat_period = 60.0 / bpm
    rng = np.random.default_rng(123)

    # Kicks on every beat, strong snares on EVEN beats (0, 2, 4, ...) -> 1 beat off from 2 & 4
    signal = _make_kick_track(sample_rate=sample_rate, bpm=bpm, seconds=seconds)
    for beat_idx in range(int(seconds / beat_period)):
        if beat_idx % 2 == 0:
            start = int(beat_idx * beat_period * sample_rate)
            burst_len = min(int(0.08 * sample_rate), len(signal) - start)
            if burst_len > 0:
                t = np.arange(burst_len, dtype=np.float32) / sample_rate
                snare = 0.55 * np.exp(-22.0 * t) * (
                    np.sin(2.0 * np.pi * 650.0 * t) + 0.5 * rng.standard_normal(burst_len).astype(np.float32)
                )
                signal[start : start + burst_len] += snare

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    late_snare_bar_beats: list[int] = []
    for i in range(0, len(signal), 256):
        feat = analyzer.process_chunk(signal[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        # Inspect snare alignment in the second half after Layer 2 has converged
        if feat.timestamp >= 10.0 and feat.snare_onset:
            nearest = (feat.phrase_beat + (1 if feat.beat_phase > 0.5 else 0)) % 4
            late_snare_bar_beats.append(nearest)

    assert len(late_snare_bar_beats) >= 4
    odd_hits = sum(1 for b in late_snare_bar_beats if b in (1, 3))
    assert odd_hits >= len(late_snare_bar_beats) - 1


def test_32_beat_novelty_self_corrects_mid_song_offset() -> None:
    sample_rate = 16000
    bpm = 124.0
    beat_period = 60.0 / bpm
    total_beats = 128  # 4 full 32-beat phrases
    seconds = total_beats * beat_period
    rng = np.random.default_rng(99)

    signal = np.zeros(int(sample_rate * seconds), dtype=np.float32)
    # Start listening mid-song at musical beat 12 (so musical beat 0 lands at beat_idx 20, 52, 84, 116)
    start_musical_beat = 12
    for beat_idx in range(total_beats):
        musical_beat = (start_musical_beat + beat_idx) % 32
        start = int(beat_idx * beat_period * sample_rate)
        beat_samples = min(int(beat_period * sample_rate), len(signal) - start)
        if beat_samples <= 0:
            break
        t = np.arange(beat_samples, dtype=np.float32) / sample_rate

        # Quieter turnaround on beats 28-31, fuller energy on beats 0-27
        kick_gain = 0.35 if musical_beat >= 28 else 0.65
        kick_len = min(int(0.12 * sample_rate), beat_samples)
        signal[start : start + kick_len] += (
            kick_gain * np.exp(-28.0 * t[:kick_len]) * np.sin(2.0 * np.pi * 75.0 * t[:kick_len])
        )

        # Backbeat snare on musical beats 1, 3, 5, ...
        if musical_beat % 2 == 1:
            snare_len = min(int(0.07 * sample_rate), beat_samples)
            signal[start : start + snare_len] += 0.30 * np.exp(-25.0 * t[:snare_len]) * np.sin(
                2.0 * np.pi * 600.0 * t[:snare_len]
            )

        # Strong phrase-start signature on musical beat 0: crash cymbal + bright chord stab
        if musical_beat == 0:
            crash_len = min(int(0.28 * sample_rate), beat_samples)
            noise = rng.standard_normal(crash_len).astype(np.float32)
            hi_noise = np.diff(noise, prepend=0.0)
            crash = 0.45 * np.exp(-8.0 * t[:crash_len]) * hi_noise
            stab = 0.35 * np.exp(-10.0 * t[:crash_len]) * np.sin(2.0 * np.pi * 1400.0 * t[:crash_len])
            signal[start : start + crash_len] += crash + stab

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    final_musical_zero_phrase_beat: int | None = None
    for i in range(0, len(signal), 256):
        feat = analyzer.process_chunk(signal[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        # Check where musical beat 0 lands on the final phrase (beat_idx == 116)
        target_time = 116 * beat_period + 0.08
        if abs(feat.timestamp - target_time) < 0.02:
            final_musical_zero_phrase_beat = feat.phrase_beat

    assert final_musical_zero_phrase_beat is not None
    assert final_musical_zero_phrase_beat in (0, 31, 1)


def test_manual_snap_phrase_downbeat_preserves_monotonic_beat_count() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    track = _make_kick_track(sample_rate=16000, bpm=120.0, seconds=4.0)
    last = None
    for i in range(0, len(track), 512):
        last = analyzer.process_chunk(track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    prev_beat_count = last.beat_count
    assert prev_beat_count >= 5
    assert last.phrase_beat > 0

    analyzer.snap_phrase_downbeat()
    snapped = analyzer.process_chunk(np.zeros(0, dtype=np.float32), sensitivity=1.0, noise_gate=0.01)
    assert snapped.phrase_beat == 0
    assert snapped.beat_phase == 0.0
    assert snapped.phrase_progress == 0.0
    assert snapped.beat_count == prev_beat_count




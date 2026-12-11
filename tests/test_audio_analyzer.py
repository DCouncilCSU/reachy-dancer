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
    analyzer = AudioAnalyzer(sample_rate=16000)
    track = _make_kick_track(sample_rate=16000, bpm=120.0, seconds=2.0)
    base = analyzer.process_chunk(track, sensitivity=1.0, noise_gate=0.01, latency_offset_ms=0.0)
    shifted = analyzer.process_chunk(np.zeros(0, dtype=np.float32), sensitivity=1.0, noise_gate=0.01, latency_offset_ms=100.0)

    expected_shift = (100.0 / 1000.0) * (base.bpm / 60.0)
    assert shifted.beat_phase == pytest.approx((base.beat_phase + expected_shift) % 1.0, abs=1e-5)
    assert shifted.phrase_progress == pytest.approx(((base.beat_count % 32) + shifted.beat_phase) / 32.0, abs=1e-5)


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



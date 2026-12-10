"""Tests for multi-band AudioAnalyzer and PLL beat clock."""

import numpy as np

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

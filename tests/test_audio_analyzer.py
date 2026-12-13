"""Behavioral tests for lightweight AudioAnalyzer."""

import numpy as np

from reachy_dancer.audio_analyzer import AudioAnalyzer, MAX_BPM, MIN_BPM


def _make_kick_track(sample_rate: int = 16000, bpm: float = 120.0, seconds: float = 4.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    signal = np.zeros_like(t)
    beat_period = 60.0 / bpm
    for beat_idx in range(int(seconds / beat_period)):
        start = int(beat_idx * beat_period * sample_rate)
        length = min(int(0.12 * sample_rate), len(signal) - start)
        if length <= 0:
            break
        local_t = np.arange(length, dtype=np.float32) / sample_rate
        env = np.exp(-28.0 * local_t)
        signal[start : start + length] += 0.6 * env * np.sin(2.0 * np.pi * 75.0 * local_t)
    return signal


def test_silence_and_quiet_hum_blocked_by_noise_gate() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    quiet = 0.002 * np.sin(2.0 * np.pi * 80.0 * np.arange(4096, dtype=np.float32) / 16000.0)
    features = analyzer.process_chunk(quiet, noise_gate=0.015)
    assert features.is_active is False
    assert features.beat_pulse == 0.0
    assert features.energy < 0.05


def test_steady_rhythmic_input_produces_onsets_pulse_and_bounded_bpm() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    track = _make_kick_track(sample_rate=16000, bpm=126.0, seconds=5.0)

    kick_onsets = 0
    max_pulse = 0.0
    last = None
    for i in range(0, len(track), 512):
        last = analyzer.process_chunk(track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        if last.kick_onset:
            kick_onsets += 1
        max_pulse = max(max_pulse, last.beat_pulse)

    assert last is not None
    assert last.is_active is True
    assert kick_onsets >= 6
    assert max_pulse > 0.9
    assert MIN_BPM <= last.bpm <= MAX_BPM
    assert last.kick > last.hihat


def test_noisy_non_rhythmic_input_stays_bounded_and_smooth() -> None:
    sample_rate = 16000
    rng = np.random.default_rng(7)
    noise = 0.12 * rng.standard_normal(int(3.0 * sample_rate)).astype(np.float32)

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    energies: list[float] = []
    bpms: list[float] = []
    for i in range(0, len(noise), 512):
        feat = analyzer.process_chunk(noise[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        assert 0.0 <= feat.energy <= 1.0
        assert 0.0 <= feat.kick <= 1.0
        assert 0.0 <= feat.snare <= 1.0
        assert 0.0 <= feat.hihat <= 1.0
        assert MIN_BPM <= feat.bpm <= MAX_BPM
        energies.append(feat.energy)
        bpms.append(feat.bpm)

    assert max(energies) > 0.1
    assert max(abs(b - a) for a, b in zip(energies, energies[1:])) < 0.35
    assert max(abs(b - a) for a, b in zip(bpms, bpms[1:])) < 12.0


def test_sustained_bass_without_percussion_does_not_trigger_kick() -> None:
    sample_rate = 16000
    t = np.arange(int(3.0 * sample_rate), dtype=np.float32) / sample_rate
    bass_pad = 0.35 * np.sin(2.0 * np.pi * 80.0 * t)

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    onsets = 0
    last = None
    for i in range(0, len(bass_pad), 512):
        last = analyzer.process_chunk(bass_pad[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        if i > sample_rate and last.kick_onset:
            onsets += 1

    assert last is not None
    assert last.is_active is True
    assert last.kick < 0.25
    assert onsets == 0


def test_unclear_irregular_hits_still_drive_energy_and_pulse() -> None:
    sample_rate = 16000
    rng = np.random.default_rng(19)
    signal = np.zeros(int(4.0 * sample_rate), dtype=np.float32)

    # Irregular mid/high hits with no steady 4-on-the-floor kick
    for hit_time in (0.3, 1.05, 1.6, 2.75, 3.2):
        start = int(hit_time * sample_rate)
        length = min(int(0.09 * sample_rate), len(signal) - start)
        t = np.arange(length, dtype=np.float32) / sample_rate
        burst = 0.55 * np.exp(-20.0 * t) * (
            np.sin(2.0 * np.pi * 700.0 * t) + 0.4 * rng.standard_normal(length).astype(np.float32)
        )
        signal[start : start + length] += burst

    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    snare_hits = 0
    max_pulse = 0.0
    max_energy = 0.0
    for i in range(0, len(signal), 256):
        feat = analyzer.process_chunk(signal[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        if feat.snare_onset:
            snare_hits += 1
        max_pulse = max(max_pulse, feat.beat_pulse)
        max_energy = max(max_energy, feat.energy)

    assert snare_hits >= 3
    assert max_pulse >= 0.6
    assert max_energy > 0.15


def test_envelopes_decay_naturally_into_silence() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    track = _make_kick_track(sample_rate=sample_rate, bpm=120.0, seconds=2.0)
    peak_energy = 0.0
    last = None
    for i in range(0, len(track), 512):
        last = analyzer.process_chunk(track[i : i + 512], sensitivity=1.0, noise_gate=0.01)
        peak_energy = max(peak_energy, last.energy)
    assert last is not None
    assert last.is_active is True
    assert peak_energy > 0.15

    silence = np.zeros(int(2.0 * sample_rate), dtype=np.float32)
    for i in range(0, len(silence), 512):
        last = analyzer.process_chunk(silence[i : i + 512], sensitivity=1.0, noise_gate=0.01)
    assert last is not None
    assert last.is_active is False
    assert last.energy < 0.02
    assert last.beat_pulse == 0.0


def test_multihop_chunk_latches_onset_and_empty_chunk_clears_it() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)

    analyzer.process_chunk(np.zeros(8000, dtype=np.float32), noise_gate=0.01)

    chunk = np.zeros(1024, dtype=np.float32)
    local_t = np.arange(512, dtype=np.float32) / sample_rate
    chunk[:512] = 0.7 * np.exp(-28.0 * local_t) * np.sin(2.0 * np.pi * 75.0 * local_t)

    feat = analyzer.process_chunk(chunk, sensitivity=1.0, noise_gate=0.01)
    assert feat.kick_onset is True

    idle_feat = analyzer.process_chunk(np.zeros(0, dtype=np.float32), sensitivity=1.0, noise_gate=0.01)
    assert idle_feat.kick_onset is False
    assert idle_feat.snare_onset is False


def test_snare_refractory_prevents_multiple_onsets_per_hit() -> None:
    sample_rate = 16000
    analyzer = AudioAnalyzer(sample_rate=sample_rate)
    rng = np.random.default_rng(7)

    lead = np.zeros(int(0.4 * sample_rate), dtype=np.float32)
    burst_len = int(0.10 * sample_rate)
    t = np.arange(burst_len, dtype=np.float32) / sample_rate
    burst = 0.6 * np.exp(-18.0 * t) * (
        np.sin(2.0 * np.pi * 600.0 * t) + 0.4 * rng.standard_normal(burst_len).astype(np.float32)
    )
    tail = np.zeros(int(0.2 * sample_rate), dtype=np.float32)
    signal = np.concatenate((lead, burst, tail))

    snare_hits = 0
    for i in range(0, len(signal), 256):
        feat = analyzer.process_chunk(signal[i : i + 256], sensitivity=1.0, noise_gate=0.01)
        if feat.snare_onset:
            snare_hits += 1
    assert snare_hits == 1


def test_48khz_sample_rate_switch_handles_rhythmic_input() -> None:
    analyzer = AudioAnalyzer(sample_rate=16000)
    analyzer.set_sample_rate(48000)
    assert analyzer.sample_rate == 48000
    assert analyzer.fft_size == 2048

    track = _make_kick_track(sample_rate=48000, bpm=124.0, seconds=4.0)
    onsets = 0
    last = None
    for i in range(0, len(track), 1024):
        last = analyzer.process_chunk(track[i : i + 1024], sensitivity=1.0, noise_gate=0.01)
        if last.kick_onset:
            onsets += 1
    assert last is not None
    assert onsets >= 5
    assert MIN_BPM <= last.bpm <= MAX_BPM

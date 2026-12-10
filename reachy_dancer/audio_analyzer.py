"""Real-time multi-band audio analyzer and phase-locked beat clock (pure NumPy)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioFeatures:
    """Snapshot of musical features extracted from live microphone audio."""

    timestamp: float = 0.0
    rms: float = 0.0
    is_active: bool = False
    kick: float = 0.0
    snare: float = 0.0
    hihat: float = 0.0
    kick_onset: bool = False
    snare_onset: bool = False
    energy: float = 0.0
    bpm: float = 120.0
    bpm_confidence: float = 0.0
    beat_phase: float = 0.0
    beat_pulse: float = 0.0
    beat_count: int = 0
    time_since_beat: float = 0.0
    phrase_progress: float = 0.0
    section: str = "silent"


class AudioAnalyzer:
    """Computes 3-band spectral flux, BPM, PLL beat phase, and musical sections."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        # ~64ms FFT window, power of 2
        self.fft_size = 2048 if self.sample_rate >= 32000 else 1024
        self.hop_size = self.fft_size // 4

        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)

        self._kick_mask = (self._freqs >= 40.0) & (self._freqs <= 130.0)
        self._snare_mask = (self._freqs >= 150.0) & (self._freqs <= 2000.0)
        self._hihat_mask = (self._freqs >= 4000.0) & (
            self._freqs <= min(12000.0, self.sample_rate * 0.48)
        )

        self._ring = np.zeros(self.fft_size, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

        self._prev_mag = np.zeros(len(self._freqs), dtype=np.float32)
        self._kick_env = 0.0
        self._snare_env = 0.0
        self._hihat_env = 0.0
        self._kick_baseline = 0.0
        self._kick_peak = 0.6
        self._snare_peak = 0.3
        self._hihat_peak = 0.2
        self._fast_energy = 0.0
        self._slow_energy = 0.0

        # ~4.5 seconds of onset flux history for tempo estimation
        self._hop_dt = self.hop_size / float(self.sample_rate)
        history_len = max(64, int(4.5 / self._hop_dt))
        self._onset_history: deque[float] = deque([0.0] * history_len, maxlen=history_len)
        self._kick_flux_history: deque[float] = deque([0.0] * 32, maxlen=32)
        self._snare_flux_history: deque[float] = deque([0.0] * 32, maxlen=32)

        self._bpm = 124.0
        self._bpm_confidence = 0.0
        self._beat_phase = 0.0
        self._beat_count = 0
        self._last_tempo_eval = 0.0
        self._sim_time = 0.0
        self._last_onset_time = -10.0
        self._last_active_time = -10.0

        self._last_features = AudioFeatures()

    def set_sample_rate(self, sample_rate: int) -> None:
        """Reinitialize FFT bins if the audio stream sample rate changes."""
        if sample_rate != self.sample_rate and sample_rate >= 8000:
            self.__init__(sample_rate=sample_rate)

    def process_chunk(
        self,
        samples: np.ndarray,
        sensitivity: float = 1.0,
        noise_gate: float = 0.015,
        latency_offset_ms: float = 0.0,
    ) -> AudioFeatures:
        """Ingest a 1D float32 audio chunk and return the latest AudioFeatures."""
        if samples.size == 0:
            return self._with_latency_offset(self._last_features, latency_offset_ms)

        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        # DC removal
        mono = mono - float(np.mean(mono))

        self._pending = np.concatenate((self._pending, mono))
        while self._pending.size >= self.hop_size:
            hop = self._pending[: self.hop_size]
            self._pending = self._pending[self.hop_size :]
            self._ring = np.roll(self._ring, -self.hop_size)
            self._ring[-self.hop_size :] = hop
            self._analyze_frame(sensitivity=sensitivity, noise_gate=noise_gate)

        return self._with_latency_offset(self._last_features, latency_offset_ms)

    def _analyze_frame(self, sensitivity: float, noise_gate: float) -> None:
        self._sim_time += self._hop_dt
        rms = float(np.sqrt(np.mean(self._ring * self._ring) + 1e-12))

        windowed = self._ring * self._window
        mag = np.abs(np.fft.rfft(windowed)).astype(np.float32)

        # Positive half-wave rectified spectral flux
        diff = np.maximum(0.0, mag - self._prev_mag)
        self._prev_mag = mag

        kick_raw = float(np.mean(mag[self._kick_mask])) if np.any(self._kick_mask) else 0.0
        snare_raw = float(np.mean(mag[self._snare_mask])) if np.any(self._snare_mask) else 0.0
        hihat_raw = float(np.mean(mag[self._hihat_mask])) if np.any(self._hihat_mask) else 0.0

        kick_flux = float(np.mean(diff[self._kick_mask])) if np.any(self._kick_mask) else 0.0
        snare_flux = float(np.mean(diff[self._snare_mask])) if np.any(self._snare_mask) else 0.0

        raw_active = rms >= noise_gate
        if raw_active:
            self._last_active_time = self._sim_time
        # Hold activity for 0.8s across brief gaps between sparse drum hits
        is_active = raw_active or (self._sim_time - self._last_active_time) <= 0.8

        # Separate percussive kick transients from sustained bass pads/hum:
        # sustained notes raise _kick_baseline, while kick drums spike above it.
        self._kick_baseline = 0.94 * self._kick_baseline + 0.06 * kick_raw
        kick_transient = max(0.0, kick_raw - self._kick_baseline) + 2.0 * kick_flux

        # Per-band adaptive peak tracking (AGC) with minimum floors to avoid amplifying noise
        if raw_active:
            self._kick_peak = max(kick_transient, self._kick_peak * 0.994, 0.5)
            self._snare_peak = max(snare_raw, self._snare_peak * 0.994, 0.25)
            self._hihat_peak = max(hihat_raw, self._hihat_peak * 0.994, 0.15)

        kick_norm = min(1.0, (kick_transient / self._kick_peak) * sensitivity)
        snare_norm = min(1.0, (snare_raw / self._snare_peak) * sensitivity)
        hihat_norm = min(1.0, (hihat_raw / self._hihat_peak) * sensitivity)

        if not raw_active:
            kick_norm *= 0.1
            snare_norm *= 0.1
            hihat_norm *= 0.1
            kick_flux = 0.0
            snare_flux = 0.0

        # Asymmetric attack/release envelopes
        self._kick_env = self._smooth_env(self._kick_env, kick_norm, attack=0.72, release=0.14)
        self._snare_env = self._smooth_env(self._snare_env, snare_norm, attack=0.7, release=0.18)
        self._hihat_env = self._smooth_env(self._hihat_env, hihat_norm, attack=0.75, release=0.22)

        # Weight kick flux heavily for 4-on-the-floor house beat tracking
        total_flux = kick_flux * 2.0 + snare_flux * 0.5
        self._onset_history.append(total_flux)
        self._kick_flux_history.append(kick_flux)
        self._snare_flux_history.append(snare_flux)

        kick_onset = False
        snare_onset = False
        if is_active:
            kick_thresh = float(np.mean(self._kick_flux_history) + 1.15 * np.std(self._kick_flux_history))
            snare_thresh = float(np.mean(self._snare_flux_history) + 1.45 * np.std(self._snare_flux_history))
            # Require a real percussive jump above the sustained bass baseline
            if (
                kick_flux > max(0.05, kick_thresh)
                and kick_raw > 1.2 * self._kick_baseline
                and (self._sim_time - self._last_onset_time) > 0.28
            ):
                kick_onset = True
                self._last_onset_time = self._sim_time
            if snare_flux > max(0.04, snare_thresh):
                snare_onset = True

        # Update tempo estimate every ~0.5s when active
        if is_active and (self._sim_time - self._last_tempo_eval) >= 0.5:
            self._estimate_tempo()
            self._last_tempo_eval = self._sim_time

        # Advance PLL beat clock
        prev_phase = self._beat_phase
        phase_inc = (self._bpm / 60.0) * self._hop_dt
        self._beat_phase = (self._beat_phase + phase_inc) % 1.0

        if kick_onset and is_active:
            # Phase error relative to nearest beat (0.0), wrapped to [-0.5, 0.5]
            err = self._beat_phase
            if err > 0.5:
                err -= 1.0
            # Pull phase toward 0.0 on 4-on-the-floor kicks
            self._beat_phase = (self._beat_phase - 0.32 * err) % 1.0

        if self._beat_phase < prev_phase:
            self._beat_count += 1

        # Beat pulse: sharp 1.0 at beat_phase == 0 decaying quickly
        beat_pulse = math.exp(-5.5 * self._beat_phase) if is_active else 0.0

        instant_energy = min(1.0, 0.5 * self._kick_env + 0.35 * self._snare_env + 0.15 * self._hihat_env)
        self._fast_energy = 0.85 * self._fast_energy + 0.15 * instant_energy
        self._slow_energy = 0.992 * self._slow_energy + 0.008 * instant_energy

        time_since_beat = max(0.0, self._sim_time - self._last_onset_time)
        section = self._classify_section(is_active, self._fast_energy, self._slow_energy, time_since_beat)
        phrase_progress = ((self._beat_count % 32) + self._beat_phase) / 32.0

        self._last_features = AudioFeatures(
            timestamp=self._sim_time,
            rms=rms,
            is_active=is_active,
            kick=self._kick_env,
            snare=self._snare_env,
            hihat=self._hihat_env,
            kick_onset=kick_onset,
            snare_onset=snare_onset,
            energy=self._fast_energy,
            bpm=self._bpm,
            bpm_confidence=self._bpm_confidence,
            beat_phase=self._beat_phase,
            beat_pulse=beat_pulse,
            beat_count=self._beat_count,
            time_since_beat=time_since_beat,
            phrase_progress=phrase_progress,
            section=section,
        )

    def _estimate_tempo(self) -> None:
        flux = np.asarray(self._onset_history, dtype=np.float32)
        if float(np.max(flux)) <= 1e-4:
            return

        flux = flux - float(np.mean(flux))
        flux = np.maximum(0.0, flux)
        if float(np.sum(flux)) <= 1e-4:
            return

        # Autocorrelation focused on house-music tempo window (112..138 BPM)
        min_lag = max(1, int((60.0 / 138.0) / self._hop_dt))
        max_lag = min(len(flux) // 3, int((60.0 / 112.0) / self._hop_dt))
        if max_lag <= min_lag:
            return

        best_score = -1.0
        best_bpm = self._bpm
        scores = []
        for lag in range(min_lag, max_lag + 1):
            # Combine 1-beat and 2-beat harmonic correlation for steady 4-on-the-floor lock
            corr_1 = float(np.dot(flux[:-lag], flux[lag:]))
            corr_2 = float(np.dot(flux[: -2 * lag], flux[2 * lag :]))
            corr = 0.7 * corr_1 + 0.3 * corr_2
            bpm = 60.0 / (lag * self._hop_dt)
            # Prior centered at 125 BPM (120-130 BPM house sweet spot)
            prior = math.exp(-0.5 * ((bpm - 125.0) / 8.0) ** 2)
            score = corr * (0.7 + 0.3 * prior)
            scores.append(score)
            if score > best_score:
                best_score = score
                best_bpm = bpm

        mean_score = float(np.mean(scores)) + 1e-9
        confidence = max(0.0, min(1.0, (best_score / mean_score - 1.0) / 2.5))
        if confidence > 0.15:
            self._bpm = 0.7 * self._bpm + 0.3 * best_bpm
            self._bpm_confidence = confidence

    @staticmethod
    def _smooth_env(current: float, target: float, attack: float, release: float) -> float:
        alpha = attack if target > current else release
        return current + alpha * (target - current)

    @staticmethod
    def _classify_section(is_active: bool, fast_e: float, slow_e: float, time_since_beat: float) -> str:
        if not is_active or fast_e < 0.05:
            return "silent"
        ratio = fast_e / max(0.08, slow_e)
        if time_since_beat >= 2.5:
            return "breakdown"
        if fast_e < 0.18:
            return "quiet"
        if fast_e > 0.68 and ratio > 1.25:
            return "drop"
        if ratio > 1.18:
            return "buildup"
        return "groove"

    @staticmethod
    def _with_latency_offset(features: AudioFeatures, latency_offset_ms: float) -> AudioFeatures:
        if abs(latency_offset_ms) < 1e-3 or not features.is_active:
            return features
        phase_shift = (latency_offset_ms / 1000.0) * (features.bpm / 60.0)
        shifted_phase = (features.beat_phase + phase_shift) % 1.0
        shifted_pulse = math.exp(-5.5 * shifted_phase)
        return AudioFeatures(
            timestamp=features.timestamp,
            rms=features.rms,
            is_active=features.is_active,
            kick=features.kick,
            snare=features.snare,
            hihat=features.hihat,
            kick_onset=features.kick_onset,
            snare_onset=features.snare_onset,
            energy=features.energy,
            bpm=features.bpm,
            bpm_confidence=features.bpm_confidence,
            beat_phase=shifted_phase,
            beat_pulse=shifted_pulse,
            beat_count=features.beat_count,
            time_since_beat=features.time_since_beat,
            phrase_progress=features.phrase_progress,
            section=features.section,
        )

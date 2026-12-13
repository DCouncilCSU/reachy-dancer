"""Lightweight real-time multi-band audio analyzer for expressive dance motion (pure NumPy).

Pipeline per FFT hop (~16 ms at 16 kHz):
1. Band extraction: 3-band magnitude & positive spectral flux (kick, snare, hi-hat).
2. Activity gating: raw RMS gates flux immediately; ``is_active`` holds briefly across gaps.
3. Adaptive envelopes: kick subtracts a slow sustained-bass baseline so pads/hum do not
   trigger false hits; per-band AGC normalizes levels smoothly.
4. Onset detection: adaptive mean + k*std flux thresholds with refractory windows;
   multi-hop chunks latch onsets across all hops and empty chunks clear them.
5. Expressive pulse & approximate pace: decaying transient ``beat_pulse``, fast/slow
   ``energy`` and ``energy_delta``, and a heavily smoothed, bounded inter-onset ``bpm``
   estimate (no lock states, no bar counting, no phrase tracking).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

# Bounded approximate pace range (for gentle oscillator pacing only)
DEFAULT_BPM = 120.0
MIN_BPM = 80.0
MAX_BPM = 160.0

# Activity & onset timing constants (seconds)
ACTIVITY_HOLD_SEC = 0.8
KICK_REFRACTORY_SEC = 0.25
SNARE_REFRACTORY_SEC = 0.16
FLUX_STATS_WINDOW_SEC = 0.512  # ~32 hops at 16 kHz / 256-sample hop


@dataclass
class AudioFeatures:
    """Snapshot of expressive audio signals extracted from live microphone audio."""

    timestamp: float = 0.0
    rms: float = 0.0
    is_active: bool = False
    kick: float = 0.0
    snare: float = 0.0
    hihat: float = 0.0
    kick_onset: bool = False
    snare_onset: bool = False
    energy: float = 0.0
    energy_delta: float = 0.0
    bpm: float = DEFAULT_BPM
    beat_pulse: float = 0.0
    time_since_hit: float = 0.0


class AudioAnalyzer:
    """Extracts 3-band envelopes, transient onsets, energy trend, and approximate pace."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._reset(sample_rate)

    def _reset(self, sample_rate: int) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.fft_size = 2048 if self.sample_rate >= 32000 else 1024
        self.hop_size = self.fft_size // 4
        self._hop_dt = self.hop_size / float(self.sample_rate)

        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)

        self._kick_mask = (self._freqs >= 40.0) & (self._freqs <= 130.0)
        self._snare_mask = (self._freqs >= 150.0) & (self._freqs <= 2000.0)
        self._hihat_mask = (self._freqs >= 4000.0) & (
            self._freqs <= min(12000.0, self.sample_rate * 0.48)
        )

        # Sample-rate-invariant smoothing coefficients (calibrated to 16 ms hops)
        self._kick_baseline_alpha = self._rate_alpha(0.06, ref_dt=0.016)
        self._agc_decay = math.exp(math.log(0.994) * (self._hop_dt / 0.016))
        self._fast_energy_alpha = self._rate_alpha(0.16, ref_dt=0.016)
        self._slow_energy_alpha = self._rate_alpha(0.012, ref_dt=0.016)
        self._pulse_decay = math.exp(-5.0 * self._hop_dt)
        self._bpm_relax_alpha = 1.0 - math.exp(-0.25 * self._hop_dt)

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
        self._beat_pulse = 0.0
        self._bpm = DEFAULT_BPM

        flux_stats_len = max(16, int(round(FLUX_STATS_WINDOW_SEC / self._hop_dt)))
        self._kick_flux_history: deque[float] = deque([0.0] * flux_stats_len, maxlen=flux_stats_len)
        self._snare_flux_history: deque[float] = deque([0.0] * flux_stats_len, maxlen=flux_stats_len)

        self._sim_time = 0.0
        self._last_kick_onset_time = -10.0
        self._last_snare_onset_time = -10.0
        self._last_hit_time = -10.0
        self._last_active_time = -10.0

        self._last_features = AudioFeatures()

    def _rate_alpha(self, ref_alpha: float, ref_dt: float) -> float:
        """Convert a per-hop EMA alpha defined at ``ref_dt`` to the current ``_hop_dt``."""
        return 1.0 - math.pow(1.0 - ref_alpha, self._hop_dt / ref_dt)

    def set_sample_rate(self, sample_rate: int) -> None:
        """Reinitialize FFT bins and state if the audio stream sample rate changes."""
        if sample_rate != self.sample_rate and sample_rate >= 8000:
            self._reset(sample_rate)

    def process_chunk(
        self,
        samples: np.ndarray,
        sensitivity: float = 1.0,
        noise_gate: float = 0.015,
    ) -> AudioFeatures:
        """Ingest a 1D float32 audio chunk and return the latest AudioFeatures.

        One-shot ``kick_onset`` and ``snare_onset`` flags are latched across all
        hops in the chunk and cleared when no new hop is processed.
        """
        if samples.size == 0:
            cleared = replace(self._last_features, kick_onset=False, snare_onset=False)
            self._last_features = cleared
            return cleared

        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        mono = mono - float(np.mean(mono))

        self._pending = np.concatenate((self._pending, mono))
        hops_run = 0
        latched_kick = False
        latched_snare = False

        while self._pending.size >= self.hop_size:
            hop = self._pending[: self.hop_size]
            self._pending = self._pending[self.hop_size :]
            self._ring = np.roll(self._ring, -self.hop_size)
            self._ring[-self.hop_size :] = hop
            self._analyze_frame(sensitivity=sensitivity, noise_gate=noise_gate)
            hops_run += 1
            latched_kick = latched_kick or self._last_features.kick_onset
            latched_snare = latched_snare or self._last_features.snare_onset

        if hops_run == 0:
            features = replace(self._last_features, kick_onset=False, snare_onset=False)
        else:
            features = replace(
                self._last_features,
                kick_onset=latched_kick,
                snare_onset=latched_snare,
            )
        self._last_features = features
        return features

    def _analyze_frame(self, sensitivity: float, noise_gate: float) -> None:
        self._sim_time += self._hop_dt
        rms = float(np.sqrt(np.mean(self._ring * self._ring) + 1e-12))

        kick_raw, snare_raw, hihat_raw, kick_flux, snare_flux = self._extract_bands()

        raw_active = rms >= noise_gate
        if raw_active:
            self._last_active_time = self._sim_time
        is_active = raw_active or (self._sim_time - self._last_active_time) <= ACTIVITY_HOLD_SEC

        # Subtract slow sustained-bass baseline so room hum and synth pads don't fake kicks
        a_base = self._kick_baseline_alpha
        self._kick_baseline = (1.0 - a_base) * self._kick_baseline + a_base * kick_raw
        kick_transient = max(0.0, kick_raw - self._kick_baseline) + 2.0 * kick_flux

        if raw_active:
            self._kick_peak = max(kick_transient, self._kick_peak * self._agc_decay, 0.5)
            self._snare_peak = max(snare_raw, self._snare_peak * self._agc_decay, 0.25)
            self._hihat_peak = max(hihat_raw, self._hihat_peak * self._agc_decay, 0.15)

        kick_norm = min(1.0, (kick_transient / self._kick_peak) * sensitivity)
        snare_norm = min(1.0, (snare_raw / self._snare_peak) * sensitivity)
        hihat_norm = min(1.0, (hihat_raw / self._hihat_peak) * sensitivity)

        if not raw_active:
            kick_norm = 0.0
            snare_norm = 0.0
            hihat_norm = 0.0
            kick_flux = 0.0
            snare_flux = 0.0

        self._kick_env = self._smooth_env(self._kick_env, kick_norm, attack=0.72, release=0.14)
        self._snare_env = self._smooth_env(self._snare_env, snare_norm, attack=0.70, release=0.18)
        self._hihat_env = self._smooth_env(self._hihat_env, hihat_norm, attack=0.75, release=0.22)

        self._kick_flux_history.append(kick_flux)
        self._snare_flux_history.append(snare_flux)

        kick_onset, snare_onset = self._detect_onsets(is_active, kick_raw, kick_flux, snare_flux)

        # Simple decaying transient pulse & gently smoothed inter-onset pace
        self._beat_pulse *= self._pulse_decay
        if kick_onset:
            self._beat_pulse = 1.0
            self._last_hit_time = self._sim_time
        elif snare_onset:
            self._beat_pulse = max(self._beat_pulse, 0.65)
            self._last_hit_time = self._sim_time

        time_since_hit = max(0.0, self._sim_time - self._last_hit_time)
        if not is_active or time_since_hit > 3.0:
            self._bpm += self._bpm_relax_alpha * (DEFAULT_BPM - self._bpm)

        instant_energy = min(1.0, 0.45 * self._kick_env + 0.35 * self._snare_env + 0.20 * self._hihat_env)
        self._fast_energy += self._fast_energy_alpha * (instant_energy - self._fast_energy)
        self._slow_energy += self._slow_energy_alpha * (instant_energy - self._slow_energy)
        energy_delta = max(-1.0, min(1.0, self._fast_energy - self._slow_energy))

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
            energy_delta=energy_delta,
            bpm=self._bpm,
            beat_pulse=self._beat_pulse if is_active else 0.0,
            time_since_hit=time_since_hit,
        )

    def _extract_bands(self) -> tuple[float, float, float, float, float]:
        """Compute 3-band magnitude and half-wave rectified spectral flux."""
        windowed = self._ring * self._window
        mag = np.abs(np.fft.rfft(windowed)).astype(np.float32)

        diff = np.maximum(0.0, mag - self._prev_mag)
        self._prev_mag = mag

        kick_raw = float(np.mean(mag[self._kick_mask])) if np.any(self._kick_mask) else 0.0
        snare_raw = float(np.mean(mag[self._snare_mask])) if np.any(self._snare_mask) else 0.0
        hihat_raw = float(np.mean(mag[self._hihat_mask])) if np.any(self._hihat_mask) else 0.0

        kick_flux = float(np.mean(diff[self._kick_mask])) if np.any(self._kick_mask) else 0.0
        snare_flux = float(np.mean(diff[self._snare_mask])) if np.any(self._snare_mask) else 0.0
        return kick_raw, snare_raw, hihat_raw, kick_flux, snare_flux

    def _detect_onsets(
        self,
        is_active: bool,
        kick_raw: float,
        kick_flux: float,
        snare_flux: float,
    ) -> tuple[bool, bool]:
        """Detect percussive kick and snare onsets with refractory windows."""
        if not is_active:
            return False, False

        kick_thresh = float(np.mean(self._kick_flux_history) + 1.15 * np.std(self._kick_flux_history))
        snare_thresh = float(np.mean(self._snare_flux_history) + 1.45 * np.std(self._snare_flux_history))

        kick_onset = False
        if (
            kick_flux > max(0.05, kick_thresh)
            and kick_raw > 1.2 * self._kick_baseline
            and (self._sim_time - self._last_kick_onset_time) > KICK_REFRACTORY_SEC
        ):
            interval = self._sim_time - self._last_kick_onset_time
            self._update_approximate_bpm(interval)
            kick_onset = True
            self._last_kick_onset_time = self._sim_time

        snare_onset = False
        if (
            snare_flux > max(0.04, snare_thresh)
            and (self._sim_time - self._last_snare_onset_time) > SNARE_REFRACTORY_SEC
        ):
            snare_onset = True
            self._last_snare_onset_time = self._sim_time

        return kick_onset, snare_onset

    def _update_approximate_bpm(self, interval_sec: float) -> None:
        """Gently nudge approximate BPM from plausible inter-onset intervals."""
        if interval_sec <= 0.0 or interval_sec > 2.0:
            return
        inst_bpm = 60.0 / interval_sec
        # Fold half/double-time intervals into the [MIN_BPM, MAX_BPM] motion band
        while inst_bpm < MIN_BPM:
            inst_bpm *= 2.0
        while inst_bpm > MAX_BPM:
            inst_bpm *= 0.5
        inst_bpm = max(MIN_BPM, min(MAX_BPM, inst_bpm))
        self._bpm = 0.85 * self._bpm + 0.15 * inst_bpm

    @staticmethod
    def _smooth_env(current: float, target: float, attack: float, release: float) -> float:
        alpha = attack if target > current else release
        return current + alpha * (target - current)

"""Real-time multi-band audio analyzer and phase-locked beat clock (pure NumPy).

Pipeline per FFT hop (~16 ms at 16 kHz):
1. Band extraction: 3-band magnitude & positive spectral flux (kick, snare, hi-hat).
2. Activity gating: raw RMS gates spectral flux immediately; ``is_active`` holds
   for ``ACTIVITY_HOLD_SEC`` across brief gaps between sparse drum hits.
3. Adaptive envelopes: kick subtracts a slow sustained-bass baseline so synth pads
   and room hum do not trigger false kicks; per-band AGC normalizes levels.
4. Onset detection: adaptive mean + k*std flux thresholds with per-band refractory
   windows; multi-hop chunks latch onsets across all hops in the chunk.
5. Tempo & PLL beat clock: house-focused autocorrelation (112–138 BPM) with
   parabolic sub-bin interpolation, confidence-relaxed evaluation cadence,
   and unwrapped-phase beat counting.
6. Section classification: silent / breakdown / quiet / groove / buildup / drop.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

# Default tempo & house-music autocorrelation window
DEFAULT_BPM = 124.0
MIN_BPM = 112.0
MAX_BPM = 138.0
TEMPO_PRIOR_CENTER_BPM = 125.0
TEMPO_PRIOR_SIGMA_BPM = 8.0

# Activity & onset timing constants (seconds)
ACTIVITY_HOLD_SEC = 0.8
BREAKDOWN_SILENCE_SEC = 2.5
KICK_REFRACTORY_SEC = 0.28
SNARE_REFRACTORY_SEC = 0.16
ONSET_HISTORY_SEC = 4.5
FLUX_STATS_WINDOW_SEC = 0.512  # 32 hops at 16 kHz / 256-sample hop

# Confidence thresholds for relaxed tempo re-evaluation cadence
CONF_TRACKING = 0.50
CONF_LOCKED = 0.75
EVAL_INTERVAL_SEARCH_SEC = 0.5
EVAL_INTERVAL_TRACK_SEC = 1.5
EVAL_INTERVAL_LOCKED_SEC = 3.0

# 32-beat phrase tracking & self-correction constants
PHRASE_BEATS = 32
SNARE_HIST_DECAY = 0.94
NOVELTY_HIST_DECAY = 0.992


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
    bpm: float = DEFAULT_BPM
    bpm_confidence: float = 0.0
    beat_phase: float = 0.0
    beat_pulse: float = 0.0
    beat_count: int = 0
    phrase_beat: int = 0
    time_since_beat: float = 0.0
    phrase_progress: float = 0.0
    section: str = "silent"


class AudioAnalyzer:
    """Computes 3-band spectral flux, BPM, PLL beat phase, and musical sections."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._reset(sample_rate)

    def _reset(self, sample_rate: int) -> None:
        """Initialize or reinitialize FFT buffers and tracking state for ``sample_rate``."""
        self.sample_rate = max(8000, int(sample_rate))
        # ~64 ms FFT window, power of 2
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

        # Sample-rate-invariant exponential smoothing coefficients (calibrated to 16 ms hops)
        self._kick_baseline_alpha = self._rate_alpha(0.06, ref_dt=0.016)
        self._agc_decay = math.exp(math.log(0.994) * (self._hop_dt / 0.016))
        self._fast_energy_alpha = self._rate_alpha(0.15, ref_dt=0.016)
        self._slow_energy_alpha = self._rate_alpha(0.008, ref_dt=0.016)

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

        onset_len = max(64, int(round(ONSET_HISTORY_SEC / self._hop_dt)))
        flux_stats_len = max(16, int(round(FLUX_STATS_WINDOW_SEC / self._hop_dt)))
        self._onset_history: deque[float] = deque([0.0] * onset_len, maxlen=onset_len)
        self._kick_flux_history: deque[float] = deque([0.0] * flux_stats_len, maxlen=flux_stats_len)
        self._snare_flux_history: deque[float] = deque([0.0] * flux_stats_len, maxlen=flux_stats_len)

        self._bpm = DEFAULT_BPM
        self._bpm_confidence = 0.0
        self._beat_phase = 0.0
        self._beat_count = 0
        self._phrase_beat = 0
        self._last_tempo_eval = 0.0
        self._tempo_eval_count = 0
        self._candidate_bpm: float | None = None
        self._candidate_hits = 0

        # 32-beat phrase alignment state (Layers 1–3)
        self._prev_section = "silent"
        self._awaiting_phrase_anchor = True
        self._active_beats_since_anchor = 0
        self._snare_bar_hist = np.zeros(4, dtype=np.float32)
        self._snare_parity_votes = 0
        self._phrase_novelty_hist = np.zeros(PHRASE_BEATS, dtype=np.float32)
        self._phrase_candidate_offset: int | None = None
        self._phrase_candidate_hits = 0
        self._pending_phrase_shift = 0

        # Per-beat spectral & energy accumulators for Layer 3 novelty scoring
        self._beat_spec_accum = np.zeros(len(self._freqs), dtype=np.float32)
        self._beat_spec_frames = 0
        self._beat_energy_accum = 0.0
        self._beat_kick_peak = 0.0
        self._beat_hihat_peak = 0.0
        self._bar_spec_ring: deque[np.ndarray] = deque(maxlen=4)
        self._bar_energy_ring: deque[float] = deque(maxlen=4)

        self._sim_time = 0.0
        self._last_kick_onset_time = -10.0
        self._last_snare_onset_time = -10.0
        self._last_active_time = -10.0

        self._last_features = AudioFeatures()

    def _rate_alpha(self, ref_alpha: float, ref_dt: float) -> float:
        """Convert a per-hop EMA alpha defined at ``ref_dt`` to the current ``_hop_dt``."""
        return 1.0 - math.pow(1.0 - ref_alpha, self._hop_dt / ref_dt)

    def set_sample_rate(self, sample_rate: int) -> None:
        """Reinitialize FFT bins and state if the audio stream sample rate changes."""
        if sample_rate != self.sample_rate and sample_rate >= 8000:
            self._reset(sample_rate)

    def snap_phrase_downbeat(self) -> None:
        """Manually anchor the 32-beat phrase to Bar 1, Beat 1 (Layer 4)."""
        self._phrase_beat = 0
        self._beat_phase = 0.0
        self._awaiting_phrase_anchor = False
        self._active_beats_since_anchor = 0
        self._snare_parity_votes = 0
        self._phrase_candidate_offset = None
        self._phrase_candidate_hits = 0
        self._pending_phrase_shift = 0
        self._phrase_novelty_hist *= 0.25
        self._reset_beat_accumulators()
        self._last_features = replace(
            self._last_features,
            beat_phase=0.0,
            beat_pulse=1.0 if self._last_features.is_active else 0.0,
            phrase_beat=0,
            phrase_progress=0.0,
        )

    def _reset_beat_accumulators(self) -> None:
        self._beat_spec_accum.fill(0.0)
        self._beat_spec_frames = 0
        self._beat_energy_accum = 0.0
        self._beat_kick_peak = 0.0
        self._beat_hihat_peak = 0.0

    def process_chunk(
        self,
        samples: np.ndarray,
        sensitivity: float = 1.0,
        noise_gate: float = 0.015,
        latency_offset_ms: float = 0.0,
    ) -> AudioFeatures:
        """Ingest a 1D float32 audio chunk and return the latest AudioFeatures.

        When a chunk spans multiple FFT hops, one-shot ``kick_onset`` and
        ``snare_onset`` flags are latched (OR-ed) across all hops in the chunk
        so transient hits are not lost. When no new hop is processed (e.g. an
        empty chunk between mic reads), one-shot onset flags are cleared.
        """
        if samples.size == 0:
            cleared = replace(self._last_features, kick_onset=False, snare_onset=False)
            self._last_features = cleared
            return self._with_latency_offset(cleared, latency_offset_ms)

        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        # DC removal
        mono = mono - float(np.mean(mono))

        self._pending = np.concatenate((self._pending, mono))
        hops_run = 0
        latched_kick_onset = False
        latched_snare_onset = False

        while self._pending.size >= self.hop_size:
            hop = self._pending[: self.hop_size]
            self._pending = self._pending[self.hop_size :]
            self._ring = np.roll(self._ring, -self.hop_size)
            self._ring[-self.hop_size :] = hop
            self._analyze_frame(sensitivity=sensitivity, noise_gate=noise_gate)
            hops_run += 1
            latched_kick_onset = latched_kick_onset or self._last_features.kick_onset
            latched_snare_onset = latched_snare_onset or self._last_features.snare_onset

        if hops_run == 0:
            features = replace(self._last_features, kick_onset=False, snare_onset=False)
        else:
            features = replace(
                self._last_features,
                kick_onset=latched_kick_onset,
                snare_onset=latched_snare_onset,
            )
        self._last_features = features
        return self._with_latency_offset(features, latency_offset_ms)

    def _analyze_frame(self, sensitivity: float, noise_gate: float) -> None:
        self._sim_time += self._hop_dt
        rms = float(np.sqrt(np.mean(self._ring * self._ring) + 1e-12))

        kick_raw, snare_raw, hihat_raw, kick_flux, snare_flux = self._extract_bands()

        # ``raw_active`` gates flux immediately so quiet gaps stay clean in onset history;
        # ``is_active`` holds across brief pauses between sparse drum hits.
        raw_active = rms >= noise_gate
        if raw_active:
            self._last_active_time = self._sim_time
        is_active = raw_active or (self._sim_time - self._last_active_time) <= ACTIVITY_HOLD_SEC

        # Separate percussive kick transients from sustained bass pads/hum:
        # sustained notes raise _kick_baseline, while kick drums spike above it.
        a_base = self._kick_baseline_alpha
        self._kick_baseline = (1.0 - a_base) * self._kick_baseline + a_base * kick_raw
        kick_transient = max(0.0, kick_raw - self._kick_baseline) + 2.0 * kick_flux

        # Per-band adaptive peak tracking (AGC) with minimum floors to avoid amplifying noise
        if raw_active:
            self._kick_peak = max(kick_transient, self._kick_peak * self._agc_decay, 0.5)
            self._snare_peak = max(snare_raw, self._snare_peak * self._agc_decay, 0.25)
            self._hihat_peak = max(hihat_raw, self._hihat_peak * self._agc_decay, 0.15)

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
        self._snare_env = self._smooth_env(self._snare_env, snare_norm, attack=0.70, release=0.18)
        self._hihat_env = self._smooth_env(self._hihat_env, hihat_norm, attack=0.75, release=0.22)

        # Weight kick flux heavily for 4-on-the-floor house beat tracking
        total_flux = kick_flux * 2.0 + snare_flux * 0.5
        self._onset_history.append(total_flux)
        self._kick_flux_history.append(kick_flux)
        self._snare_flux_history.append(snare_flux)

        kick_onset, snare_onset = self._detect_onsets(is_active, kick_raw, kick_flux, snare_flux)
        time_since_beat = max(0.0, self._sim_time - self._last_kick_onset_time)

        in_breakdown = time_since_beat >= BREAKDOWN_SILENCE_SEC

        # Relax tempo re-estimation cadence once confidence is established, and
        # skip re-estimation (gently decaying confidence) during breakdowns/silence.
        if not is_active or in_breakdown:
            self._bpm_confidence *= math.exp(-0.18 * self._hop_dt)
            if self._bpm_confidence < 0.02:
                self._bpm_confidence = 0.0
            self._candidate_bpm = None
            self._candidate_hits = 0
        elif (self._sim_time - self._last_tempo_eval) >= self._tempo_eval_interval():
            self._estimate_tempo()
            self._last_tempo_eval = self._sim_time

        instant_energy = min(1.0, 0.5 * self._kick_env + 0.35 * self._snare_env + 0.15 * self._hihat_env)
        self._fast_energy += self._fast_energy_alpha * (instant_energy - self._fast_energy)
        self._slow_energy += self._slow_energy_alpha * (instant_energy - self._slow_energy)

        section = self._classify_section(is_active, self._fast_energy, self._slow_energy, time_since_beat)

        # Layer 1: Structural boundary re-anchoring (silence, breakdown, or buildup -> drop)
        if not is_active or in_breakdown:
            self._awaiting_phrase_anchor = True
        elif self._prev_section == "buildup" and section == "drop":
            self._awaiting_phrase_anchor = True

        if self._awaiting_phrase_anchor and kick_onset and is_active:
            self._phrase_beat = 0
            self._beat_phase = 0.0
            self._awaiting_phrase_anchor = False
            self._active_beats_since_anchor = 0
            self._snare_parity_votes = 0
            self._phrase_candidate_offset = None
            self._phrase_candidate_hits = 0
            self._pending_phrase_shift = 0
            self._reset_beat_accumulators()
            self._accumulate_beat_hop(snare_flux=snare_flux, snare_onset=snare_onset)
        else:
            wraps = self._advance_beat_clock(
                kick_onset=kick_onset,
                is_active=is_active,
                in_breakdown=in_breakdown,
            )
            if is_active and not in_breakdown:
                self._accumulate_beat_hop(snare_flux=snare_flux, snare_onset=snare_onset)
                if wraps > 0:
                    self._on_beat_wrap(wraps)

        self._prev_section = section

        beat_pulse = math.exp(-5.5 * self._beat_phase) if is_active else 0.0
        phrase_progress = (self._phrase_beat + self._beat_phase) / float(PHRASE_BEATS)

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
            phrase_beat=self._phrase_beat,
            time_since_beat=time_since_beat,
            phrase_progress=phrase_progress,
            section=section,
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
        """Detect percussive kick and snare onsets with per-band refractory windows."""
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

    def _advance_beat_clock(
        self,
        kick_onset: bool,
        is_active: bool,
        in_breakdown: bool = False,
    ) -> int:
        """Advance PLL beat phase and increment ``_beat_count`` only on true forward wraps."""
        if not is_active:
            return 0

        phase_inc = (self._bpm / 60.0) * self._hop_dt
        unwrapped = self._beat_phase + phase_inc

        if kick_onset:
            # Phase error relative to nearest integer beat, wrapped to [-0.5, 0.5]
            frac = unwrapped % 1.0
            err = frac - 1.0 if frac > 0.5 else frac
            unwrapped -= 0.32 * err

        wraps = int(unwrapped) if unwrapped >= 1.0 else 0
        if wraps > 0 and not in_breakdown:
            self._beat_count += wraps
        self._beat_phase = unwrapped % 1.0
        return wraps

    def _accumulate_beat_hop(self, snare_flux: float, snare_onset: bool) -> None:
        """Accumulate per-hop snare parity and per-beat spectrum/energy for phrase alignment."""
        nearest_bar_beat = (self._phrase_beat + (1 if self._beat_phase > 0.5 else 0)) % 4
        snare_weight = snare_flux + (0.25 if snare_onset else 0.0)
        if snare_weight > 0.0:
            self._snare_bar_hist[nearest_bar_beat] += snare_weight

        self._beat_spec_accum += self._prev_mag
        self._beat_spec_frames += 1
        self._beat_energy_accum += self._fast_energy
        self._beat_kick_peak = max(self._beat_kick_peak, self._kick_env)
        self._beat_hihat_peak = max(self._beat_hihat_peak, self._hihat_env)

    def _on_beat_wrap(self, wraps: int) -> None:
        """Finalize completed beat stats and run Layers 2 & 3 phrase self-correction."""
        b_done = self._phrase_beat
        if self._beat_spec_frames > 0:
            beat_spec = self._beat_spec_accum / float(self._beat_spec_frames)
            beat_energy = self._beat_energy_accum / float(self._beat_spec_frames)

            if len(self._bar_spec_ring) == 4:
                prev_bar_spec = np.mean(self._bar_spec_ring, axis=0)
                prev_bar_energy = float(np.mean(self._bar_energy_ring))
                energy_step = max(0.0, beat_energy - prev_bar_energy)
                denom = float(np.linalg.norm(beat_spec) * np.linalg.norm(prev_bar_spec)) + 1e-8
                spec_novelty = max(0.0, 1.0 - float(np.dot(beat_spec, prev_bar_spec)) / denom)
                crash_kick = self._beat_kick_peak * self._beat_hihat_peak
                novelty = 0.45 * energy_step + 0.35 * spec_novelty + 0.20 * crash_kick
                self._phrase_novelty_hist *= NOVELTY_HIST_DECAY
                self._phrase_novelty_hist[b_done] += novelty

            self._bar_spec_ring.append(beat_spec.copy())
            self._bar_energy_ring.append(beat_energy)

        self._reset_beat_accumulators()
        self._snare_bar_hist *= SNARE_HIST_DECAY

        self._phrase_beat = (self._phrase_beat + wraps) % PHRASE_BEATS
        self._active_beats_since_anchor += wraps

        # Apply any pending bar-aligned Layer 3 phrase re-anchor cleanly on a bar boundary
        if self._pending_phrase_shift != 0 and (self._phrase_beat % 4) == 0:
            shift = self._pending_phrase_shift
            self._phrase_beat = (self._phrase_beat - shift) % PHRASE_BEATS
            self._phrase_novelty_hist = np.roll(self._phrase_novelty_hist, -shift)
            self._pending_phrase_shift = 0
            self._phrase_candidate_offset = None
            self._phrase_candidate_hits = 0

        if (self._phrase_beat % 4) == 0:
            self._evaluate_snare_parity()
        if (self._phrase_beat % 8) == 0:
            self._evaluate_phrase_novelty()

    def _evaluate_snare_parity(self) -> None:
        """Layer 2: Align 4-beat bar parity so backbeat snares land on beats 2 & 4 (indices 1 & 3)."""
        if self._active_beats_since_anchor < 8 or self._bpm_confidence < CONF_TRACKING:
            return
        even_snare = float(self._snare_bar_hist[0] + self._snare_bar_hist[2])
        odd_snare = float(self._snare_bar_hist[1] + self._snare_bar_hist[3])
        total = even_snare + odd_snare
        if total > 0.25 and even_snare > odd_snare * 1.35:
            self._snare_parity_votes += 1
            if self._snare_parity_votes >= 2:
                self._phrase_beat = (self._phrase_beat + 1) % PHRASE_BEATS
                self._snare_bar_hist = np.roll(self._snare_bar_hist, 1)
                self._phrase_novelty_hist = np.roll(self._phrase_novelty_hist, 1)
                self._snare_parity_votes = 0
                self._phrase_candidate_offset = None
                self._phrase_candidate_hits = 0
                self._pending_phrase_shift = 0
        else:
            self._snare_parity_votes = 0

    def _evaluate_phrase_novelty(self) -> None:
        """Layer 3: Self-correct 32-beat phrase origin from bar-aligned novelty peaks."""
        if self._active_beats_since_anchor < PHRASE_BEATS or self._bpm_confidence < CONF_TRACKING:
            return

        hist = self._phrase_novelty_hist
        cur_score = float(hist[0] + 0.35 * hist[16])
        best_k = 0
        best_score = cur_score
        for k in range(4, PHRASE_BEATS, 4):
            score = float(hist[k] + 0.35 * hist[(k + 16) % PHRASE_BEATS])
            if score > best_score:
                best_score = score
                best_k = k

        if best_k != 0 and best_score > max(0.25, cur_score * 1.45):
            if self._phrase_candidate_offset == best_k:
                self._phrase_candidate_hits += 1
            else:
                self._phrase_candidate_offset = best_k
                self._phrase_candidate_hits = 1
            if self._phrase_candidate_hits >= 2:
                if (self._phrase_beat % 4) == 0:
                    self._phrase_beat = (self._phrase_beat - best_k) % PHRASE_BEATS
                    self._phrase_novelty_hist = np.roll(self._phrase_novelty_hist, -best_k)
                    self._phrase_candidate_offset = None
                    self._phrase_candidate_hits = 0
                    self._pending_phrase_shift = 0
                else:
                    self._pending_phrase_shift = best_k
        else:
            self._phrase_candidate_offset = None
            self._phrase_candidate_hits = 0

    def _tempo_eval_interval(self) -> float:
        """Return seconds between tempo re-evaluations based on current lock confidence."""
        if self._bpm_confidence >= CONF_LOCKED:
            return EVAL_INTERVAL_LOCKED_SEC
        if self._bpm_confidence >= CONF_TRACKING:
            return EVAL_INTERVAL_TRACK_SEC
        return EVAL_INTERVAL_SEARCH_SEC

    def _estimate_tempo(self) -> None:
        """Estimate BPM via 1-beat + 2-beat autocorrelation with parabolic peak refinement."""
        self._tempo_eval_count += 1
        flux = np.asarray(self._onset_history, dtype=np.float32)
        if float(np.max(flux)) <= 1e-4:
            return

        flux = np.maximum(0.0, flux - float(np.mean(flux)))
        if float(np.sum(flux)) <= 1e-4:
            return

        min_lag = max(1, int((60.0 / MAX_BPM) / self._hop_dt))
        max_lag = min(len(flux) // 3, int((60.0 / MIN_BPM) / self._hop_dt))
        if max_lag <= min_lag:
            return

        best_score = -1.0
        best_idx = 0
        scores: list[float] = []
        for idx, lag in enumerate(range(min_lag, max_lag + 1)):
            corr_1 = float(np.dot(flux[:-lag], flux[lag:]))
            corr_2 = float(np.dot(flux[: -2 * lag], flux[2 * lag :]))
            corr = 0.7 * corr_1 + 0.3 * corr_2
            bpm = 60.0 / (lag * self._hop_dt)
            prior = math.exp(-0.5 * ((bpm - TEMPO_PRIOR_CENTER_BPM) / TEMPO_PRIOR_SIGMA_BPM) ** 2)
            score = corr * (0.7 + 0.3 * prior)
            scores.append(score)
            if score > best_score:
                best_score = score
                best_idx = idx

        # Parabolic sub-bin interpolation to avoid ~4 BPM integer-lag quantization jumps
        refined_lag = float(min_lag + best_idx)
        if 0 < best_idx < len(scores) - 1:
            s_left = scores[best_idx - 1]
            s_center = scores[best_idx]
            s_right = scores[best_idx + 1]
            denom = s_left - 2.0 * s_center + s_right
            if denom < -1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (s_left - s_right) / denom))
                refined_lag += delta
        best_bpm = max(MIN_BPM, min(MAX_BPM, 60.0 / (refined_lag * self._hop_dt)))

        mean_score = float(np.mean(scores)) + 1e-9
        confidence = max(0.0, min(1.0, (best_score / mean_score - 1.0) / 2.5))
        if confidence <= 0.18:
            self._bpm_confidence *= 0.92
            return

        prev_conf = self._bpm_confidence
        self._bpm_confidence = 0.65 * self._bpm_confidence + 0.35 * confidence
        bpm_diff = abs(best_bpm - self._bpm)

        # Require consecutive confirming evaluations before accepting a large jump once tracking
        confirmed_jump = False
        if prev_conf >= CONF_TRACKING and bpm_diff > 3.0:
            if self._candidate_bpm is not None and abs(best_bpm - self._candidate_bpm) <= 2.5:
                self._candidate_hits += 1
                self._candidate_bpm = 0.5 * self._candidate_bpm + 0.5 * best_bpm
            else:
                self._candidate_bpm = best_bpm
                self._candidate_hits = 1
            if self._candidate_hits < 2:
                return
            best_bpm = self._candidate_bpm
            self._candidate_bpm = None
            self._candidate_hits = 0
            confirmed_jump = True
            # Drop back into tracking mode so the new tempo locks cleanly, then relaxes again
            self._bpm_confidence = min(self._bpm_confidence, 0.45)
        else:
            self._candidate_bpm = None
            self._candidate_hits = 0

        # Apply confidence-adaptive smoothing and deadband so locked BPM stays rock-steady
        if confirmed_jump:
            self._bpm = 0.65 * self._bpm + 0.35 * best_bpm
        elif prev_conf >= CONF_LOCKED:
            if bpm_diff < 0.4:
                return
            step = max(-1.5, min(1.5, 0.08 * (best_bpm - self._bpm)))
            self._bpm += step
        elif prev_conf >= CONF_TRACKING:
            step = max(-2.5, min(2.5, 0.16 * (best_bpm - self._bpm)))
            self._bpm += step
        else:
            self._bpm = 0.65 * self._bpm + 0.35 * best_bpm

    @staticmethod
    def _smooth_env(current: float, target: float, attack: float, release: float) -> float:
        alpha = attack if target > current else release
        return current + alpha * (target - current)

    @staticmethod
    def _classify_section(is_active: bool, fast_e: float, slow_e: float, time_since_beat: float) -> str:
        if not is_active or fast_e < 0.05:
            return "silent"
        ratio = fast_e / max(0.08, slow_e)
        if time_since_beat >= BREAKDOWN_SILENCE_SEC:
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
        """Shift beat_phase, beat_pulse, phrase_beat, and phrase_progress for output latency."""
        if abs(latency_offset_ms) < 1e-3 or not features.is_active:
            return features
        phase_shift = (latency_offset_ms / 1000.0) * (features.bpm / 60.0)
        unwrapped_phase = features.beat_phase + phase_shift
        beat_delta = math.floor(unwrapped_phase)
        shifted_phase = unwrapped_phase - beat_delta
        shifted_pulse = math.exp(-5.5 * shifted_phase)
        shifted_phrase_beat = (features.phrase_beat + beat_delta) % PHRASE_BEATS
        shifted_phrase = (shifted_phrase_beat + shifted_phase) / float(PHRASE_BEATS)
        return replace(
            features,
            beat_phase=shifted_phase,
            beat_pulse=shifted_pulse,
            phrase_beat=shifted_phrase_beat,
            phrase_progress=shifted_phrase,
        )

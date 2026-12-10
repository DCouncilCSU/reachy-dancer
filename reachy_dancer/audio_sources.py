"""Audio input abstractions for Reachy Mini built-in mic and local dev mic."""

from __future__ import annotations

import queue
from typing import Protocol

import numpy as np


class AudioSource(Protocol):
    """Uniform interface for reading mono float32 audio chunks."""

    sample_rate: int

    def start(self) -> None: ...
    def read(self) -> np.ndarray | None: ...
    def stop(self) -> None: ...


class ReachyMicSource:
    """Reads audio from Reachy Mini's built-in microphone array via reachy_mini.media."""

    def __init__(self, reachy_mini: object) -> None:
        self._reachy = reachy_mini
        self.sample_rate = 16000
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        media = getattr(self._reachy, "media", None)
        if media is None:
            raise RuntimeError("ReachyMini instance has no media interface")
        if hasattr(media, "get_input_audio_samplerate"):
            try:
                sr = int(media.get_input_audio_samplerate())
                if sr >= 8000:
                    self.sample_rate = sr
            except Exception:
                pass
        media.start_recording()
        self._started = True

    def read(self) -> np.ndarray | None:
        if not self._started:
            return None
        sample = self._reachy.media.get_audio_sample()  # type: ignore[attr-defined]
        if sample is None:
            return None
        arr = np.asarray(sample, dtype=np.float32)
        if arr.size == 0:
            return None
        # Convert multi-channel (N, C) or (C, N) to mono
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1 if arr.shape[1] <= 8 else 0)
        # Normalize int16-range floats if SDK returns unscaled values
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 2.0:
            arr = arr / 32768.0
        return arr.reshape(-1)

    def stop(self) -> None:
        if not self._started:
            return
        try:
            self._reachy.media.stop_recording()  # type: ignore[attr-defined]
        finally:
            self._started = False


class SystemMicSource:
    """Local computer microphone via sounddevice (for dev/testing on Mac/PC)."""

    def __init__(self, sample_rate: int = 16000, blocksize: int = 512) -> None:
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._stream: object | None = None

    def start(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd  # type: ignore[import-not-found]

        def _callback(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim == 2 else indata.astype(np.float32)
            try:
                self._queue.put_nowait(mono.copy())
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                self._queue.put_nowait(mono.copy())

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            callback=_callback,
        )
        stream.start()
        self._stream = stream

    def read(self) -> np.ndarray | None:
        chunks = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not chunks:
            return None
        return np.concatenate(chunks)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            finally:
                self._stream = None

# Reachy Dancer

A real-time, microphone-driven procedural dance app for **Reachy Mini**, designed to run on-board the robot's Raspberry Pi CM4 (via `reachy-mini-daemon`) or locally in simulator mode.

## Features

- **Real-time 3-band audio analysis** (`kick`, `snare`, `hihat`) with sustained-bass baseline subtraction so synth pads and room hum don't trigger false kicks.
- **House-optimized beat tracking** (`112–138 BPM` autocorrelation + phase-locked beat clock with tunable latency offset).
- **4 procedural dance styles** (`groove`, `sway`, `hype`, `float`) with organic phrase-level drift, 8-beat / 4s style dwell hysteresis, and collision-safe head/body limits.
- **Built-in Web UI** on port `8042` (`http://reachy-mini.local:8042`) with live BPM/EQ telemetry, 2D pose preview, mic source toggle (`Reachy Built-in Mic` / `System / Dev Mic`), and tuning sliders.

## Install on Reachy Mini (CM4)

Copy this repository to the robot, then install it into the daemon's app environment:

```bash
ssh pollen@reachy-mini.local
source /venvs/apps_venv/bin/activate
pip install -e /path/to/reachy-dancer
```

Restart or launch **Reachy Dancer** from **Reachy Mini Control**, then open `http://reachy-mini.local:8042`.

## Local Development (`--sim`)

Test the audio analyzer, choreography, and web UI on your computer using your system microphone:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[local-mic,dev]"
reachy-dancer --sim
```

Then open `http://localhost:8042`.

## Tests

```bash
pytest -v
```

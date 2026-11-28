"""Write a small synthetic practice set for the marking app.

    python src/drosomark/examples/make_practice.py [folder]   # default: beside this script

The folder gets three short four-channel WAV clips of synthetic song (pulse trains and sine
tones in noise, louder on the channels nearer the singer), the queue, `answers.csv` with the
true marks, a convention file, `config.yaml`, the folder for annotator `trainee` and the
`PRACTICE.txt` marker. Then mark it with:

    drosomark mark --dir <folder> --annotator trainee

Everything is generated from a fixed seed, so the files are the same on every run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

FS = 10_000
SECONDS = 4.0
N_CHANNELS = 4
SEED = 7
NOISE = 0.01               # noise level, as a fraction of full scale
PULSE_HZ, PULSE_MS = 250.0, 3.0    # pulse carrier and Gaussian envelope width
ANNOTATOR = "trainee"
# Per clip: the channel nearest the singer, pulse trains (start s, count, interval ms, sign) and
# sine bouts (start s, stop s, carrier Hz). A pulse's sign depends on where the fly stands, so
# some trains have their largest excursion negative. Real sine has no single carrier, so each
# bout has its own carrier, between 130 and 170 Hz.
CLIPS = {
    "practice-01": {"near": 1, "trains": [(0.5, 8, 35.0, 1), (2.2, 6, 38.0, -1)],
                    "sines": [(1.3, 1.8, 143.0)]},
    "practice-02": {"near": 3, "trains": [(1.0, 10, 34.0, -1)], "sines": [(2.6, 3.4, 162.0)]},
    "practice-03": {"near": 0, "trains": [], "sines": []},
}
CONVENTION = """# Practice marking rules

CONVENTION VERSION: `practice-2`

- Pulse: click the largest positive or negative excursion of the band-passed trace, once per
  pulse, on the clearest channel.
- Sine: mark each bout from where the tone starts to where it stops, read on the waveform of the
  clearest channel, not on the spectrogram. Sine and pulse do not overlap.
- Not song: a line at a multiple of the mains frequency that runs through the whole clip. This
  set holds no other sound.
- Something seen but not marked: add a timed note.
- A clip with no song is signed off with no marks.
"""
CONFIG = """# Settings for the practice set.
channels:
  count: 4
convention:
  path: convention.md
assignment:
  annotators: [trainee]
"""
MARKER = ("This folder is a practice set. Mark it, sign each clip off, then compare your marks "
          "with answers.csv. Nothing here is sent back.\n")


def _clip(spec: dict, rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    n = int(SECONDS * FS)
    t = np.arange(n) / FS
    song = np.zeros(n)
    answers = []
    sigma = PULSE_MS / 1000 / 2
    for start, count, ipi_ms, sign in spec["trains"]:
        for k in range(count):
            centre = round((start + k * ipi_ms / 1000) * FS)
            tc = t - centre / FS
            song += (sign * 0.3 * np.exp(-0.5 * (tc / sigma) ** 2)
                     * np.cos(2 * np.pi * PULSE_HZ * tc))
            answers.append({"name": "pulse", "start_seconds": centre / FS,
                            "stop_seconds": centre / FS, "channel": spec["near"]})
    for a, b, hz in spec["sines"]:
        i0, i1 = round(a * FS), round(b * FS)
        ramp = np.minimum(1.0, np.minimum(t - a, b - t) / 0.02).clip(0)
        song += 0.08 * ramp * np.sin(2 * np.pi * hz * t) * ((t >= a) & (t <= b))
        answers.append({"name": "sine", "start_seconds": i0 / FS, "stop_seconds": i1 / FS,
                        "channel": spec["near"]})
    gain = 1.0 / (1.0 + np.abs(np.arange(N_CHANNELS) - spec["near"]))
    x = song[:, None] * gain[None, :] + NOISE * rng.standard_normal((n, N_CHANNELS))
    return x, answers


def make_practice(folder: Path) -> Path:
    """Write the practice set into `folder` and return it."""
    rng = np.random.default_rng(SEED)
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    (folder / "annotations" / ANNOTATOR).mkdir(parents=True, exist_ok=True)
    rows = []
    for key, spec in CLIPS.items():
        x, answers = _clip(spec, rng)
        pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
        wavfile.write(folder / "clips" / f"{key}.wav", FS, pcm)
        rows += [{"clip_key": key, **a} for a in answers]
    pd.DataFrame({"order": range(1, len(CLIPS) + 1), "clip_key": list(CLIPS)}).to_csv(
        folder / "annotation_queue.csv", index=False, lineterminator="\n")
    pd.DataFrame(rows, columns=["clip_key", "name", "start_seconds", "stop_seconds",
                                "channel"]).to_csv(folder / "answers.csv", index=False,
                                                   lineterminator="\n")
    for name, text in (("convention.md", CONVENTION), ("config.yaml", CONFIG),
                       ("PRACTICE.txt", MARKER)):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return folder


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "practice"
    print(f"practice set written to {make_practice(out)}")

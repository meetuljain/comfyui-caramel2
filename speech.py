# Adapted for ComfyUI from Cloudy's Caramel-2 (Apache-2.0).
# Copyright 2026 Cloudy Softwares Inc. https://cloudy.so
# See NOTICE and README.md for credits and source revisions.
"""Tokenization, sampling schedules, take scoring and audio mastering.

Modified to share both backends and tolerate missing Opus support.
"""

import logging
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyloudnorm as pyln
from scipy import ndimage, signal
from tokenizers import Tokenizer

from .settings import SAMPLE_RATE, SCHEDULES

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


def _find_ffmpeg() -> Path | None:
    # Avoid implicit working-directory searches and Windows script extensions.
    executable = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    directories = os.environ.get("PATH", "").split(os.pathsep)
    if sys.platform == "darwin":
        directories.append("/opt/homebrew/bin")
    cwd = Path.cwd().resolve()
    for entry in directories:
        directory = Path(entry.strip('"'))
        if not directory.is_absolute():
            continue
        try:
            if directory.resolve() == cwd:
                continue
            candidate = (directory / executable).resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if candidate.parent == cwd or (os.name == "nt" and candidate.suffix.lower() != ".exe"):
            continue
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        options = {
            "timeout": 60,
            "stderr": subprocess.PIPE,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        try:
            enc = subprocess.check_output(
                ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                            "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
                input=(y * scale).astype("<f4").tobytes(), **options,
            )
            dec = subprocess.check_output(
                ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"],
                input=enc, **options,
            )
            if not dec or len(dec) % 4:
                raise ValueError("Empty or incomplete audio from FFmpeg")
            y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            logging.getLogger(__name__).warning(
                "Caramel-2 skipped optional Opus conditioning. Check FFmpeg and libopus. %s", exc
            )

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(band, win)[::hop]
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.sliding_window_view(mid, win)[::hop]
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx

"""音声データの読み書きと簡単な信号処理。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


def load_audio(path: str | Path, start: float | None = None, end: float | None = None,
               mono: bool = False, sr: int | None = None) -> tuple[np.ndarray, int]:
    """wav を float32 で読む。戻り値は (samples, channels) か mono なら (samples,)。"""
    info = sf.info(str(path))
    src_sr = info.samplerate
    s = 0 if start is None else max(0, int(round(start * src_sr)))
    e = None if end is None else max(s, int(round(end * src_sr)))
    data, _ = sf.read(str(path), start=s, stop=e, dtype="float32", always_2d=True)
    if mono:
        data = data.mean(axis=1)
    if sr is not None and sr != src_sr:
        data = soxr.resample(data, src_sr, sr, quality="HQ").astype(np.float32)
        src_sr = sr
    return data, src_sr


def save_audio(path: str | Path, data: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sr, subtype=subtype)


def to_mono(data: np.ndarray) -> np.ndarray:
    return data.mean(axis=1) if data.ndim == 2 else data


def integrated_loudness(data: np.ndarray, sr: int) -> float:
    import pyloudnorm as pyln

    meter = pyln.Meter(sr)
    if data.shape[0] < int(0.4 * sr):
        # pyloudnorm は 400ms 未満を測れないので RMS で代用する
        rms = float(np.sqrt(np.mean(np.square(data)) + 1e-12))
        return 20 * np.log10(rms) - 0.691
    return float(meter.integrated_loudness(data))


def soft_limit(data: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """しきい値を超えたサンプルだけをなめらかに頭打ちさせる。"""
    out = data.copy()
    over = np.abs(out) > threshold
    if np.any(over):
        head = 1.0 - threshold
        x = np.abs(out[over]) - threshold
        out[over] = np.sign(out[over]) * (threshold + head * np.tanh(x / head))
    return out


def normalize_loudness(data: np.ndarray, sr: int, target_lufs: float, peak: float = 0.95) -> tuple[np.ndarray, float]:
    """ラウドネスを目標値に合わせる。戻り値は (処理後のデータ, かけたゲイン dB)。"""
    lufs = integrated_loudness(data, sr)
    if not np.isfinite(lufs):
        return data, 0.0
    gain_db = target_lufs - lufs
    out = data * (10 ** (gain_db / 20))
    return soft_limit(out, peak), gain_db


def peak_normalize_cap(data: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """ピークが上限を超えるときだけ全体を下げる。"""
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    limit = 10 ** (peak_db / 20)
    if peak > limit:
        data = data * (limit / peak)
    return data


def frame_rms_db(mono: np.ndarray, sr: int, hop: float = 0.01, win: float = 0.03) -> np.ndarray:
    """フレームごとの RMS を dB で返す。フレーム i の中心は i * hop 秒。"""
    h = max(1, int(sr * hop))
    w = max(h, int(sr * win))
    n = max(1, int(np.ceil(len(mono) / h)))
    pad = np.pad(mono.astype(np.float32), (w // 2, w))
    sq = np.square(pad, dtype=np.float64)
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    idx = np.arange(n) * h
    energy = (csum[idx + w] - csum[idx]) / w
    return (10 * np.log10(energy + 1e-10)).astype(np.float32)


def apply_fade(data: np.ndarray, sr: int, fade_ms: float) -> np.ndarray:
    n = int(sr * fade_ms / 1000)
    if n <= 0 or data.shape[0] < 2 * n:
        return data
    out = data.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if out.ndim == 2:
        ramp = ramp[:, None]
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out

"""BandIt v2 による台詞の取り出し。

BandIt v2 は映画やドラマの音声を、台詞、音楽、効果音の 3 つに分けるモデルで、Netflix の研究チームが
多言語の台詞を含む DnR v3 データセットで学習した。ここでは台詞の成分だけを取り出す。

音声分離の段の 1 つとして使う。声の分離モデルの後に置けば、声の分離で残った効果音を除く 2 段目になり、
単独で使えば、元の音声から直接台詞を取り出す。
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import soxr

from ..audio_utils import load_audio, save_audio
from ..config import cache_dir
from ..project import Project, Video
from .base import Cancelled, device
from .. import i18n

MODEL_SR = 48000  # BandIt v2 は 48kHz で学習している
CHUNK_SECONDS = 8.0  # 公式の推論設定と同じ長さで区切る
HOP_SECONDS = 4.0  # 区切りを半分ずつ重ね、継ぎ目をなだらかにつなぐ
BATCH = 4  # 一度に処理する区切りの数。8 にすると VRAM を 8GB 近く使う

CHECKPOINTS = {
    # 多言語版。日本語を含む 30 以上の言語の台詞で学習している
    "bandit_v2_multi": ("checkpoint-multi.ckpt", "https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt?download=1"),
}
DEFAULT_MODEL = "bandit_v2_multi"

_KWARGS = dict(
    in_channels=1, stems=["speech", "music", "sfx"], band_type="musical", n_bands=64,
    normalize_channel_independently=False, treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128,
    rnn_dim=256, bidirectional=True, rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh",
    hidden_activation_kwargs=None, complex_mask=True, use_freq_weights=True, n_fft=2048, win_length=2048,
    hop_length=512, window_fn="hann_window", wkwargs=None, power=None, center=True, normalized=True,
    pad_mode="reflect", onesided=True, fs=MODEL_SR,
)


def model_dir() -> Path:
    return cache_dir("bandit-v2")


def checkpoint_path(name: str, log: Callable[[str], None] = print) -> Path:
    """重みのファイルを返す。なければ Zenodo から取得する。"""
    filename, url = CHECKPOINTS[name]
    path = model_dir() / filename
    if path.exists():
        return path
    log(i18n.t("dialogue.checkpoint_path.1", url=url))
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


class DialogueRunner:
    """BandIt v2 を読み込み、音声から台詞の成分だけを取り出す。"""

    def __init__(self, project: Project, model: str = DEFAULT_MODEL, log: Callable[[str], None] = print):
        import torch

        from ..third_party.bandit_v2 import Bandit

        self.project = project
        self.torch = torch
        self.device = device()
        ck = torch.load(checkpoint_path(model, log), map_location="cpu", weights_only=True)
        state = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
        self.model = Bandit(**_KWARGS)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        del ck, state
        # 中断の合図。1 本の分離に 1 分近くかかることがあるので、区切りごとに確かめる
        self.is_cancelled: Callable[[], bool] = lambda: False

    def separate_array(self, data: np.ndarray, sr: int) -> np.ndarray:
        """(frames, channels) の音声から台詞の成分を取り出し、同じ長さとサンプルレートで返す。"""
        torch = self.torch
        x = soxr.resample(data, sr, MODEL_SR).astype(np.float32) if sr != MODEL_SR else data.astype(np.float32)
        n, ch = x.shape
        chunk, hop = int(CHUNK_SECONDS * MODEL_SR), int(HOP_SECONDS * MODEL_SR)
        starts = list(range(0, max(1, n - chunk + hop), hop)) or [0]
        # 区切りの両端をなだらかに重ねるための重み。端は 0 にせず、最初と最後の区切りでも音が消えないようにする
        fade = np.hanning(2 * hop + 2)[1:hop + 1].astype(np.float32)
        window = np.ones(chunk, np.float32)
        window[:hop], window[-hop:] = fade, fade[::-1]
        out = np.zeros((n, ch), np.float32)
        weight = np.zeros(n, np.float32)
        with torch.inference_mode():
            for b in range(0, len(starts), BATCH):
                if self.is_cancelled():
                    raise Cancelled()
                part = starts[b:b + BATCH]
                batch = np.zeros((len(part), ch, chunk), np.float32)
                for k, s in enumerate(part):
                    seg = x[s:s + chunk].T
                    batch[k, :, :seg.shape[1]] = seg
                speech = self._infer(torch.from_numpy(batch).to(self.device))
                for k, s in enumerate(part):
                    length = min(chunk, n - s)
                    w = window[:length].copy()
                    if s == 0:
                        w[:hop] = 1.0
                    if s + chunk >= n:
                        w[-min(hop, length):] = np.maximum(w[-min(hop, length):], 1.0)
                    out[s:s + length] += speech[k, :, :length].T * w[:, None]
                    weight[s:s + length] += w
        out /= np.maximum(weight, 1e-6)[:, None]
        if sr != MODEL_SR:
            out = soxr.resample(out, MODEL_SR, sr).astype(np.float32)
            out = out[:data.shape[0]] if out.shape[0] >= data.shape[0] else np.pad(out, ((0, data.shape[0] - out.shape[0]), (0, 0)))
        return out

    def _infer(self, batch):
        """台詞の成分を (batch, channels, time) で返す。

        GPU では fp16 で計算する。fp32 の 7 倍ほど速く、結果の差は 60dB 以上小さい。
        bfloat16 はモデルの複素数の計算に対応していないので使わない。
        値が壊れたときだけ fp32 で計算し直す。
        """
        torch = self.torch
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                y = self.model(batch)[:, 0].float()
            if torch.isfinite(y).all():
                return y.cpu().numpy()
        return self.model(batch)[:, 0].float().cpu().numpy()  # (batch, stems, channels, time) の台詞

    def run(self, video: Video, src: Path) -> Path:
        """StageRunner と同じ使い方で、src の台詞の成分を wav に書いてそのパスを返す。"""
        data, sr = load_audio(src)
        speech = self.separate_array(data, sr)
        work = self.project.video_dir(video) / "_sep_dialogue"
        work.mkdir(parents=True, exist_ok=True)
        out = work / "speech.wav"
        save_audio(out, speech, sr, subtype="FLOAT")
        return out

    def close(self) -> None:
        from .base import free_gpu

        del self.model
        free_gpu()

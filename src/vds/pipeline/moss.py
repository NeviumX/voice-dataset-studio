"""MOSS-Transcribe-Diarize を Transformers で動かす。文字起こしと話者分離の両方で使う。

Whisper の音声エンコーダーと Qwen3 の言語モデルを組み合わせた 0.9B のモデルで、
「[開始][S01]文章[終了]」の形で、話者ラベルと時刻の付いた文章を出す。

公式の推論パッケージは入れず、入力の作り方と生成の手順だけを公式と同じにしている。
モデルの処理はリポジトリの Python コードを trust_remote_code で読み込んで動かすので、
中身を確かめた版に固定する。版を上げるときは、configuration、modeling、processing の
3 つの .py を読んでから MOSS_REVISION を変える。

話者分離では、長い音声を一度に渡すと必要な VRAM が音声の長さとともに増え、24 分では 16GB を超えた。
Windows では VRAM からあふれた分がメインメモリに回り、どちらも使い切ってしまう。そこで、
およそ 2 分ごとの音の小さい位置で区切った窓に分けて 1 つずつ処理する。2 分の窓なら VRAM は 2.3GB で済む。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..project import Turn
from .base import TaskContext
from .. import i18n

SR = 16000
MOSS_MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MOSS_REVISION = "704aa4a9c304e8520be88901e0d1960158ef5b15"

# 文字起こしの指示。話者ラベルだけを付けさせる。時刻も付けさせるより出力が短く、速い
TRANSCRIBE_PROMPT = "Transcribe the audio as text using speaker labels such as [S01], [S02], and [S03]."
# 話者分離の指示。公式の既定の指示で、発話ごとに開始と終了の時刻を付けさせる
DIARIZE_PROMPT = ("请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
                  "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。")

TRANSCRIBE_MAX_NEW_TOKENS = 1024
WINDOW = 120.0  # 話者分離で一度に渡す音声の長さの目安
WINDOW_SEARCH = 20.0  # 窓の終わりを、目安の手前この秒数の中で音の最も小さい位置にする
TOKENS_PER_SECOND = 8.0  # 窓 1 秒あたりに生成する文章の最大の量。足りなくならないよう多めにとる
SILENT_DB = -60.0  # 窓の中の音がすべてこれより小さければ、処理を飛ばす
OVERLAP_RATIO = 0.3  # 発話のこの割合を超えて別の発話と重なっていれば、重なりありとする

_TAG_RE = re.compile(r"\s*\[(?:S\d+|\d+(?:\.\d+)?)\]\s*")
_SEGMENT_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]\s*\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S)


def is_moss(model_name: str) -> bool:
    """MOSS-Transcribe-Diarize か。リポジトリ名か、それを置いたフォルダの名前で判断する。"""
    return Path(model_name.rstrip("/\\")).name == Path(MOSS_MODEL).name


def strip_tags(text: str) -> str:
    """出力から話者ラベルと時刻を取り除いて文章をつなげる。"""
    return _TAG_RE.sub("", text).strip()


@dataclass
class MossSegment:
    start: float
    end: float
    speaker: str
    text: str


def parse_segments(text: str) -> list[MossSegment]:
    """「[開始][S01]文章[終了]」の並びを読み取る。形の崩れた部分は捨てる。"""
    out = []
    for a, spk, body, b in _SEGMENT_RE.findall(text):
        start, end = float(a), float(b)
        if end > start:
            out.append(MossSegment(start, end, spk, strip_tags(body)))
    return out


class MossModel:
    """モデルを読み込み、音声と指示から文章を生成する。"""

    def __init__(self, model_name: str = MOSS_MODEL, log: Callable[[str], None] = print):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        revision = MOSS_REVISION if model_name == MOSS_MODEL else None
        if not Path(model_name).is_dir():
            log(i18n.t("moss.MossModel.__init__.1", model_name=model_name))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, trust_remote_code=True, dtype=self.dtype, attn_implementation="sdpa",
        ).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name, revision=revision, trust_remote_code=True)

    def generate(self, audio: np.ndarray, prompt: str, max_new_tokens: int,
                 on_token: Callable[[int], None] | None = None) -> tuple[str, float | None]:
        """(生成した文章, 1 トークンあたりの平均対数確率) を返す。

        on_token は生成したトークンの数を受け取る。中断するときはそこで Cancelled を投げる。
        """
        torch = self.torch
        messages = [{"role": "user", "content": [{"type": "audio", "audio": ""}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        audio_kwargs = {"device": str(self.device)} if self.device.type == "cuda" else {}
        inputs = self.processor(text=text, audio=[audio.astype(np.float32)], audio_kwargs=audio_kwargs,
                                return_tensors="pt").to(self.device)
        n = int(inputs["attention_mask"][0].sum())
        kwargs = {}
        if on_token is not None:
            kwargs["streamer"] = _TokenCounter(on_token)
        autocast = (torch.amp.autocast("cuda", dtype=self.dtype) if self.device.type == "cuda"
                    else torch.no_grad())
        with torch.inference_mode(), autocast:
            out = self.model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"], audio_feature_lengths=inputs["audio_feature_lengths"],
                audio_chunk_mapping=inputs["audio_chunk_mapping"], max_new_tokens=max_new_tokens,
                do_sample=False, output_scores=True, return_dict_in_generate=True, **kwargs,
            )
            scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        generated = self.processor.tokenizer.decode(out.sequences[0][n:], skip_special_tokens=True)
        logprob = float(scores[0].float().mean()) if scores.numel() else None
        return generated, logprob

    def transcribe(self, audio: np.ndarray) -> tuple[str, float | None]:
        """区間の音声を文字起こしし、話者ラベルを除いた文章を返す。"""
        text, logprob = self.generate(audio, TRANSCRIBE_PROMPT, TRANSCRIBE_MAX_NEW_TOKENS)
        return strip_tags(text), logprob

    def close(self) -> None:
        del self.model, self.processor


class _TokenCounter:
    """generate の streamer として、生成したトークンの数を知らせる。最初に渡される指示の分は数えない。"""

    def __init__(self, on_token: Callable[[int], None]):
        self.on_token = on_token
        self.count = 0
        self.prompt_seen = False

    def put(self, value) -> None:
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        self.count += int(value.numel())
        self.on_token(self.count)

    def end(self) -> None:
        pass


def split_windows(rms_db: np.ndarray, total: float, hop: float) -> list[tuple[float, float]]:
    """音声を WINDOW 秒前後の窓に分ける。区切りは目安の手前 WINDOW_SEARCH 秒の中で音の最も小さい位置にする。"""
    windows = []
    start = 0.0
    while total - start > WINDOW + WINDOW_SEARCH / 2:
        lo, hi = int((start + WINDOW - WINDOW_SEARCH) / hop), int((start + WINDOW) / hop)
        cut = (lo + int(np.argmin(rms_db[lo:hi]))) * hop
        windows.append((start, cut))
        start = cut
    windows.append((start, total))
    return windows


def mark_overlaps(turns: list[Turn]) -> None:
    """別の発話と大きく重なっている発話に、重なりありの印を付ける。

    pyannote は重なりを別に出すが、このモデルは重なった発話をそれぞれの時刻で出すだけなので、
    発話どうしの時刻の重なりから判断する。
    """
    turns.sort(key=lambda t: t.start)
    for i, t in enumerate(turns):
        covered = 0.0
        for o in turns[max(0, i - 8):i + 8]:
            if o is not t:
                covered += max(0.0, min(t.end, o.end) - max(t.start, o.start))
        t.overlap = covered > OVERLAP_RATIO * (t.end - t.start)


def diarize(model: MossModel, wav: np.ndarray, rms_db: np.ndarray, hop: float, ctx: TaskContext,
            base: float, span: float) -> list[Turn]:
    """音声全体を窓に分けて話者分離し、発話の一覧を返す。

    話者ラベルは窓ごとに付け直されるので、窓の番号を付けて「W03-S01」のようにする。窓をまたいだ
    同じ人のラベルはつながらないが、似た声の判定は発話ごとの埋め込みで行うので、判定には影響しない。
    進捗は全体の base から base + span の範囲で知らせる。
    """
    total = len(wav) / SR
    windows = split_windows(rms_db, total, hop)
    turns: list[Turn] = []
    for k, (a, b) in enumerate(windows):
        ctx.check()
        ctx.progress(base + span * k / len(windows), i18n.t("moss.diarize.1", v=k + 1, n=len(windows)))
        i0, i1 = int(a / hop), int(b / hop)
        if i1 <= i0 or float(np.max(rms_db[i0:i1])) < SILENT_DB:
            continue  # 処理対象の範囲の外などで、声がない
        limit = int((b - a) * TOKENS_PER_SECOND) + 64

        def on_token(n: int, k=k, limit=limit) -> None:
            ctx.check()
            ctx.progress(base + span * (k + min(1.0, n / (limit / 2))) / len(windows),
                         i18n.t("moss.diarize.on_token.1", v=k + 1, n=len(windows)))

        text, _ = model.generate(wav[int(a * SR):int(b * SR)], DIARIZE_PROMPT, limit, on_token)
        for s in parse_segments(text):
            start, end = a + s.start, min(b, a + s.end)
            if end > start:
                turns.append(Turn(start=round(start, 3), end=round(end, 3), speaker=f"W{k + 1:02d}-{s.speaker}",
                                  text=s.text))
    mark_overlaps(turns)
    return turns


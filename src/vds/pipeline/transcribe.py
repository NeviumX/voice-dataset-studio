"""工程 4: 切り抜き区間の文字起こし。

Whisper 系のモデルを CTranslate2 形式にして faster-whisper で動かす。
区間ごとに 30 秒以内の音声を渡すので、長尺用の分割処理は使わない。
kotoba-whisper はタイムスタンプなしで推論すると文頭の一文を落とすことがあるので、
タイムスタンプ付きで推論する。

既定のモデルは kotoba-whisper-v2.2。v2.2 の認識モデルの重みは v2.0 と同じで、v2.2 で加わったのは
文字起こし後の句読点の付与と話者分離である。このツールでは句読点の付与だけを、v2.2 と同じ
句読点モデルと同じ規則で行う。v2.2 は Transformers 形式でしか配布されていないので、
初回に CTranslate2 形式へ変換してキャッシュする。

MOSS-Transcribe-Diarize も選べる。moss.py で Transformers を使って動かし、
出力の話者ラベルは取り除いて文章だけを使う。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from ..audio_utils import load_audio
from ..config import cache_dir
from ..project import Project, Segment, Video
from .base import TaskContext, free_gpu
from .moss import MOSS_MODEL, MossModel, is_moss
from .. import i18n

SR = 16000

ASR_MODELS = [
    ("kotoba-tech/kotoba-whisper-v2.2", "transcribe.module.1"),
    ("kotoba-tech/kotoba-whisper-v2.0-faster", "transcribe.module.2"),
    ("deepdml/faster-whisper-large-v3-turbo-ct2", "transcribe.module.3"),
    ("large-v3", "transcribe.module.4"),
    (MOSS_MODEL, "transcribe.module.5"),
]

PUNCTUATION_MODES = [
    ("fill", "transcribe.module.6"),
    ("missing", "transcribe.module.7"),
    ("off", "transcribe.module.8"),
]

# kotoba-whisper-v2.2 のパイプラインが使う句読点モデル
PUNCTUATOR_MODEL = "1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase"
_JA_PUNCTUATIONS = ["!", "?", "、", "。"]
_ANY_PUNCT = "、。,.!?！？"
_SENTENCE_END_RE = re.compile(r"(?<=[。．.!?！？])")

# faster-whisper が名前だけで読み込めるモデル
_FASTER_WHISPER_ALIASES = {
    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v1", "large-v2",
    "large-v3", "large", "distil-large-v2", "distil-medium.en", "distil-small.en", "distil-large-v3",
    "large-v3-turbo", "turbo",
}


def ct2_cache_dir() -> Path:
    return cache_dir("ct2")


def resolve_model(name: str, log: Callable[[str], None] = print) -> str:
    """faster-whisper で読み込める形にする。

    ローカルのフォルダ、faster-whisper の別名、CTranslate2 形式のリポジトリはそのまま返す。
    Transformers 形式の Whisper のリポジトリは、初回に CTranslate2 形式へ変換してキャッシュの場所を返す。
    """
    if Path(name).is_dir() or name in _FASTER_WHISPER_ALIASES:
        return name
    cached = ct2_cache_dir() / name.replace("/", "--")
    if (cached / "model.bin").exists():
        return str(cached)
    from huggingface_hub import list_repo_files

    files = set(list_repo_files(name))
    if "model.bin" in files:
        return name
    log(i18n.t("transcribe.resolve_model.1", name=name))
    from ctranslate2.converters import TransformersConverter

    tmp = cached.with_name(cached.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if f in files]
    TransformersConverter(name, copy_files=copy, low_cpu_mem_usage=True).convert(str(tmp), quantization="float16")
    tmp.rename(cached)
    log(i18n.t("transcribe.resolve_model.2", cached=cached))
    return str(cached)


def _reuse_tokenizer(model) -> None:
    """punctuators の推論で、読み込み済みの SentencePiece を使い回すようにする。

    punctuators 0.0.5 は infer を呼ぶたびに SentencePiece のモデルをファイルから読み直す。
    これに 1 回 0.36 秒ほどかかり、推論そのものの 0.015 秒よりずっと長い。区間ごとに句読点を
    付けると文字起こしの時間の大半を占めていたので、モデルが持っている読み込み済みのものを渡す。
    punctuators の版は pyproject.toml で固定しているので、内部の作りに合わせて置き換えている。
    """
    from punctuators.data.infer_dataset import TextInferenceDataset, TokenBatchSampler
    from torch.utils.data import DataLoader, Dataset

    class _Dataset(TextInferenceDataset):
        def __init__(self, texts, batch_size_tokens, max_length, overlap):
            Dataset.__init__(self)
            self._spe_model = model._tokenizer
            self._segments = self._tokenize_inputs(texts=texts, max_len=max_length, overlap=overlap)
            self._sampler = TokenBatchSampler(segments=self._segments, batch_size_tokens=batch_size_tokens)

    def setup_dataloader(texts, batch_size_tokens, overlap, num_workers=0):
        ds = _Dataset(texts, batch_size_tokens, model._max_len, overlap)
        return DataLoader(dataset=ds, num_workers=0, collate_fn=ds.collate_fn, batch_sampler=ds.sampler)

    model._setup_dataloader = setup_dataloader


class Punctuator:
    """kotoba-whisper-v2.2 のパイプラインと同じ方法で句読点を付ける。

    missing は v2.2 と同じで、!?、。 のどれかが 1 つでもある文はそのまま返す。そのため
    「あれ?これって宿の方向だ戻るつもりかな」の後半のように、一部だけ句読点のない文が残る。
    fill は文末の記号で文を区切り、句読点が 1 つもない部分にだけ句読点を付ける。
    既存の句読点は消さない。消してから付け直すと「あれ?これって」が「あれこれって」になるように、
    元の区切りが失われることがあったため。
    """

    def __init__(self, mode: str = "missing"):
        from punctuators.models import PunctCapSegModelONNX

        self.mode = mode
        self.model = PunctCapSegModelONNX.from_pretrained(PUNCTUATOR_MODEL)
        _reuse_tokenizer(self.model)

    def punctuate(self, text: str) -> str:
        if self.mode == "off" or not text.strip():
            return text
        if self.mode == "fill":
            parts = [p for p in _SENTENCE_END_RE.split(text) if p]
            return "".join(p if any(c in p for c in _ANY_PUNCT) else self._infer(p) for p in parts)
        if any(p in text for p in _JA_PUNCTUATIONS):
            return text
        return self._infer(text)

    def _infer(self, text: str) -> str:
        if not text.strip():
            return text
        out = "".join(self.model.infer([text])[0])
        if "unk" in out.lower():
            return text
        return out


class Transcriber:
    """区間の音声を文字起こしし、設定に従って句読点を補う。

    Whisper 系のモデルは faster-whisper で、MOSS-Transcribe-Diarize は Transformers で動かす。
    """

    def __init__(self, model_name: str, punctuation: str = "missing", log: Callable[[str], None] = print):
        import torch  # noqa: F401  torch の CUDA DLL を先に読み込ませる

        self.moss = is_moss(model_name)
        if self.moss:
            self.model = MossModel(model_name, log)
        else:
            from faster_whisper import WhisperModel

            path = resolve_model(model_name, log)
            try:
                self.model = WhisperModel(path, device="cuda", compute_type="float16")
            except Exception:
                self.model = WhisperModel(path, device="cpu", compute_type="int8")
        self.punctuator = Punctuator(punctuation) if punctuation != "off" else None

    def transcribe(self, audio: np.ndarray, beam_size: int = 5, initial_prompt: str = "") -> tuple[str, float | None]:
        if len(audio) < int(0.2 * SR):
            return "", None
        if self.moss:
            text, logprob = self.model.transcribe(audio)
        else:
            text, logprob = self._transcribe_whisper(audio, beam_size, initial_prompt)
        if self.punctuator is not None:
            text = self.punctuator.punctuate(text)
        return text, logprob

    def _transcribe_whisper(self, audio: np.ndarray, beam_size: int, initial_prompt: str) -> tuple[str, float | None]:
        segments, _ = self.model.transcribe(
            audio.astype(np.float32), language="ja", task="transcribe", beam_size=beam_size,
            condition_on_previous_text=False, vad_filter=False, without_timestamps=False,
            initial_prompt=initial_prompt or None,
        )
        texts, logps = [], []
        for s in segments:
            texts.append(s.text.strip())
            logps.append(s.avg_logprob)
        return "".join(texts), (float(np.mean(logps)) if logps else None)

    def close(self) -> None:
        if self.moss:
            self.model.close()
        del self.model
        self.punctuator = None
        free_gpu()


def transcribe_segments(project: Project, targets: list[tuple[Video, list[Segment]]], ctx: TaskContext,
                        transcriber: Transcriber | None = None,
                        results: dict | None = None) -> dict[str, tuple[str, float | None]]:
    """区間 id ごとの (テキスト, 平均対数確率) を返す。

    results に辞書を渡すと、区間を 1 つ文字起こしするたびに書き込む。中断したときに、
    それまでの結果を呼び出し側で受け取るために使う。
    """
    s = project.settings
    total = sum(len(segs) for _, segs in targets)
    if results is None:
        results = {}
    if total == 0:
        return results
    own = transcriber is None
    if own:
        ctx.log(i18n.t("transcribe.transcribe_segments.1", asr_model=s.asr_model))
        transcriber = Transcriber(s.asr_model, s.asr_punctuation, ctx.log)
    done = 0
    try:
        for video, segs in targets:
            wav, _ = load_audio(project.vocals16k_path(video), mono=True)
            for seg in segs:
                ctx.check()
                a, b = int(seg.start * SR), int(seg.end * SR)
                results[seg.id] = transcriber.transcribe(wav[a:b], s.asr_beam_size, s.asr_initial_prompt)
                done += 1
                ctx.progress(done / total, f"{video.name} {done}/{total}")
            ctx.video_done(video.id, "transcribe")
    finally:
        if own:
            transcriber.close()
    return results

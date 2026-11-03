"""工程 2 の後半: 声と BGM・効果音を分離する。

python-audio-separator の Roformer 系モデルを GPU で動かす。
モデルの読み込みは時間がかかるので、1 つのモデルを読み込んだら全動画をまとめて処理する。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

from ..audio_utils import load_audio, save_audio, to_mono
from ..config import cache_dir
from ..project import Project, Video
from .base import TaskContext, free_gpu
from .. import i18n

ANALYSIS_SR = 16000

# UI に出すモデルの候補。(ファイル名, 説明)
VOCAL_MODELS = [
    ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "separate.module.1"),
    ("model_bs_roformer_ep_368_sdr_12.9628.ckpt", "BS-RoFormer viperx 1296"),
    ("vocals_mel_band_roformer.ckpt", "separate.module.2"),
    ("mel_band_roformer_kim_ft_unwa.ckpt", "Mel-Band RoFormer Kim FT unwa"),
    ("mel_band_roformer_kim_ft2_bleedless_unwa.ckpt", "separate.module.3"),
    ("bs_roformer_vocals_gabox.ckpt", "BS-RoFormer Vocals Gabox"),
]
DEREVERB_MODELS = [
    ("", "separate.module.4"),
    ("dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt", "separate.module.5"),
    ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "separate.module.6"),
]
DENOISE_MODELS = [
    ("", "separate.module.4"),
    ("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", "separate.module.7"),
    ("denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt", "separate.module.8"),
]

# 各段で残したいステムの名前
_KEEP_STEMS = {
    "vocals": ["vocals", "vocal"],
    "dereverb": ["noreverb", "no reverb", "dry"],
    "denoise": ["dry", "denoised", "no noise"],
}


def model_dir() -> Path:
    return cache_dir("separator-models")


def _pick_stem(files: list[Path], kind: str) -> Path:
    keys = _KEEP_STEMS[kind]
    for f in files:
        m = re.search(r"_\(([^)]*)\)", f.name)
        stem = (m.group(1) if m else f.stem).lower()
        if any(stem == k or stem.replace("_", " ") == k for k in keys):
            return f
    for f in files:
        if any(k in f.name.lower() for k in keys) and "instrumental" not in f.name.lower():
            return f
    raise RuntimeError(i18n.t("separate._pick_stem.1", kind=kind, v=[f.name for f in files]))


def _make_separator(project: Project, out_dir: Path):
    from audio_separator.separator import Separator

    s = project.settings
    return Separator(
        log_level=logging.WARNING,
        model_file_dir=str(model_dir()),
        output_dir=str(out_dir),
        output_format="WAV",
        use_autocast=s.use_autocast,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": max(1, s.separation_batch_size),
            "overlap": max(2, s.separation_overlap),
            "pitch_shift": 0,
        },
    )


class StageRunner:
    """1 つの分離モデルを読み込み、動画ごとに 1 段ぶんの分離をする。

    モデルの読み込みに時間がかかるので、1 つの段は全動画をこの 1 つのインスタンスで処理する。
    """

    def __init__(self, project: Project, kind: str, model: str):
        self.project = project
        self.kind = kind
        self.sep = _make_separator(project, project.root / "videos" / "_sep_work")
        self.sep.load_model(model_filename=model)

    def run(self, video: Video, src: Path) -> Path:
        work = self.project.video_dir(video) / f"_sep_{self.kind}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        self.sep.output_dir = str(work)
        if getattr(self.sep, "model_instance", None) is not None:
            self.sep.model_instance.output_dir = str(work)
        outputs = self.sep.separate(str(src))
        files = [Path(o) if Path(o).is_absolute() else work / o for o in outputs]
        return _pick_stem(files, self.kind)

    def close(self) -> None:
        del self.sep
        free_gpu()


SEPARATION_MODES = [
    ("vocals", "separate.module.9"),
    ("vocals_dialogue", "separate.module.10"),
    ("dialogue", "separate.module.11"),
]


def separation_stages(project: Project) -> list[tuple[str, str]]:
    """分離の段を (種類, モデル) の並びで返す。

    分離の方式に応じて、声の分離と BandIt v2 による台詞の取り出しを並べ、
    そのあとに残響除去とノイズ除去を必要に応じて続ける。
    """
    from .dialogue import DEFAULT_MODEL

    s = project.settings
    mode = s.separation_mode
    stages = []
    if mode in ("vocals", "vocals_dialogue"):
        stages.append(("vocals", s.separation_model))
    if mode in ("vocals_dialogue", "dialogue"):
        stages.append(("dialogue", DEFAULT_MODEL))
    if not stages:
        stages.append(("vocals", s.separation_model))
    if s.dereverb_model:
        stages.append(("dereverb", s.dereverb_model))
    if s.denoise_model:
        stages.append(("denoise", s.denoise_model))
    return stages


def make_runner(project: Project, kind: str, model: str, log=print):
    """段の種類に合ったモデルを読み込んで返す。BandIt v2 だけは audio-separator を使わない。"""
    if kind == "dialogue":
        from .dialogue import DialogueRunner

        return DialogueRunner(project, model, log)
    return StageRunner(project, kind, model)


EXCERPT_MARGIN = 0.3  # 範囲の前後に足す余白。分離モデルが端の音を正しく扱えるようにする
EXCERPT_GAP = 0.5  # 切り出した範囲どうしの間に入れる無音


def make_excerpt(project: Project, video: Video) -> tuple[Path, list[tuple[int, int, int]], int]:
    """処理対象の範囲だけを 1 つの wav につなげる。

    戻り値は (wav のパス, [(切り出し側の開始サンプル, 元の時間軸の開始サンプル, 長さ)], 元の長さのサンプル数)。
    分離した結果は finalize_vocals がこの対応表を使って元の時間軸に戻す。
    """
    import numpy as np

    data, sr = load_audio(project.audio_path(video))
    total = data.shape[0]
    gap = np.zeros((int(EXCERPT_GAP * sr), data.shape[1]), np.float32)
    parts, mapping, pos = [], [], 0
    for s, e in video.merged_ranges(total / sr):
        a = max(0, int((s - EXCERPT_MARGIN) * sr))
        b = min(total, int((e + EXCERPT_MARGIN) * sr))
        if mapping:
            parts.append(gap)
            pos += len(gap)
        parts.append(data[a:b])
        mapping.append((pos, a, b - a))
        pos += b - a
    path = project.video_dir(video) / "_excerpt.wav"
    save_audio(path, np.concatenate(parts) if parts else data[:0], sr, subtype="FLOAT")
    return path, mapping, total


def finalize_vocals(project: Project, video: Video, path: Path, stages: list[tuple[str, str]],
                    mapping: list[tuple[int, int, int]] | None = None, total: int | None = None) -> None:
    """最後の段の結果を vocals.wav と解析用の 16kHz モノラルにして、作業フォルダを消す。

    mapping があれば、切り出した範囲の結果を元の時間軸に戻し、範囲の外は無音にする。
    """
    data, sr = load_audio(path)
    if mapping is not None and total is not None:
        import numpy as np

        full = np.zeros((total, data.shape[1]), np.float32)
        for ex_start, tl_start, length in mapping:
            n = max(0, min(length, data.shape[0] - ex_start, total - tl_start))
            full[tl_start:tl_start + n] = data[ex_start:ex_start + n]
        data = full
        (project.video_dir(video) / "_excerpt.wav").unlink(missing_ok=True)
    save_audio(project.vocals_path(video), data, sr, subtype="PCM_16")
    mono16, _ = load_audio(project.vocals_path(video), mono=True, sr=ANALYSIS_SR)
    save_audio(project.vocals16k_path(video), mono16, ANALYSIS_SR, subtype="FLOAT")
    for kind, _ in stages:
        shutil.rmtree(project.video_dir(video) / f"_sep_{kind}", ignore_errors=True)
    clear_checkpoint(project, video)


CHECKPOINT_NAME = "_sep_progress.json"


def _source_key(project: Project, video: Video) -> dict:
    st = project.audio_path(video).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "ranges": [list(r) for r in video.ranges]}


def save_checkpoint(project: Project, video: Video, stages: list[tuple[str, str]], done: int, path: Path,
                    mapping: list[tuple[int, int, int]] | None, total: int | None) -> None:
    """分離を途中で中断しても続きから再開できるように、済んだ段と最後の段の結果を記録する。"""
    data = {"stages": [list(x) for x in stages[:done]], "path": str(path), "mapping": mapping, "total": total,
            "source": _source_key(project, video)}
    (project.video_dir(video) / CHECKPOINT_NAME).write_text(json.dumps(data), encoding="utf-8")


def load_checkpoint(project: Project, video: Video, stages: list[tuple[str, str]]):
    """続きから再開できるなら (済んだ段の数, その結果のパス, 対応表, 元の長さ) を返す。できなければ None。

    wav 化をやり直した、処理対象の範囲を変えた、分離の方式やモデルを変えた、のどれかに当たれば使わない。
    分離の段のうち先頭から一致する段までは使い回す。
    """
    f = project.video_dir(video) / CHECKPOINT_NAME
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        done = [tuple(x) for x in data["stages"]]
        path = Path(data["path"])
        if (not done or done != list(stages[:len(done)]) or not path.exists()
                or data["source"] != _source_key(project, video)):
            return None
        mapping = [tuple(m) for m in data["mapping"]] if data["mapping"] is not None else None
        return len(done), path, mapping, data["total"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def clear_checkpoint(project: Project, video: Video) -> None:
    (project.video_dir(video) / CHECKPOINT_NAME).unlink(missing_ok=True)


def separate_file(project: Project, src: Path, dst: Path, ctx: TaskContext) -> Path:
    """参照音声用。動画と同じ分離の方式で、1 ファイルだけ声を取り出す。"""
    work_video = Video(path=str(src), name=src.name, id=f"_ref_{dst.stem}")
    current = src
    try:
        for kind, model in separation_stages(project):
            runner = make_runner(project, kind, model, ctx.log)
            try:
                current = runner.run(work_video, current)
            finally:
                runner.close()
        data, sr = load_audio(current)
        save_audio(dst, to_mono(data), sr, subtype="FLOAT")
    finally:
        shutil.rmtree(project.video_dir(work_video), ignore_errors=True)
    return dst

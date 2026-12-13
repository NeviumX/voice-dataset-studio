"""工程 6: wav ファイル群とメタデータの書き出し。

出力の構成

    <out>/wavs/<prefix>_00001.wav     設定したサンプルレート / 16bit / モノラル
    <out>/<メタデータ>                 書き出しタブで選んだ出力先に合わせた形式。metadata.py に登録されている

設定でキャラクターごとにフォルダを分けるときは、書き出すのが 1 人でも <out>/<speaker>/ に書き出す。
分けないときは 1 つのデータセットにまとめ、speaker の列で区別する。
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from ..audio_utils import apply_fade, load_audio, normalize_loudness, peak_normalize_cap, to_mono
from ..project import Character, Project, Segment, Video
from .base import TaskContext
from .metadata import TARGETS, ClipRecord, target_formats, write_metadata
from .. import i18n


def export_targets(project: Project, characters: list[Character]) -> list[tuple[Video, Character, Segment]]:
    """書き出す区間を、キャラクター、動画、時刻の順に並べて返す。"""
    s = project.settings
    out = []
    for c in characters:
        for v in project.videos:
            for seg in sorted(v.segments_of(c.id), key=lambda x: x.start):
                if not seg.included:
                    continue
                if seg.duration < s.min_duration - 1e-6 or seg.duration > s.max_duration + 1e-6:
                    continue
                out.append((v, c, seg))
    return out


def _folder_names(characters: list[Character]) -> dict[str, str]:
    """キャラクターごとのフォルダ名。speaker からファイル名に使えない文字を除き、重なれば番号を付ける。"""
    out, used = {}, set()
    for c in characters:
        base = re.sub(r'[\\/:*?"<>|]+', "_", c.speaker).strip(" .") or "speaker"
        name, k = base, 2
        while name.lower() in used:
            name, k = f"{base}_{k}", k + 1
        used.add(name.lower())
        out[c.id] = name
    return out


def render_clip(project: Project, video: Video, seg: Segment) -> tuple[np.ndarray, int]:
    s = project.settings
    src = project.vocals_path(video) if s.export_source == "vocals" else project.audio_path(video)
    data, sr = load_audio(src, seg.start, seg.end)
    data = to_mono(data)
    if sr != s.export_sample_rate:
        data = soxr.resample(data, sr, s.export_sample_rate, quality="VHQ").astype(np.float32)
        sr = s.export_sample_rate
    data, _ = normalize_loudness(data, sr, s.export_lufs, peak=0.98)
    data = peak_normalize_cap(data, -1.0)
    data = apply_fade(data, sr, s.export_fade_ms)
    return data.astype(np.float32), sr


def export_dataset(project: Project, out_dir: Path, characters: list[Character], ctx: TaskContext) -> dict:
    """characters の区間を書き出す。キャラクターごとに分けるなら、1 人でも出力フォルダの中にフォルダを作る。"""
    s = project.settings
    target = TARGETS.get(s.export_target)
    if target is None:
        raise ValueError(i18n.t("export.export_dataset.1", export_target=s.export_target))
    targets = export_targets(project, characters)
    if not targets:
        raise ValueError(i18n.t("export.export_dataset.2"))
    out_dir = Path(out_dir)
    if s.export_split:
        names = _folder_names(characters)
        groups = [(out_dir / names[c.id], [t for t in targets if t[1] is c]) for c in characters]
        groups = [(d, g) for d, g in groups if g]
    else:
        groups = [(out_dir, targets)]

    records: list[ClipRecord] = []
    dirs, files = [], []
    done = 0
    for d, group in groups:
        wav_dir = d / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        for old in wav_dir.glob(f"{s.export_prefix}_*.wav"):
            old.unlink()
        part: list[ClipRecord] = []
        for k, (video, c, seg) in enumerate(group, 1):
            ctx.check()
            data, sr = render_clip(project, video, seg)
            name = f"{s.export_prefix}_{k:05d}.wav"
            buf = io.BytesIO()
            sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
            (wav_dir / name).write_bytes(buf.getvalue())
            part.append(ClipRecord(
                file_name=f"wavs/{name}",
                text=seg.text.strip(),
                speaker=c.speaker,
                caption=seg.caption.strip() or c.caption.strip(),
                style_caption=seg.style_caption.strip() or c.style_caption.strip(),
                duration=round(len(data) / sr, 3),
                sample_rate=sr,
                source=video.name,
                start=seg.start,
                end=seg.end,
                similarity=seg.similarity,
            ))
            done += 1
            ctx.progress(done / len(targets) * 0.9, f"{done}/{len(targets)}")
        ctx.progress(done / len(targets) * 0.9, i18n.t("export.export_dataset.3"))
        files += write_metadata(d, part, target_formats(target))
        records += part
        dirs.append(str(d))
    ctx.progress(1.0)
    return {
        "count": len(records),
        "seconds": sum(r.duration for r in records),
        "empty_text": sum(1 for r in records if not r.text),
        "dir": "\n".join(dirs),
        "files": sorted({f.name for f in files}),
    }

"""工程 2 の前半: 動画を wav にして音量をそろえる。プレビュー用の動画もここで作る。"""

from __future__ import annotations

from .. import media
from ..audio_utils import load_audio, normalize_loudness, save_audio
from ..project import Project, Video
from .base import TaskContext
from .. import i18n

WORK_SR = 44100  # 分離モデルの学習時サンプルレートに合わせる

# プレビュー用の動画の作り方。(保存する値, 表示名)
PREVIEW_VIDEO_MODES = [
    ("original", "convert.module.1"),
    ("slow_seek", "convert.module.2"),
    ("always", "convert.module.3"),
]


def wants_preview(mode: str, info: media.MediaInfo) -> bool:
    """設定と動画の種類から、プレビュー用の動画を作るかを決める。"""
    if not info.has_video:
        return False
    return mode == "always" or (mode == "slow_seek" and info.slow_seek)


def save_wave16k(project: Project, video: Video, data=None, sr: int | None = None) -> Path:
    """元の音声の 16kHz モノラルを、波形の表示用に保存する。data がなければ audio.wav から作る。"""
    import soxr

    from ..audio_utils import to_mono

    if data is None:
        data, sr = load_audio(project.audio_path(video))
    mono = soxr.resample(to_mono(data), sr, 16000).astype("float32")
    path = project.audio16k_path(video)
    save_audio(path, mono, 16000, subtype="FLOAT")
    return path


def convert_video(project: Project, video: Video, ctx: TaskContext) -> dict:
    s = project.settings
    info = media.probe(video.path)
    if not info.audio_streams:
        raise media.MediaError(i18n.t("convert.convert_video.1", name=video.name))
    stream = min(video.audio_stream, len(info.audio_streams) - 1)
    out = project.audio_path(video)
    raw = out.with_name("audio_raw.wav")

    ctx.log(i18n.t("convert.convert_video.2", name=video.name, label=info.audio_streams[stream].label()))
    media.extract_audio(video.path, raw, stream, video.channel_mode, WORK_SR, info.duration, info.has_video,
                        progress=lambda f: ctx.progress(f * 0.5, i18n.t("convert.convert_video.3")),
                        cancel=lambda: ctx.cancelled)
    ctx.check()

    data, sr = load_audio(raw)
    data, gain = normalize_loudness(data, sr, s.target_lufs)
    save_audio(out, data, sr, subtype="PCM_16")
    raw.unlink(missing_ok=True)
    save_wave16k(project, video, data, sr)
    ctx.log(i18n.t("convert.convert_video.4", name=video.name, target_lufs=s.target_lufs, gain=gain))
    ctx.progress(0.6, i18n.t("convert.convert_video.5"))

    has_video = info.has_video
    proxy = project.proxy_path(video)
    if not wants_preview(s.preview_video, info):
        # 前に作ったものが残っていると、確認画面はそちらを使うので消しておく
        proxy.unlink(missing_ok=True)
    else:
        ctx.log(i18n.t("convert.convert_video.6", name=video.name))
        media.make_proxy(video.path, proxy, stream, video.channel_mode, s.proxy_height,
                         info.duration, progress=lambda f: ctx.progress(0.6 + 0.4 * f, i18n.t("convert.convert_video.7")),
                         cancel=lambda: ctx.cancelled)
    ctx.progress(1.0)
    return {"duration": data.shape[0] / sr, "has_video": has_video, "audio_stream": stream}

"""ffmpeg / ffprobe まわりの処理。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from . import i18n

# TS は解析に時間がかかるストリームがあるので、読み込み量を多めにとる
_PROBE_ARGS = ["-analyzeduration", "20M", "-probesize", "100M"]
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class MediaError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise MediaError(i18n.t("media.ffmpeg_exe.1"))
    return exe


def ffprobe_exe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise MediaError(i18n.t("media.ffprobe_exe.1"))
    return exe


@dataclass
class AudioStreamInfo:
    index: int  # 音声ストリームの中での番号
    codec: str
    channels: int
    sample_rate: int
    language: str
    title: str

    def label(self) -> str:
        parts = [f"#{self.index}", self.codec, f"{self.channels}ch", f"{self.sample_rate}Hz"]
        if self.language:
            parts.append(self.language)
        if self.title:
            parts.append(self.title)
        return " / ".join(parts)


@dataclass
class MediaInfo:
    duration: float
    has_video: bool
    audio_streams: list[AudioStreamInfo]
    video_codec: str = ""
    interlaced: bool = False
    container: str = ""

    @property
    def slow_seek(self) -> bool:
        """動画プレーヤーでのシークが遅く、位置もずれやすい動画か。

        放送の TS に多い MPEG-2 のインターレース映像は、Qt の動画プレーヤーで再生を始めるまでに
        0.4〜0.9 秒かかり、音とのずれも残りやすい。インターレースの縞も解除されずに表示される。
        """
        return self.has_video and (self.interlaced or self.video_codec in ("mpeg2video", "mpeg1video")
                                   or "mpegts" in self.container)


def probe(path: str | Path) -> MediaInfo:
    cmd = [ffprobe_exe(), "-v", "error", *_PROBE_ARGS, "-show_format", "-show_streams", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         creationflags=_CREATE_NO_WINDOW)
    if res.returncode != 0:
        raise MediaError(i18n.t("media.probe.1", strip=res.stderr.strip()))
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    audio = []
    for s in streams:
        if s.get("codec_type") != "audio":
            continue
        tags = s.get("tags", {})
        audio.append(AudioStreamInfo(
            index=len(audio),
            codec=s.get("codec_name", "?"),
            channels=int(s.get("channels", 0) or 0),
            sample_rate=int(s.get("sample_rate", 0) or 0),
            language=tags.get("language", ""),
            title=tags.get("title", ""),
        ))
    has_video = any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0
                    for s in streams)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and s.get("disposition", {}).get("attached_pic", 0) == 0), {})
    return MediaInfo(duration=duration, has_video=has_video, audio_streams=audio,
                     video_codec=video.get("codec_name", ""),
                     interlaced=video.get("field_order", "progressive") not in ("progressive", "unknown", ""),
                     container=data.get("format", {}).get("format_name", ""))


def _channel_filter(channel_mode: str) -> str:
    # 地デジのデュアルモノは ffmpeg で L=主音声、R=副音声 のステレオとして出てくる
    if channel_mode == "left":
        return "pan=stereo|c0=c0|c1=c0"
    if channel_mode == "right":
        return "pan=stereo|c0=c1|c1=c1"
    return "aformat=channel_layouts=stereo"


def _audio_filter(channel_mode: str, sample_rate: int) -> str:
    # aresample の first_pts=0 で、音声が映像より遅れて始まる場合に先頭を無音で埋める。
    # これで wav の 0 秒とプロキシ動画の 0 秒がそろう。async=1 は途中の欠落も無音で埋める。
    return ",".join([
        _channel_filter(channel_mode),
        f"aresample={sample_rate}:async=1:first_pts=0",
    ])


_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")


def run_ffmpeg(args: list[str], duration: float, progress: Callable[[float], None] | None = None,
               cancel: Callable[[], bool] | None = None) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *args]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                            encoding="utf-8", errors="replace", creationflags=_CREATE_NO_WINDOW)
    tail: list[str] = []
    assert proc.stderr is not None
    buf = ""
    while True:
        ch = proc.stderr.read(256)
        if not ch:
            break
        buf += ch
        *lines, buf = re.split(r"[\r\n]", buf)
        for line in lines:
            if not line:
                continue
            tail.append(line)
            del tail[:-30]
            m = _TIME_RE.search(line)
            if m and progress and duration > 0:
                t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
                progress(min(1.0, t / duration))
        if cancel and cancel():
            proc.kill()
            proc.wait()
            raise InterruptedError(i18n.t("media.run_ffmpeg.1"))
    proc.wait()
    if proc.returncode != 0:
        raise MediaError(i18n.t("media.run_ffmpeg.2") + "\n".join(tail[-12:]))


def extract_audio(src: str | Path, dst: Path, audio_stream: int, channel_mode: str, sample_rate: int,
                  duration: float, has_video: bool = True, progress=None, cancel=None) -> None:
    """動画の音声を float32 の wav に書き出す。

    ffmpeg は実際に使うストリームだけで入力の開始時刻を決める。音声だけを取り出すと、
    映像より遅れて始まる音声の先頭が 0 秒になり、プレビュー動画とずれてしまう。
    そこで映像ストリームもコピーして捨てる出力に含め、開始時刻を映像と同じ基準にする。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = [
        *_PROBE_ARGS, "-fflags", "+discardcorrupt", "-i", str(src),
        "-map", f"0:a:{audio_stream}", "-vn", "-sn", "-dn",
        "-af", _audio_filter(channel_mode, sample_rate),
        "-c:a", "pcm_f32le", str(dst),
    ]
    if has_video:
        args += ["-map", "0:v:0", "-c:v", "copy", "-f", "null", "-"]
    run_ffmpeg(args, duration, progress, cancel)


def has_encoder(name: str) -> bool:
    res = subprocess.run([ffmpeg_exe(), "-hide_banner", "-encoders"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", creationflags=_CREATE_NO_WINDOW)
    return name in res.stdout


def make_proxy(src: str | Path, dst: Path, audio_stream: int, channel_mode: str, height: int,
               duration: float, progress=None, cancel=None) -> None:
    """プレビュー用の軽い H.264 動画を作る。

    TS の MPEG-2 インターレース映像はシークが遅く位置もずれやすいので、
    インターレース解除と縮小をして、キーフレーム間隔を短くした mp4 にする。
    NVENC が使えればそれでエンコードする。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"bwdif=mode=send_frame:deint=interlaced,scale=-2:'min({height},ih)',format=yuv420p"
    common_in = [*_PROBE_ARGS, "-fflags", "+discardcorrupt", "-i", str(src)]
    maps = ["-map", "0:v:0", "-map", f"0:a:{audio_stream}", "-sn", "-dn"]
    audio = ["-af", _audio_filter(channel_mode, 48000), "-c:a", "aac", "-b:a", "128k"]
    if has_encoder("h264_nvenc"):
        venc = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "30", "-b:v", "0",
                "-g", "12", "-bf", "0"]
    else:
        venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-g", "12", "-bf", "0"]
    args = [*common_in, *maps, "-vf", vf, *venc, *audio, "-movflags", "+faststart", str(dst)]
    try:
        run_ffmpeg(args, duration, progress, cancel)
    except MediaError:
        if venc[1] != "h264_nvenc":
            raise
        # ドライバや GPU の都合で NVENC が失敗したら CPU エンコードでやり直す
        venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-g", "12", "-bf", "0"]
        args = [*common_in, *maps, "-vf", vf, *venc, *audio, "-movflags", "+faststart", str(dst)]
        run_ffmpeg(args, duration, progress, cancel)

"""区間の試聴用プレーヤー。

QMediaPlayer は再生開始位置や停止位置の精度が粗いので、音声は sounddevice で
サンプル単位に正確に再生する。動画プレビューはこの再生位置に合わせて動かす。

音声の出力は 1 本のストリームを開いたままにし、出力のコールバックで音源から少しずつ読む。
音源の 16bit PCM の wav はメモリに対応付けるだけで全体を読み込まないので、長い動画でも
再生の開始や音源の切り替えに待ち時間がない。「分離後の声」と「元の音声」の切り替えは、
読み出す音源を差し替えるだけなので、音も動画も途切れない。

書き込んだ音が実際に鳴るまでには出力の遅延がある。再生位置は、出力装置が知らせる
「その音が鳴る時刻」から計算し、区間の終わりでは最後の音が鳴り終わってから止める。

Windows では WASAPI で出力する。PortAudio の既定の MME は出力の遅延が 180ms ほどあり、
再生ボタンを押してから音が鳴るまでワンテンポ遅れる。WASAPI なら 20ms ほどで済む。
WASAPI の共有モードは装置のサンプルレートでしか開けないので、Windows に変換させる設定で開く。
WASAPI を開けない環境では、既定の出力装置で開き直す。
"""

from __future__ import annotations

import atexit
import struct
import sys
import threading
import weakref
from pathlib import Path

import numpy as np
import soundfile as sf
# 終了時の後始末の順番を決めるため、_close_all_streams の登録より先に読み込んでおく
import sounddevice as sd
from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from .. import i18n

CHANNELS = 2

# 最後に開いた出力の方式。表示や調査のために残す
output_backend = ""
_wasapi_failed = False  # 一度開けなかったら、このセッションでは WASAPI を試さない
_open_streams: "weakref.WeakSet" = weakref.WeakSet()


@atexit.register
def _close_all_streams() -> None:
    """終了時に、開いたままの出力を閉じる。

    sounddevice は終了時に PortAudio の後始末をするので、そのあとで出力を閉じるとエラーになる。
    atexit は登録の逆順に呼ばれ、このモジュールは sounddevice より後に読み込まれるので、こちらが先に走る。
    """
    for stream in list(_open_streams):
        try:
            stream.abort()
            stream.close()
        except Exception:  # noqa: BLE001
            pass


def _open_output(samplerate: int, callback):
    """出力のストリームを開く。Windows では WASAPI を優先し、開けなければ既定の出力装置を使う。"""
    global output_backend, _wasapi_failed
    if sys.platform == "win32" and not _wasapi_failed:
        try:
            api = next(i for i, a in enumerate(sd.query_hostapis()) if a["name"] == "Windows WASAPI")
            device = sd.query_hostapis(api)["default_output_device"]
            if device < 0:
                raise RuntimeError(i18n.t("player._open_output.1"))
            stream = sd.OutputStream(device=device, samplerate=samplerate, channels=CHANNELS, dtype="float32",
                                     latency="low", callback=callback,
                                     extra_settings=sd.WasapiSettings(auto_convert=True))
            output_backend = f"WASAPI ({sd.query_devices(device)['name']})"
            _open_streams.add(stream)
            return stream
        except Exception:  # noqa: BLE001  WASAPI が使えない環境では既定の方式に戻す
            _wasapi_failed = True
    stream = sd.OutputStream(samplerate=samplerate, channels=CHANNELS, dtype="float32", callback=callback)
    api = sd.query_hostapis(sd.query_devices(kind="output")["hostapi"])["name"]
    output_backend = api
    _open_streams.add(stream)
    return stream


def _pcm16_memmap(path: Path) -> tuple[np.ndarray, int] | None:
    """16bit PCM の wav なら、音声データをメモリに対応付けて (frames, channels) の配列で返す。"""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            fmt = None
            while True:
                ch = f.read(8)
                if len(ch) < 8:
                    return None
                cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    tag, channels, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                    if tag == 0xFFFE and len(body) >= 26:
                        tag = struct.unpack("<H", body[24:26])[0]  # WAVE_FORMAT_EXTENSIBLE のサブフォーマット
                    fmt = (tag, channels, sr, bits)
                    if size % 2:
                        f.read(1)
                elif cid == b"data":
                    if fmt is None or fmt[0] != 1 or fmt[3] != 16:
                        return None
                    offset = f.tell()
                    channels, sr = fmt[1], fmt[2]
                    frames = size // (2 * channels)
                    data = np.memmap(path, dtype="<i2", mode="r", offset=offset, shape=(frames, channels))
                    return data, sr
                else:
                    f.seek(size + (size % 2), 1)
    except (OSError, struct.error, ValueError):
        return None


class _Source:
    """再生する音源。16bit PCM の wav はメモリに対応付け、それ以外は全体を読み込む。"""

    def __init__(self, path: Path):
        self.path = path
        mm = _pcm16_memmap(path)
        if mm is not None:
            self.data, self.sr = mm
            self.scale = 1.0 / 32768
        else:
            self.data, self.sr = sf.read(str(path), dtype="float32", always_2d=True)
            self.scale = 1.0
        self.frames = self.data.shape[0]

    def read(self, pos: int, n: int) -> np.ndarray:
        chunk = np.asarray(self.data[pos:pos + n], dtype=np.float32) * self.scale
        if chunk.shape[1] == 1:
            chunk = np.repeat(chunk, CHANNELS, axis=1)
        return chunk[:, :CHANNELS]

    def close(self) -> None:
        # Windows ではメモリに対応付けたファイルは書き換えられないので、使い終わったら手放す
        mm = getattr(self.data, "_mmap", None)
        self.data = None
        if mm is not None:
            mm.close()


class AudioPlayer(QObject):
    position = pyqtSignal(float)  # 再生中の時刻。ファイル先頭からの秒数
    started = pyqtSignal(float, float)
    stopped = pyqtSignal()
    paused = pyqtSignal(float)
    sounding = pyqtSignal(float)  # 再生や再開のあと、最初の音が実際に鳴り始めた。動画を動かし始める合図に使う

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(25)
        self._timer.timeout.connect(self._tick)
        self.loop = False
        self._lock = threading.Lock()
        self._stream = None
        self._sources: dict[Path, _Source] = {}
        self._src: _Source | None = None
        self._pos = 0  # 次にコールバックで読むフレーム
        self._end = 0  # 再生を止めるフレーム
        self._range = (0, 0)  # 最初に再生を指示された範囲。一時停止や音源の切り替えをはさんでもループはこの範囲で行う
        self._finished = False
        self._playing = False
        self._paused_at: float | None = None
        self._anchor: tuple[float, int] | None = None  # 直近に書き込んだ音の先頭が鳴る時刻と、そのフレーム
        self._from = 0  # 今回の再生を始めたフレーム。再生位置はこれより前にしない
        self._end_dac: float | None = None  # 区間の最後の音が鳴り終わる時刻
        self._first_dac: float | None = None  # 今回の再生で最初に書き込んだ音が鳴る時刻
        self._sounding_sent = False

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def is_paused(self) -> bool:
        return self._paused_at is not None

    # ---- 音源とストリーム
    def _source(self, path: Path) -> _Source:
        path = Path(path)
        src = self._sources.get(path)
        if src is None:
            src = _Source(path)
            self._sources[path] = src
        return src

    def _release_sources(self) -> None:
        for src in self._sources.values():
            src.close()
        self._sources.clear()
        self._src = None

    def _ensure_stream(self, sr: int) -> None:
        if self._stream is not None and int(self._stream.samplerate) != sr:
            self._close_stream()
        if self._stream is None:
            self._stream = _open_output(sr, self._callback)
        if not self._stream.active:
            self._stream.start()

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:  # noqa: BLE001  終了処理の失敗は無視する
                pass
            self._stream = None

    def _callback(self, outdata, frames, time_info, status) -> None:
        dac = float(time_info.outputBufferDacTime)
        with self._lock:
            src, pos, end = self._src, self._pos, self._end
            n = max(0, min(frames, end - pos, (src.frames - pos) if src else 0))
            if n:
                outdata[:n] = src.read(pos, n)
                self._anchor = (dac, pos)
                if self._first_dac is None:
                    self._first_dac = dac
            outdata[n:] = 0
            self._pos = pos + n
            if self._pos >= end or n < frames:
                if self.loop and src is not None:
                    self._pos = self._range[0]
                elif not self._finished:
                    self._finished = True
                    self._end_dac = dac + n / src.sr if (dac > 0 and src is not None) else None

    # ---- 操作
    def play(self, path: Path, start: float, end: float) -> None:
        src = self._source(path)
        a = int(max(0.0, start) * src.sr)
        b = min(src.frames, int(end * src.sr))
        if b <= a:
            return
        if self._stream is not None and self._stream.active:
            # 出力の待ち行列に残っている前の音を捨ててから、新しい区間を流す
            self._stream.abort()
        with self._lock:
            self._src, self._pos, self._end, self._range = src, a, b, (a, b)
            self._from, self._anchor, self._end_dac, self._first_dac = a, None, None, None
            self._finished = False
        self._sounding_sent = False
        self._paused_at = None
        self._ensure_stream(src.sr)
        self._playing = True
        self._timer.start()
        self.started.emit(a / src.sr, b / src.sr)

    def switch_source(self, path: Path) -> None:
        """再生する音源を切り替える。

        今の位置のまま読み出す音源だけを差し替えるので、音も動画も途切れない。
        一時停止中なら、再開したときに新しい音源で再生する。
        """
        if self._src is None or Path(path) == self._src.path:
            return
        new = self._source(path)
        with self._lock:
            old = self._src
            if new.sr != old.sr:
                # サンプルレートが違う音源へは、同じ時刻の位置に換算する
                self._pos = int(self._pos / old.sr * new.sr)
                self._end = min(new.frames, int(self._end / old.sr * new.sr))
                self._range = tuple(int(x / old.sr * new.sr) for x in self._range)
                self._from = int(self._from / old.sr * new.sr)
                self._anchor = None
            self._src = new
        if self._playing and new.sr != old.sr:
            self._ensure_stream(new.sr)

    def pause(self) -> None:
        """再生位置を覚えて止める。resume() で同じ位置から再生を続ける。"""
        if not self._playing:
            return
        t = self.current()
        if self._stream is not None:
            # stop() は待ち行列の音を鳴らし切るので、すぐ止まる abort() を使う
            self._stream.abort()
        with self._lock:
            self._pos = int(t * self._src.sr)
            self._anchor = None
        self._playing = False
        self._timer.stop()
        self._paused_at = t
        self.paused.emit(t)

    def resume(self) -> None:
        if self._paused_at is None or self._src is None:
            return
        if self._end - self._pos < int(0.02 * self._src.sr):
            self.stop()
            return
        self._paused_at = None
        with self._lock:
            self._finished = False
            self._from, self._anchor, self._end_dac, self._first_dac = self._pos, None, None, None
        self._sounding_sent = False
        self._ensure_stream(self._src.sr)
        self._playing = True
        self._timer.start()
        self.started.emit(self._pos / self._src.sr, self._end / self._src.sr)

    def stop(self) -> None:
        was = self._playing or self._paused_at is not None
        # 出力は開いたままにして、次の再生をすぐ始められるようにする。音だけをすぐ止める
        if self._stream is not None and self._stream.active:
            self._stream.abort()
        self._playing = False
        self._paused_at = None
        self._timer.stop()
        self._release_sources()
        if was:
            self.stopped.emit()

    def close(self) -> None:
        """再生を止め、出力も閉じる。プレーヤーを使い終わったときに呼ぶ。"""
        self.stop()
        self._close_stream()

    def current(self) -> float:
        """今鳴っている位置の秒数。

        直近に書き込んだ音の先頭が鳴る時刻と今の時刻の差から求める。出力装置が時刻を知らせない
        ときは、出力の遅延の分だけ読み出し位置から戻す。今回の再生の開始から区間の終わりの間に収める。
        """
        src = self._src
        if src is None:
            return 0.0
        if not self._playing or self._stream is None:
            return self._pos / src.sr
        with self._lock:
            anchor, pos, start, end = self._anchor, self._pos, self._from, self._end
        if anchor is not None and anchor[0] > 0:
            t = anchor[1] / src.sr + (float(self._stream.time) - anchor[0])
        else:
            t = pos / src.sr - float(self._stream.latency)
        return min(max(t, start / src.sr), end / src.sr)

    def _drained(self) -> bool:
        """区間の最後の音が鳴り終わったか。"""
        if self._stream is None:
            return True
        if self._end_dac is not None:
            return float(self._stream.time) >= self._end_dac
        return self.current() >= self._end / self._src.sr - 1e-3

    def _tick(self) -> None:
        if not self._sounding_sent and self._first_dac is not None and self._stream is not None \
                and (self._first_dac <= 0 or float(self._stream.time) >= self._first_dac):
            self._sounding_sent = True
            self.sounding.emit(self.current())
        if self._finished and self._drained():
            end = self._end / self._src.sr if self._src else 0.0
            self.position.emit(end)
            self.stop()
            return
        self.position.emit(self.current())

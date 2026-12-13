"""波形の表示に使う 16kHz モノラルの音声を、動画と音源ごとに読み込んで保持する。

保持するのは表示用に準備済みの (時刻, 振幅) の配列。準備は別スレッドで行うので、
波形の切り替えで画面や動画の再生が止まらない。

音源は「分離後の声」と「元の音声」の 2 種類。元の音声の 16kHz 版は wav 化のときに作るが、
それより前に作ったプロジェクトにはないので、初めて使うときに audio.wav から裏で作る。
読み込みは別スレッドで行い、終わったら loaded を出す。
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from ..audio_utils import load_audio
from ..project import Project, Video
from .common import Worker
from .waveform import WaveformView
from .. import i18n

VOCALS = "vocals"
ORIGINAL = "original"


def wave_path(project: Project, video: Video, kind: str):
    return project.vocals16k_path(video) if kind == VOCALS else project.audio16k_path(video)


class WaveStore(QObject):
    loaded = pyqtSignal(str, str)  # 動画 id, 音源の種類
    failed = pyqtSignal(str, str, str)  # 動画 id, 音源の種類, メッセージ

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._workers: dict[tuple[str, str], Worker] = {}

    def clear(self) -> None:
        self._cache.clear()

    def keep_only(self, video_id: str) -> None:
        """ほかの動画の波形を捨てて、メモリを空ける。"""
        for key in [k for k in self._cache if k[0] != video_id]:
            del self._cache[key]

    def _shared_x(self, video_id: str, n: int | None = None) -> np.ndarray | None:
        """同じ動画の別の音源の時刻の配列を返す。n を渡したときは長さも一致するものだけ。"""
        for (vid, _), (x, _) in self._cache.items():
            if vid == video_id and (n is None or len(x) == n):
                return x
        return None

    def get(self, project: Project, video: Video, kind: str, wait: bool = False):
        """準備済みなら (時刻, 振幅) を返す。まだなら裏で準備を始めて None を返す。

        wait が True なら、この場で準備して返す。動画を開いたときの最初の表示に使う。
        """
        key = (video.id, kind)
        if key in self._cache:
            return self._cache[key]
        path = wave_path(project, video, kind)
        if wait and path.exists():
            data, sr = load_audio(path, mono=True)
            self._cache[key] = WaveformView.prepare(data, sr, self._shared_x(video.id, len(data)))
            return self._cache[key]
        if key not in self._workers:
            self._start(project, video, kind)
        return None

    def preload(self, project: Project, video: Video, kind: str) -> None:
        """まだなければ裏で準備を始める。終わったら loaded を出す。"""
        self.get(project, video, kind)

    def _start(self, project: Project, video: Video, kind: str) -> None:
        key = (video.id, kind)

        def task(ctx):
            path = wave_path(project, video, kind)
            if not path.exists():
                if kind == VOCALS or not project.audio_path(video).exists():
                    raise FileNotFoundError(i18n.t("waves.WaveStore._start.task.1"))
                from ..pipeline.convert import save_wave16k

                save_wave16k(project, video)
            data, sr = load_audio(path, mono=True)
            return WaveformView.prepare(data, sr, shared)

        # 長さが同じなら WaveformView.prepare が使い回す
        shared = self._shared_x(video.id)

        w = Worker(task, self)
        w.key = key
        # lambda につなぐと、この WaveStore を破棄したあとに届いた結果でも呼ばれ、破棄したオブジェクトに触って
        # 例外になる。メソッドにつなげば、破棄したときに接続も切れる
        w.finished_ok.connect(self._on_worker_done)
        w.failed.connect(self._on_worker_failed)
        # 終わったスレッドは捨てる。finished_ok を受けた時点ではまだスレッドが動いていることがあるので、
        # QThread の finished を待ってから破棄する
        w.finished.connect(w.deleteLater)
        self._workers[key] = w
        w.start()

    def _on_worker_done(self, res) -> None:
        self._done(self.sender().key, res)

    def _on_worker_failed(self, msg: str, tb: str) -> None:
        self._fail(self.sender().key, msg)

    def _done(self, key, res) -> None:
        self._cache[key] = res
        self._workers.pop(key, None)
        self.loaded.emit(*key)

    def _fail(self, key, msg: str) -> None:
        self._workers.pop(key, None)
        self.failed.emit(key[0], key[1], msg)

    def wait(self, msecs: int = 3000) -> None:
        """裏で動いている読み込みが終わるのを待つ。

        _workers からは結果を受けた時点で外すが、スレッドはまだ終わりきっていないことがある。
        そのまま破棄すると異常終了するので、まだ破棄していないスレッドはすべて待つ。
        """
        for w in self.findChildren(Worker):
            w.wait(msecs)

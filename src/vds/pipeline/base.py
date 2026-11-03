from __future__ import annotations

import gc
from typing import Callable


class Cancelled(Exception):
    pass


class TaskContext:
    """処理側から UI へ進捗とログを伝えるための窓口。"""

    def __init__(self, progress: Callable[[float, str], None] | None = None,
                 log: Callable[[str], None] | None = None,
                 is_cancelled: Callable[[], bool] | None = None,
                 video_done: Callable[[str, str], None] | None = None):
        self._progress = progress or (lambda f, m: None)
        self._log = log or print
        self._is_cancelled = is_cancelled or (lambda: False)
        self._video_done = video_done or (lambda vid, step: None)
        self._base = 0.0
        self._span = 1.0
        self._label = ""

    def stage(self, index: int, count: int, label: str) -> None:
        """全体の中の index 番目 / count 個の段階に入る。progress() はこの範囲に割り当てられる。"""
        self._base = index / max(1, count)
        self._span = 1 / max(1, count)
        self._label = label
        self.progress(0.0)

    def span(self, start: float, end: float, label: str) -> None:
        """全体のうち start〜end の範囲に入る。progress() はこの範囲に割り当てられる。"""
        self._base = start
        self._span = end - start
        self._label = label
        self.progress(0.0)

    def progress(self, frac: float, msg: str = "") -> None:
        text = f"{self._label} {msg}".strip()
        self._progress(self._base + self._span * max(0.0, min(1.0, frac)), text)

    def log(self, msg: str) -> None:
        self._log(msg)

    def video_done(self, video_id: str, step: str) -> None:
        """動画 1 本の工程 step が済んだことを伝える。全体が終わる前に、済んだ動画を UI に示すために使う。"""
        self._video_done(video_id, step)

    @property
    def cancelled(self) -> bool:
        return self._is_cancelled()

    def check(self) -> None:
        if self._is_cancelled():
            raise Cancelled()


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

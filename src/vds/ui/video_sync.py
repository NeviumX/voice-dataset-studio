"""音の再生に動画を追従させる。確認画面と試聴のウィンドウで共通に使う。

元の動画をそのまま表示するときは、プレビュー用の軽い mp4 よりシークに時間がかかる。
1080p の H.264 では、シークしてから動画が動き出すまでに 0.1〜0.5 秒かかる。
シークの直後に位置のずれを見て直すと、そのシークでまた待たされて、動き出しがさらに遅れる。
そこで、次の 2 つでシークの回数を減らす。

- 再生を始めるとき、動画がすでにその位置で止まっていればシークし直さない。
  区間を選んだときや一時停止したときに、動画はその位置へ移してある。
- 動き出してからしばらくは、位置がずれていても直さない。Qt の動画プレーヤーは、
  遅れて動き出してもフレームを飛ばして自分で追いつく。
"""

from __future__ import annotations

import time

from PyQt6.QtMultimedia import QMediaPlayer

ALREADY_THERE_MS = 150  # 動画の位置がこれ以内なら、再生の開始でシークし直さない
RESYNC_MS = 200  # 再生中に音とこれ以上ずれたら、動画をシークし直す
RESYNC_GRACE = 1.5  # 再生を始めてからこの秒数は、ずれを直さずに動画が自分で追いつくのを待つ


class VideoSync:
    def __init__(self, media: QMediaPlayer):
        self.media = media
        self._started = 0.0

    def start(self, ms: int) -> None:
        """音が鳴り始めたときに呼ぶ。ms は音の位置に合わせた動画の位置。"""
        ms = max(0, ms)
        if abs(self.media.position() - ms) > ALREADY_THERE_MS:
            self.media.setPosition(ms)
        self.media.play()
        self._started = time.monotonic()

    def follow(self, ms: int) -> None:
        """再生中に音の位置が進むたびに呼ぶ。ずれが大きければ動画をシークし直す。"""
        if self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            return
        if time.monotonic() - self._started < RESYNC_GRACE:
            return
        if abs(self.media.position() - ms) > RESYNC_MS:
            self.media.setPosition(max(0, ms))

"""2. 入力・音声分離タブから開くポップアップウィンドウ。

どちらも確認画面のプレビューと同じく、上に動画、その下に再生ボタン、波形の順に並べる。

- SeparationPreviewDialog: 分離結果を、動画を見ながら試聴する。
- RangeDialog: 音声分離と話者抽出の対象にする時間の範囲を、動画を見ながら指定する。

参照音声タブから開く ReferencePreviewDialog だけは動画を持たず、波形と再生ボタンだけにする。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import media
from ..audio_utils import load_audio
from ..project import Project, Segment, Video
from .audio_player import AudioPlayer
from .common import ElidedLabel, Worker, fmt_time
from .video_sync import VideoSync
from .wave_store import ORIGINAL, VOCALS, WaveStore
from .waveform import WaveformView
from .. import i18n

WAVE_SR = 16000


class _PreviewBase(QDialog):
    """動画、再生ボタンの行、波形を縦に並べたウィンドウの共通部分。"""

    def __init__(self, parent, title: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 780)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        root = QVBoxLayout(self)
        self.split = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(self.split, 1)

        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(200)
        tv.addWidget(self.video_widget, 1)
        self.controls = QHBoxLayout()
        tv.addLayout(self.controls)
        self.split.addWidget(top)

        mid = QWidget()
        self.mid_layout = QVBoxLayout(mid)
        self.mid_layout.setContentsMargins(0, 0, 0, 0)
        self.wave = WaveformView()
        self.wave.setMinimumHeight(160)
        self.mid_layout.addWidget(self.wave, 1)
        self.split.addWidget(mid)
        self.split.setSizes([460, 220])
        self.root = root

    def add_button(self, label: str, fn, tip: str = "") -> QPushButton:
        b = QPushButton(label)
        b.clicked.connect(fn)
        if tip:
            b.setToolTip(tip)
        self.controls.addWidget(b)
        return b


# ==================================================================== 分離結果の試聴

class SeparationPreviewDialog(_PreviewBase):
    """分離後の声を動画と一緒に試聴する。音声は確認画面と同じく sounddevice で正確な位置から再生する。"""

    def __init__(self, parent, project: Project, video: Video):
        super().__init__(parent, i18n.t("preview.SeparationPreviewDialog.__init__.1", name=video.name))
        self.project = project
        self.video = video
        self.player = AudioPlayer(self)
        self.player.position.connect(self._on_position)
        self.player.stopped.connect(self._on_stopped)
        self.player.paused.connect(self._on_paused)
        # 音は出力の遅延のぶん遅れて鳴り始めるので、動画は音が鳴り始めてから動かす
        self.player.sounding.connect(self._on_sounding)
        self.media = QMediaPlayer(self)
        self.media.setVideoOutput(self.video_widget)
        self.video_sync = VideoSync(self.media)
        proxy = project.proxy_path(video)
        src = proxy if proxy.exists() else Path(video.path)
        if video.has_video:
            self.media.setSource(QUrl.fromLocalFile(str(src)))

        self.add_button(i18n.t("preview.SeparationPreviewDialog.__init__.2"), self.play_from_cursor, i18n.t("preview.SeparationPreviewDialog.__init__.3"))
        self.pause_btn = self.add_button(i18n.t("preview.SeparationPreviewDialog.__init__.4"), self.toggle_pause)
        self.add_button(i18n.t("preview.SeparationPreviewDialog.__init__.5"), self.player.stop)
        self.controls.addSpacing(12)
        self.src_vocals = QRadioButton(i18n.t("preview.SeparationPreviewDialog.__init__.6"))
        self.src_orig = QRadioButton(i18n.t("preview.SeparationPreviewDialog.__init__.7"))
        self.src_vocals.setChecked(True)
        # 再生中や一時停止中に切り替えたら、その位置から新しい音源で続ける
        self.src_vocals.toggled.connect(self._on_source_toggled)
        self.controls.addWidget(self.src_vocals)
        self.controls.addWidget(self.src_orig)
        self.controls.addStretch(1)
        self.pos_label = QLabel("--:--")
        self.pos_label.setMinimumWidth(90)
        self.controls.addWidget(self.pos_label)

        self.wave_label = ElidedLabel()
        self.mid_layout.addWidget(self.wave_label)
        self.waves = WaveStore(self)
        self.waves.loaded.connect(self._on_wave_loaded)
        self.waves.failed.connect(lambda vid, kind, msg: self.wave_label.setText(i18n.t("preview.SeparationPreviewDialog.__init__.8", msg=msg)))
        x, y = self.waves.get(project, video, VOCALS, wait=True)
        self.wave.add_wave(VOCALS, x, y, show=True)
        # 元の音声の波形も裏で準備し、非表示のまま載せておく。切り替えは表示の入れ替えだけで済む
        self.waves.preload(project, video, ORIGINAL)
        self._set_wave_label()
        self.wave.cursorMoved.connect(self._on_cursor)
        # 処理対象の範囲を指定していれば最初の範囲から、なければ動画の中ほどから表示する
        ranges = video.merged_ranges()
        length = float(x[-1]) if len(x) else 0.0
        start = ranges[0][0] if ranges else max(0.0, min(video.duration or length, length) / 2 - 10)
        self.wave.setXRange(max(0, start - 2), start + 28, padding=0)
        self.wave.set_cursor(start)

        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.button(QDialogButtonBox.StandardButton.Close).setText(i18n.t("preview.SeparationPreviewDialog.__init__.9"))
        close.rejected.connect(self.reject)
        self.root.addWidget(close)

    def _kind(self) -> str:
        return VOCALS if self.src_vocals.isChecked() else ORIGINAL

    def _set_wave_label(self, loading: bool = False) -> None:
        name = i18n.t("preview.SeparationPreviewDialog._set_wave_label.1") if self._kind() == VOCALS else i18n.t("preview.SeparationPreviewDialog._set_wave_label.2")
        self.wave_label.setText(i18n.t("preview.SeparationPreviewDialog._set_wave_label.3", name=name) if loading else
                                i18n.t("preview.SeparationPreviewDialog._set_wave_label.4", name=name))

    def _on_source_toggled(self, _checked: bool) -> None:
        # 音は今の位置のまま切り替え、波形は載せてある線の表示を入れ替える
        self.player.switch_source(self._source())
        kind = self._kind()
        if self.wave.has_wave(kind):
            self.wave.show_wave(kind)
        else:
            self.waves.preload(self.project, self.video, kind)
        self._set_wave_label(loading=not self.wave.has_wave(kind))

    def _on_wave_loaded(self, vid: str, kind: str) -> None:
        if vid != self.video.id:
            return
        self.wave.add_wave(kind, *self.waves.get(self.project, self.video, kind), show=kind == self._kind())
        self._set_wave_label()

    def _source(self) -> Path:
        return self.project.vocals_path(self.video) if self.src_vocals.isChecked() else self.project.audio_path(self.video)

    def play_from_cursor(self) -> None:
        t = self.wave.cursor_time()
        self.player.play(self._source(), t, t + 600)
        if self.video.has_video:
            self.media.setPosition(int(max(0.0, t + self.video.av_offset) * 1000))
            self.media.pause()

    def _on_sounding(self, t: float) -> None:
        if self.video.has_video and self.player.playing:
            self.video_sync.start(int((t + self.video.av_offset) * 1000))

    def toggle_pause(self) -> None:
        if self.player.playing:
            self.player.pause()
        elif self.player.is_paused:
            self.player.resume()  # 動画は音が鳴り始めたら _on_sounding で動かす

    def _on_position(self, t: float) -> None:
        self.wave.set_playhead(t)
        self.wave.ensure_visible(t)
        self.pos_label.setText(fmt_time(t))
        if self.video.has_video:
            self.video_sync.follow(int((t + self.video.av_offset) * 1000))

    def _on_paused(self, t: float) -> None:
        self.media.pause()
        self.wave.set_cursor(t)
        self.pause_btn.setText(i18n.t("preview.SeparationPreviewDialog._on_paused.1"))

    def _on_stopped(self) -> None:
        self.media.pause()
        self.wave.set_playhead(None)
        self.pause_btn.setText(i18n.t("preview.SeparationPreviewDialog._on_stopped.1"))

    def _on_cursor(self, t: float) -> None:
        self.pos_label.setText(fmt_time(t))
        if not self.player.playing and self.video.has_video:
            self.media.setPosition(int(max(0.0, t + self.video.av_offset) * 1000))
            self.media.pause()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Space:
            self.player.stop() if self.player.playing else self.play_from_cursor()
            return
        super().keyPressEvent(e)

    def done(self, r: int) -> None:
        self.player.close()
        self.media.stop()
        self.waves.wait()
        super().done(r)


# ==================================================================== 処理対象範囲の手動指定

class RangeDialog(_PreviewBase):
    """音声分離と話者抽出の対象にする範囲を指定する。

    wav 化の前でも使えるように、音声は動画ファイルから直接再生する。波形は表示用に 16kHz で
    取り出す。取り出し方は wav 化と同じなので、ここで指定した時刻は wav 化した後の時刻と一致する。
    """

    def __init__(self, parent, project: Project, video: Video):
        super().__init__(parent, i18n.t("preview.RangeDialog.__init__.1", name=video.name))
        self.project = project
        self.video = video
        self.duration = video.duration
        self.ranges: list[Segment] = [Segment(start=s, end=e) for s, e in video.merged_ranges()]
        self.active: Segment | None = None
        self._worker: Worker | None = None

        self.media = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.media.setAudioOutput(self.audio_out)
        self.media.setVideoOutput(self.video_widget)
        proxy = project.proxy_path(video)
        self.media.setSource(QUrl.fromLocalFile(str(proxy if proxy.exists() else video.path)))
        self.media.positionChanged.connect(self._on_position)
        self.media.playbackStateChanged.connect(self._on_state)

        self.add_button(i18n.t("preview.RangeDialog.__init__.2"), self.play_from_cursor, i18n.t("preview.RangeDialog.__init__.3"))
        self.pause_btn = self.add_button(i18n.t("preview.RangeDialog.__init__.4"), self.toggle_pause)
        self.add_button(i18n.t("preview.RangeDialog.__init__.5"), self.stop)
        self.controls.addStretch(1)
        self.pos_label = QLabel("--:--")
        self.pos_label.setMinimumWidth(90)
        self.controls.addWidget(self.pos_label)

        self.wave_status = ElidedLabel(i18n.t("preview.RangeDialog.__init__.6"))
        self.mid_layout.addWidget(self.wave_status)
        self.wave.cursorMoved.connect(self._on_cursor)
        self.wave.boundsEdited.connect(self._on_bounds_edited)
        self.wave.segmentClicked.connect(self._select_by_id)

        # 範囲の一覧と操作ボタン
        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([i18n.t("preview.RangeDialog.__init__.7"), i18n.t("preview.RangeDialog.__init__.8"), i18n.t("preview.RangeDialog.__init__.9")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_table_selection)
        bl.addWidget(self.table, 1)
        btns = QVBoxLayout()
        for label, fn, tip in [
            (i18n.t("preview.RangeDialog.__init__.10"), self.add_range, i18n.t("preview.RangeDialog.__init__.11")),
            (i18n.t("preview.RangeDialog.__init__.12"), lambda: self.set_bound(True), i18n.t("preview.RangeDialog.__init__.13")),
            (i18n.t("preview.RangeDialog.__init__.14"), lambda: self.set_bound(False), i18n.t("preview.RangeDialog.__init__.15")),
            (i18n.t("preview.RangeDialog.__init__.16"), self.invert_ranges, i18n.t("preview.RangeDialog.__init__.17")),
            (i18n.t("preview.RangeDialog.__init__.18"), self.delete_range, ""),
            (i18n.t("preview.RangeDialog.__init__.19"), self.clear_ranges, ""),
        ]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            if tip:
                b.setToolTip(tip)
            btns.addWidget(b)
        btns.addStretch(1)
        bl.addLayout(btns)
        self.split.addWidget(bottom)
        self.split.setSizes([400, 200, 160])

        self.summary = QLabel()
        self.root.addWidget(self.summary)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Cancel).setText(i18n.t("preview.RangeDialog.__init__.20"))
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.root.addWidget(box)

        self._refresh()
        self._load_wave()

    # ---- 波形
    def _wave_cache(self) -> Path:
        v = self.video
        return self.project.video_dir(v) / f"_wave16k_{v.audio_stream}_{v.channel_mode}.wav"

    def _load_wave(self) -> None:
        cache = self._wave_cache()
        v = self.video

        def task(ctx):
            if not cache.exists():
                info = media.probe(v.path)
                stream = min(v.audio_stream, max(0, len(info.audio_streams) - 1))
                tmp = cache.with_suffix(".tmp.wav")
                media.extract_audio(v.path, tmp, stream, v.channel_mode, WAVE_SR, info.duration, info.has_video,
                                    cancel=lambda: ctx.cancelled)
                tmp.replace(cache)
            data, sr = load_audio(cache, mono=True)
            return data, sr

        self._worker = Worker(task, self)
        self._worker.finished_ok.connect(self._on_wave_loaded)
        self._worker.failed.connect(lambda msg, tb: self.wave_status.setText(i18n.t("preview.RangeDialog._load_wave.1", msg=msg)))
        self._worker.start()

    def _on_wave_loaded(self, result) -> None:
        data, sr = result
        self.duration = len(data) / sr
        self.wave.set_audio(data, sr)
        self.wave_status.setText(i18n.t("preview.RangeDialog._on_wave_loaded.1"))
        if self.ranges:
            self._select(self.ranges[0])
        else:
            self.wave.setXRange(0, min(self.duration, 120), padding=0)
        self._refresh()

    # ---- 再生
    def _now(self) -> float:
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            return self.media.position() / 1000
        return self.wave.cursor_time()

    def play_from_cursor(self) -> None:
        self.media.setPosition(int(max(0.0, self.wave.cursor_time()) * 1000))
        self.media.play()

    def toggle_pause(self) -> None:
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            self.wave.set_cursor(self.media.position() / 1000)
        else:
            self.media.play()

    def stop(self) -> None:
        self.media.pause()
        self.wave.set_playhead(None)

    def _on_state(self, state) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.pause_btn.setText(i18n.t("preview.RangeDialog._on_state.1") if playing else i18n.t("preview.RangeDialog._on_state.2"))

    def _on_position(self, ms: int) -> None:
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.wave.set_playhead(ms / 1000)
            self.wave.ensure_visible(ms / 1000)
            self.pos_label.setText(fmt_time(ms / 1000))

    def _on_cursor(self, t: float) -> None:
        self.pos_label.setText(fmt_time(t))
        if self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            self.media.setPosition(int(max(0.0, t) * 1000))
            self.media.pause()

    # ---- 範囲の編集
    def _refresh(self) -> None:
        self.ranges.sort(key=lambda r: r.start)
        self.wave.set_segments(self.ranges)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for r in self.ranges:
            k = self.table.rowCount()
            self.table.insertRow(k)
            for c, text in enumerate([fmt_time(r.start), fmt_time(r.end), i18n.t("preview.RangeDialog._refresh.1", duration=r.duration)]):
                self.table.setItem(k, c, QTableWidgetItem(text))
            if self.active is r:
                self.table.selectRow(k)
        self.table.blockSignals(False)
        total = sum(r.duration for r in self.ranges)
        if self.ranges:
            self.summary.setText(i18n.t("preview.RangeDialog._refresh.2", n=len(self.ranges), v=total / 60))
        else:
            self.summary.setText(i18n.t("preview.RangeDialog._refresh.3"))

    def _select(self, r: Segment | None) -> None:
        self.active = r
        self.wave.set_active(r)
        self._refresh()

    def _select_by_id(self, rid: str) -> None:
        self._select(next((r for r in self.ranges if r.id == rid), None))

    def _on_table_selection(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._select(self.ranges[rows[0].row()])

    def add_range(self) -> None:
        t = max(0.0, self._now())
        end = min(t + 60.0, self.duration) if self.duration else t + 60.0
        if end - t < 1.0:
            t = max(0.0, end - 60.0)
        r = Segment(start=round(t, 2), end=round(end, 2))
        self.ranges.append(r)
        self._select(r)

    def set_bound(self, start: bool) -> None:
        if self.active is None:
            self.add_range()
            return
        t = round(self._now(), 2)
        if start:
            self.active.start = min(t, self.active.end - 0.5)
        else:
            self.active.end = max(t, self.active.start + 0.5)
        self._select(self.active)

    def _on_bounds_edited(self, a: float, b: float) -> None:
        if self.active is None:
            return
        a = max(0.0, a)
        b = min(b, self.duration) if self.duration else b
        if b - a >= 0.5:
            self.active.start, self.active.end = round(a, 2), round(b, 2)
        self._refresh()

    MIN_RANGE = 0.5  # 反転したときに、これより短い範囲は捨てる

    def invert_ranges(self) -> None:
        if not self.duration:
            QMessageBox.information(self, i18n.t("preview.RangeDialog.invert_ranges.1"), i18n.t("preview.RangeDialog.invert_ranges.2"))
            return
        if not self.ranges:
            QMessageBox.information(self, i18n.t("preview.RangeDialog.invert_ranges.1"), i18n.t("preview.RangeDialog.invert_ranges.3"))
            return
        merged = Video(path="", ranges=[[r.start, r.end] for r in self.ranges]).merged_ranges(self.duration)
        inverted, pos = [], 0.0
        for s, e in merged + [(self.duration, self.duration)]:
            if s - pos >= self.MIN_RANGE:
                inverted.append(Segment(start=round(pos, 2), end=round(s, 2)))
            pos = max(pos, e)
        if not inverted:
            QMessageBox.information(self, i18n.t("preview.RangeDialog.invert_ranges.1"), i18n.t("preview.RangeDialog.invert_ranges.4"))
            return
        self.ranges = inverted
        self._select(inverted[0])

    def delete_range(self) -> None:
        if self.active in self.ranges:
            self.ranges.remove(self.active)
            self._select(self.ranges[0] if self.ranges else None)

    def clear_ranges(self) -> None:
        self.ranges.clear()
        self._select(None)

    def result_ranges(self) -> list[list[float]]:
        v = Video(path="", ranges=[[r.start, r.end] for r in self.ranges])
        return [[round(s, 3), round(e, 3)] for s, e in v.merged_ranges(self.duration or None)]

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Space:
            self.toggle_pause() if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState \
                else self.play_from_cursor()
            return
        super().keyPressEvent(e)

    def done(self, r: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        self.media.stop()
        super().done(r)


# ==================================================================== 参照音声の試聴

def reference_preview_wav(project: Project, ref) -> Path:
    """参照音声を再生用の 16bit PCM の wav にして返す。

    参照音声は mp3 や動画などでも登録できるので、ffmpeg で変換し、元のファイルが新しくなるまで使い回す。
    """
    src = Path(ref.path)
    out = project.refs_dir / "_preview" / f"{ref.id}.wav"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    media.run_ffmpeg(["-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(out)], 0)
    return out


class ReferencePreviewDialog(QDialog):
    """参照音声の波形と再生ボタンだけのウィンドウ。"""

    def __init__(self, parent, project: Project, ref):
        super().__init__(parent)
        self.setWindowTitle(i18n.t("preview.ReferencePreviewDialog.__init__.1", name=ref.name))
        self.resize(900, 360)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.path = reference_preview_wav(project, ref)
        self.player = AudioPlayer(self)
        self.player.position.connect(self._on_position)
        self.player.paused.connect(self._on_paused)
        self.player.stopped.connect(self._on_stopped)

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        play = QPushButton(i18n.t("preview.ReferencePreviewDialog.__init__.2"))
        play.setToolTip(i18n.t("preview.ReferencePreviewDialog.__init__.3"))
        play.clicked.connect(self.play)
        controls.addWidget(play)
        self.pause_btn = QPushButton(i18n.t("preview.ReferencePreviewDialog.__init__.4"))
        self.pause_btn.setToolTip(i18n.t("preview.ReferencePreviewDialog.__init__.5"))
        self.pause_btn.clicked.connect(self.toggle_pause)
        controls.addWidget(self.pause_btn)
        stop = QPushButton(i18n.t("preview.ReferencePreviewDialog.__init__.6"))
        stop.setToolTip(i18n.t("preview.ReferencePreviewDialog.__init__.7"))
        stop.clicked.connect(self.stop)
        controls.addWidget(stop)
        controls.addStretch(1)
        self.pos_label = QLabel()
        self.pos_label.setMinimumWidth(160)
        controls.addWidget(self.pos_label)
        root.addLayout(controls)

        self.wave = WaveformView()
        self.wave.setMinimumHeight(180)
        self.wave.cursorMoved.connect(self._on_cursor)
        root.addWidget(self.wave, 1)
        root.addWidget(ElidedLabel(i18n.t("preview.ReferencePreviewDialog.__init__.8")))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.button(QDialogButtonBox.StandardButton.Close).setText(i18n.t("preview.ReferencePreviewDialog.__init__.9"))
        close.rejected.connect(self.reject)
        root.addWidget(close)

        data, _ = load_audio(self.path, mono=True, sr=WAVE_SR)
        self.duration = len(data) / WAVE_SR
        self.wave.set_audio(data, WAVE_SR)
        self.wave.setXRange(0, max(self.duration, 1.0), padding=0.01)
        self.wave.set_cursor(0.0)
        self._show_pos(0.0)

    def _show_pos(self, t: float) -> None:
        self.pos_label.setText(f"{fmt_time(t)} / {fmt_time(self.duration)}")

    def play(self) -> None:
        t = self.wave.cursor_time()
        if t >= self.duration - 0.05:
            t = 0.0
            self.wave.set_cursor(0.0)
        self.player.play(self.path, max(0.0, t), self.duration)
        self.pause_btn.setText(i18n.t("preview.ReferencePreviewDialog.play.1"))

    def toggle_pause(self) -> None:
        if self.player.playing:
            self.player.pause()
        elif self.player.is_paused:
            self.player.resume()
            self.pause_btn.setText(i18n.t("preview.ReferencePreviewDialog.toggle_pause.1"))
        else:
            self.play()

    def stop(self) -> None:
        self.player.stop()
        self._show_pos(self.wave.cursor_time())

    def _on_position(self, t: float) -> None:
        self.wave.set_playhead(t)
        self.wave.ensure_visible(t)
        self._show_pos(t)

    def _on_paused(self, t: float) -> None:
        self.wave.set_cursor(t)
        self._show_pos(t)
        self.pause_btn.setText(i18n.t("preview.ReferencePreviewDialog._on_paused.1"))

    def _on_stopped(self) -> None:
        self.wave.set_playhead(None)
        self.pause_btn.setText(i18n.t("preview.ReferencePreviewDialog._on_stopped.1"))

    def _on_cursor(self, t: float) -> None:
        # 再生中にクリックしたら、その位置から再生し直す
        if self.player.playing:
            self.player.play(self.path, max(0.0, t), self.duration)
        elif self.player.is_paused:
            self.player.stop()
        self._show_pos(t)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Space:
            self.toggle_pause()
            return
        super().keyPressEvent(e)

    def done(self, r: int) -> None:
        self.player.close()
        super().done(r)


def warn_needs_redo(parent, video: Video) -> bool:
    """wav 化済みの動画の範囲を変えるときに、やり直しが必要になることを確認する。"""
    if not (video.status.get("separate") or any(t.status.get("extract") for t in video.tracks.values())):
        return True
    msg = i18n.t("preview.warn_needs_redo.1")
    if any(t.edited for t in video.tracks.values()):
        msg += i18n.t("preview.warn_needs_redo.2")
    return QMessageBox.question(parent, i18n.t("preview.warn_needs_redo.3"), msg + i18n.t("preview.warn_needs_redo.4")) == QMessageBox.StandardButton.Yes


__all__ = ["SeparationPreviewDialog", "RangeDialog", "ReferencePreviewDialog", "warn_needs_redo"]

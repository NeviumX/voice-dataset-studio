"""工程 5: 結果の確認と修正。

区間一覧、動画プレビュー、波形、文字起こしの編集欄を 1 画面にまとめる。
区間はキャラクターごとにあり、上の選択で表示するキャラクターを切り替える。
動画は 1 本ずつ表示するほか、「全動画」で全動画の区間をまとめて並べられる。波形と動画の再生、区間の編集は、
選んでいる区間の動画に対して行う。
編集はすべて Undo / Redo できる。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QByteArray, QEvent, QItemSelectionModel, Qt, QTimer, QUrl
from PyQt6.QtGui import QKeyEvent, QKeySequence, QShortcut, QTextCursor, QUndoCommand, QUndoStack
from PyQt6.QtMultimedia import QMediaPlayer
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..audio_utils import load_audio, save_audio
from ..project import Reference, Segment, Video
from .audio_player import AudioPlayer
from .common import BaseTab, ElidedLabel, fmt_time, hint
from .segment_model import COLUMN_SAMPLES, C_NO, C_VIDEO, SegmentFilter, SegmentTableModel
from .video_sync import VideoSync
from .wave_store import ORIGINAL, VOCALS, WaveStore
from .waveform import WaveformView
from .. import i18n

ALL_VIDEOS = "*"  # 動画の選択で「全動画」を表す値
ALL_VIDEOS_LABEL = "review.module.1"

SHORTCUTS = [
    ("Space", "review.module.2"),
    ("Shift+Space", "review.module.3"),
    ("P", "review.module.4"),
    ("K", "review.module.5"),
    ("W / S", "review.module.6"),
    ("Q", "review.module.7"),
    ("R", "review.module.8"),
    ("[ / ]", "review.module.9"),
    ("C", "review.module.10"),
    ("M / E", "review.module.11"),
    ("N", "review.module.12"),
    ("T", "review.module.13"),
    ("Delete", "review.module.14"),
    ("Ctrl+F", "review.module.15"),
    ("Ctrl+Z / Ctrl+Y", "review.module.16"),
]


class SnapshotCommand(QUndoCommand):
    """区間リスト全体の前後の状態を持つ Undo 用コマンド。"""

    TEXT_ID = 1001

    def __init__(self, tab: "ReviewTab", video_id: str, char_id: str, before: list[Segment], after: list[Segment],
                 label: str, select: list[str], merge_key: str | None = None):
        super().__init__(label)
        self.tab = tab
        self.video_id = video_id
        self.char_id = char_id
        self.before = before
        self.after = after
        self.select_after = select
        self.select_before = list(tab.selected_ids())
        self.merge_key = merge_key

    def id(self) -> int:
        return self.TEXT_ID if self.merge_key else -1

    def mergeWith(self, other) -> bool:
        if (not isinstance(other, SnapshotCommand) or other.merge_key != self.merge_key
                or other.video_id != self.video_id or other.char_id != self.char_id):
            return False
        self.after = other.after
        return True

    def redo(self) -> None:
        self.tab.apply_snapshot(self.video_id, self.char_id, self.after, self.select_after)

    def undo(self) -> None:
        self.tab.apply_snapshot(self.video_id, self.char_id, self.before, self.select_before)


class SegmentTableView(QTableView):
    """日本語入力を使わない区間の一覧。日本語入力がオンのままでも、1 文字のショートカットが効くようにする。

    Qt の一覧は、現在のセルが編集できるセルに移ったときと、セルを直す入力欄を閉じたときに、日本語入力を
    受け付ける設定に戻す。そのままだと文字起こしの列を押したあとや直したあとは、押したキーを日本語入力の
    変換に取られるので、そのたびに外し直す。セルを直す入力欄では日本語を入力できる。
    """

    def _no_ime(self) -> None:
        self.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, False)

    def currentChanged(self, current, previous) -> None:
        super().currentChanged(current, previous)
        self._no_ime()

    def closeEditor(self, editor, hint) -> None:
        super().closeEditor(editor, hint)
        self._no_ime()

    def focusInEvent(self, e) -> None:
        self._no_ime()
        super().focusInEvent(e)


class ReviewTab(BaseTab):
    title = "review.ReviewTab.1"

    def __init__(self, main):
        super().__init__(main)
        # 波形と動画の再生、区間の編集に使う動画。全動画を並べているときは、選んでいる区間の動画
        self.video: Video | None = None
        self._all = False  # 全動画の区間を並べているか
        self._seg_video: dict[str, Video] = {}  # 一覧に並べた区間の id ごとの動画
        # 表示しているキャラクター。選択欄が変わってから表示を切り替えるまでの間も、前のキャラクターを指す
        self._char_id: str | None = None
        self.current_id: str | None = None
        self.undo = QUndoStack(self)
        self.undo.cleanChanged.connect(lambda clean: None if clean else self.mark_dirty())
        self.player = AudioPlayer(self)
        self.player.position.connect(self._on_play_position)
        self.player.stopped.connect(self._on_play_stopped)
        # 音は出力の遅延のぶん遅れて鳴り始めるので、動画は音が鳴り始めてから動かす
        self.player.sounding.connect(self._on_sounding)
        self.player.paused.connect(self._on_play_paused)
        self.player.started.connect(lambda *_: self.pause_btn.setText(i18n.t("review.ReviewTab.__init__.1")))
        self._transcriber = None
        self._transcriber_key: tuple[str, str] | None = None
        self.waves = WaveStore(self)
        self.waves.loaded.connect(self._on_wave_loaded)
        self.waves.failed.connect(self._on_wave_failed)

        self._build()
        self._build_shortcuts()

    # ------------------------------------------------------------ 画面構成
    def _build(self) -> None:
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # 左: 区間一覧
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.addWidget(QLabel(i18n.t("review.ReviewTab._build.1")))
        self.char_combo = QComboBox()
        self.char_combo.setToolTip(i18n.t("review.ReviewTab._build.2"))
        self.char_combo.currentIndexChanged.connect(self._on_character_changed)
        top.addWidget(self.char_combo)
        top.addWidget(QLabel(i18n.t("review.ReviewTab._build.3")))
        self.video_combo = QComboBox()
        self.video_combo.currentIndexChanged.connect(self._on_video_changed)
        top.addWidget(self.video_combo, 1)
        lv.addLayout(top)

        flt = QHBoxLayout()
        flt.addWidget(QLabel(i18n.t("review.ReviewTab._build.4")))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems([i18n.t(m) for m in SegmentFilter.MODES])
        self.filter_combo.currentIndexChanged.connect(self._apply_filter)
        flt.addWidget(self.filter_combo)
        flt.addWidget(QLabel(i18n.t("review.ReviewTab._build.5")))
        self.min_sim = QDoubleSpinBox()
        self.min_sim.setRange(0, 1)
        self.min_sim.setSingleStep(0.05)
        self.min_sim.setPrefix("≥ ")
        self.min_sim.valueChanged.connect(self._apply_filter)
        flt.addWidget(self.min_sim)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(i18n.t("review.ReviewTab._build.6"))
        self.search_edit.setToolTip(i18n.t("review.ReviewTab._build.7"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(120)
        self.search_edit.textChanged.connect(self._apply_filter)
        flt.addWidget(self.search_edit, 1)
        self.count_label = QLabel()
        flt.addWidget(self.count_label)
        lv.addLayout(flt)

        self.model = SegmentTableModel(self._on_cell_edit)
        self.proxy = SegmentFilter()
        self.proxy.setSourceModel(self.model)
        self.table = SegmentTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(C_NO, Qt.SortOrder.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self._setup_columns()
        self.table.selectionModel().currentRowChanged.connect(self._on_current_row)
        # W と S を上下の矢印キーとして扱う。_move_keys を参照
        self.table.installEventFilter(self)
        lv.addWidget(self.table, 1)

        btns = QGridLayout()
        actions = [
            (i18n.t("review.ReviewTab._build.8"), self.toggle_included), (i18n.t("review.ReviewTab._build.9"), self.review_next),
            (i18n.t("review.ReviewTab._build.10"), self.merge), (i18n.t("review.ReviewTab._build.11"), self.split_at_cursor),
            (i18n.t("review.ReviewTab._build.12"), self.add_at_cursor), (i18n.t("review.ReviewTab._build.13"), self.delete_selected),
            (i18n.t("review.ReviewTab._build.14"), self.retranscribe_selected), (i18n.t("review.ReviewTab._build.15"), self.add_to_reference),
        ]
        for k, (label, fn) in enumerate(actions):
            b = QPushButton(label)
            b.clicked.connect(fn)
            btns.addWidget(b, k // 4, k % 4)
        self.undo_btn = QPushButton(i18n.t("review.ReviewTab._build.16"))
        self.undo_btn.clicked.connect(self.undo.undo)
        self.redo_btn = QPushButton(i18n.t("review.ReviewTab._build.17"))
        self.redo_btn.clicked.connect(self.undo.redo)
        self.undo.canUndoChanged.connect(self.undo_btn.setEnabled)
        self.undo.canRedoChanged.connect(self.redo_btn.setEnabled)
        self.undo_btn.setEnabled(False)
        self.redo_btn.setEnabled(False)
        btns.addWidget(self.undo_btn, 2, 0)
        btns.addWidget(self.redo_btn, 2, 1)
        help_btn = QPushButton(i18n.t("review.ReviewTab._build.18"))
        help_btn.clicked.connect(self._show_shortcuts)
        btns.addWidget(help_btn, 2, 3)
        lv.addLayout(btns)
        split.addWidget(left)

        # 右: 動画、波形、編集欄
        right = QSplitter(Qt.Orientation.Vertical)
        vbox_w = QWidget()
        vb = QVBoxLayout(vbox_w)
        vb.setContentsMargins(0, 0, 0, 0)
        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(180)
        self.media = QMediaPlayer(self)
        self.media.setVideoOutput(self.video_widget)
        self.video_sync = VideoSync(self.media)
        vb.addWidget(self.video_widget, 1)

        tr = QHBoxLayout()
        for label, fn in [(i18n.t("review.ReviewTab._build.19"), lambda: self.play_segment(False)), (i18n.t("review.ReviewTab._build.20"), lambda: self.play_segment(True)),
                          (i18n.t("review.ReviewTab._build.21"), self.play_from_cursor)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            tr.addWidget(b)
        self.pause_btn = QPushButton(i18n.t("review.ReviewTab._build.22"))
        self.pause_btn.setToolTip(i18n.t("review.ReviewTab._build.23"))
        self.pause_btn.setMinimumWidth(96)
        self.pause_btn.clicked.connect(self.toggle_pause)
        tr.addWidget(self.pause_btn)
        b = QPushButton(i18n.t("review.ReviewTab._build.24"))
        b.clicked.connect(self.player.stop)
        tr.addWidget(b)
        tr.addStretch(1)
        vb.addLayout(tr)
        tr = QHBoxLayout()
        self.src_vocals = QRadioButton(i18n.t("review.ReviewTab._build.25"))
        self.src_orig = QRadioButton(i18n.t("review.ReviewTab._build.26"))
        self.src_vocals.setChecked(True)
        # 再生中や一時停止中に切り替えたら、その位置から新しい音源で続ける
        self.src_vocals.toggled.connect(self._on_source_toggled)
        tr.addWidget(self.src_vocals)
        tr.addWidget(self.src_orig)
        self.loop_check = QCheckBox(i18n.t("review.ReviewTab._build.27"))
        self.loop_check.toggled.connect(lambda v: setattr(self.player, "loop", v))
        tr.addWidget(self.loop_check)
        tr.addStretch(1)
        tr.addWidget(QLabel(i18n.t("review.ReviewTab._build.28")))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-5, 5)
        self.offset_spin.setDecimals(3)
        self.offset_spin.setSingleStep(0.01)
        self.offset_spin.setSuffix(" s")
        self.offset_spin.setToolTip(i18n.t("review.ReviewTab._build.29"))
        self.offset_spin.valueChanged.connect(self._on_offset_changed)
        tr.addWidget(self.offset_spin)
        self.pos_label = QLabel("--:--")
        self.pos_label.setMinimumWidth(90)
        tr.addWidget(self.pos_label)
        vb.addLayout(tr)
        right.addWidget(vbox_w)

        wave_w = QWidget()
        wv = QVBoxLayout(wave_w)
        wv.setContentsMargins(0, 0, 0, 0)
        self.wave = WaveformView()
        self.wave.boundsEdited.connect(self._on_bounds_edited)
        self.wave.cursorMoved.connect(self._on_cursor_moved)
        self.wave.segmentClicked.connect(self.select_segment)
        wv.addWidget(self.wave, 1)
        # 一覧と波形では日本語入力を使わない。日本語入力がオンのままだと、押したキーを入力の変換に取られて
        # 1 文字のショートカットが効かない。入力を受け付けないウィジェットにフォーカスがある間は、
        # Qt が日本語入力を止めるので、キーがそのまま届く。文字起こしなどの入力欄では日本語入力を使える
        for w in (self.table, self.wave, self.wave.viewport()):
            w.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, False)
        # 開始と終了の微調整を 1 行に並べる。刻み幅は左端のボタンで 100ms と 10ms を切り替える
        nudge = QHBoxLayout()
        self._step_group = QButtonGroup(self)
        self._step_group.setExclusive(True)
        for ms in (100, 10):
            b = QPushButton(f"{ms}ms")
            b.setCheckable(True)
            b.setFixedWidth(52)
            b.setToolTip(i18n.t("review.ReviewTab._build.30"))
            self._step_group.addButton(b, ms)
            nudge.addWidget(b)
        self._step_group.idClicked.connect(self._set_nudge_step)
        nudge.addSpacing(12)
        self._nudge_buttons: list[tuple[QPushButton, int]] = []
        for k, (title, to_cursor) in enumerate([(i18n.t("review.ReviewTab._build.31"), (i18n.t("review.ReviewTab._build.32"), self.set_start_to_cursor)),
                                               (i18n.t("review.ReviewTab._build.33"), (i18n.t("review.ReviewTab._build.34"), self.set_end_to_cursor))]):
            if k:
                nudge.addSpacing(12)
            nudge.addWidget(QLabel(title))
            for sign in (-1, 1):
                b = QPushButton()
                b.setFixedWidth(60)
                b.clicked.connect(lambda _, sign=sign, k=k: self._nudge_by(sign, k == 0))
                nudge.addWidget(b)
                self._nudge_buttons.append((b, sign))
            b = QPushButton(to_cursor[0])
            b.clicked.connect(to_cursor[1])
            nudge.addWidget(b)
        nudge.addStretch(1)
        wv.addLayout(nudge)
        step = config.get(self._STEP_KEY, 100)
        self._set_nudge_step(step if step in (100, 10) else 100)
        legend = QHBoxLayout()
        legend.addWidget(ElidedLabel(i18n.t("review.ReviewTab._build.35")), 1)
        help_btn = QPushButton("?")
        help_btn.setFixedWidth(28)
        help_btn.setToolTip(i18n.t("review.ReviewTab._build.36"))
        help_btn.clicked.connect(self._show_wave_help)
        legend.addWidget(help_btn)
        wv.addLayout(legend)
        right.addWidget(wave_w)

        ed = QWidget()
        ev = QVBoxLayout(ed)
        ev.setContentsMargins(0, 0, 0, 0)
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        ev.addWidget(self.info_label)
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText(i18n.t("review.ReviewTab._build.37"))
        self.text_edit.setMaximumHeight(90)
        self.text_edit.textChanged.connect(self._on_text_typed)
        ev.addWidget(self.text_edit)
        cap = QHBoxLayout()
        self.caption_label = QLabel(i18n.t("review.ReviewTab._build.38"))
        cap.addWidget(self.caption_label)
        self.caption_edit = QLineEdit()
        self.caption_edit.setPlaceholderText(i18n.t("review.ReviewTab._build.39"))
        self.caption_edit.textEdited.connect(self._on_caption_typed)
        cap.addWidget(self.caption_edit, 1)
        # Irodori-TTS v5 の Style キャプション。使う書き出し形式のときだけ出す
        self.style_label = QLabel(i18n.t("review.ReviewTab._build.41"))
        cap.addWidget(self.style_label)
        self.style_edit = QLineEdit()
        self.style_edit.setPlaceholderText(i18n.t("review.ReviewTab._build.42"))
        self.style_edit.textEdited.connect(self._on_caption_typed)
        cap.addWidget(self.style_edit, 1)
        ev.addLayout(cap)
        right.addWidget(ed)
        right.setSizes([380, 260, 140])
        split.addWidget(right)
        self.split = split
        self._split_restored = False
        split.splitterMoved.connect(lambda *_: config.set_value(
            self._SPLIT_KEY, bytes(split.saveState().toBase64()).decode("ascii")))

        # 全動画を並べているときに別の動画の区間を選んだら、波形と映像を少し遅れて切り替える。
        # 波形を描き直すと 1 秒ほどかかるので、W や S で続けて動画をまたいでも止まらず、最後の動画だけを描く
        self._view_timer = QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(120)
        self._view_timer.timeout.connect(self._load_video_view)

        self._text_timer = QTimer(self)
        self._text_timer.setSingleShot(True)
        self._text_timer.setInterval(600)
        self._text_timer.timeout.connect(self._commit_text)
        self._loading_editor = False
        self._applying = False

    _SPLIT_KEY = "review_splitter"
    _STEP_KEY = "review_nudge_step_ms"
    _HEADER_KEY = "review_table_header_v3"  # 列の並びを変えたら番号を上げ、古い保存値を使わないようにする

    def _setup_columns(self) -> None:
        """列の幅を設定する。

        どの列も手で幅を変えられるようにし、一番右の文字起こし列が残りの幅を受け取る。
        既定の幅は、見本の文字列と見出しの幅から、使っている描画スタイルとフォントに合わせて決める。
        変えた幅は保存し、次回の起動時にも使う。
        """
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        hh.setMinimumSectionSize(28)
        fm = self.table.fontMetrics()
        hfm = hh.fontMetrics()
        pad = 16
        for c, sample in COLUMN_SAMPLES.items():
            title = self.model.headerData(c, Qt.Orientation.Horizontal)
            hh.resizeSection(c, max(fm.horizontalAdvance(i18n.t(sample)), hfm.horizontalAdvance(title)) + pad)
        saved = config.get(self._HEADER_KEY)
        if saved:
            try:
                hh.restoreState(QByteArray.fromBase64(saved.encode("ascii")))
            except Exception:  # noqa: BLE001  壊れた保存値は無視して既定の幅を使う
                pass
        self._header_timer = QTimer(self)
        self._header_timer.setSingleShot(True)
        self._header_timer.setInterval(500)
        self._header_timer.timeout.connect(self._save_columns)
        hh.sectionResized.connect(lambda *_: self._header_timer.start())

    def _save_columns(self) -> None:
        state = self.table.horizontalHeader().saveState()
        config.set_value(self._HEADER_KEY, bytes(state.toBase64()).decode("ascii"))

    def _build_shortcuts(self) -> None:
        def sc(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            s.activated.connect(fn)

        sc("Space", lambda: self.player.stop() if self.player.playing else self.play_segment(False))
        sc("Shift+Space", lambda: self.play_segment(True))
        sc("P", self.play_from_cursor)
        sc("K", self.toggle_pause)
        sc("Q", self.toggle_included)
        sc("R", self.review_next)
        sc("[", self.set_start_to_cursor)
        sc("]", self.set_end_to_cursor)
        sc("C", self.split_at_cursor)
        sc("M", self.merge)
        sc("E", self.merge)
        sc("N", self.add_at_cursor)
        sc("T", self.retranscribe_selected)
        sc("Delete", self.delete_selected)
        sc("Ctrl+F", lambda: (self.search_edit.setFocus(), self.search_edit.selectAll()))
        # 同じキーを 2 つの QShortcut に割り当てると、Qt はどちらも実行しない。
        # Windows の標準のやり直しは Ctrl+Y なので、重複を除いてから登録する。
        undo_keys = {k.toString() for k in QKeySequence.keyBindings(QKeySequence.StandardKey.Undo)} | {"Ctrl+Z"}
        redo_keys = ({k.toString() for k in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo)}
                     | {"Ctrl+Y", "Ctrl+Shift+Z"}) - undo_keys
        for key in sorted(undo_keys):
            sc(key, self.undo.undo)
        for key in sorted(redo_keys):
            sc(key, self.undo.redo)

    WAVE_HELP = ("review.ReviewTab.2")

    def _show_wave_help(self) -> None:
        QMessageBox.information(self, i18n.t("review.ReviewTab._show_wave_help.1"), i18n.t(self.WAVE_HELP))

    MOVE_KEYS = {Qt.Key.Key_W: Qt.Key.Key_Up, Qt.Key.Key_S: Qt.Key.Key_Down}

    def eventFilter(self, obj, e) -> bool:
        if obj is self.table and e.type() == QEvent.Type.KeyPress and self._move_keys(e):
            return True
        return super().eventFilter(obj, e)

    def _move_keys(self, e: QKeyEvent) -> bool:
        """一覧で W と S を上下の矢印キーに置き換える。Shift を押していれば、矢印キーと同じく範囲を選択する。"""
        arrow = self.MOVE_KEYS.get(e.key())
        mods = e.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if arrow is None or mods not in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            return False
        QApplication.sendEvent(self.table, QKeyEvent(QEvent.Type.KeyPress, arrow, mods))
        return True

    def _show_shortcuts(self) -> None:
        QMessageBox.information(self, i18n.t("review.ReviewTab._show_shortcuts.1"), "\n".join(f"{k}\t{i18n.t(d)}" for k, d in SHORTCUTS))

    # ------------------------------------------------------------ プロジェクトと動画の切り替え
    def on_project_changed(self) -> None:
        self.player.stop()
        self.undo.clear()
        self.waves.clear()
        cur_char = self.char_id
        self.char_combo.blockSignals(True)
        self.char_combo.clear()
        for c in (self.project.characters if self.project else []):
            self.char_combo.addItem(c.name, c.id)
        self.char_combo.setCurrentIndex(max(0, self.char_combo.findData(cur_char)) if cur_char else 0)
        self.char_combo.blockSignals(False)
        self._char_id = self.char_combo.currentData()
        self._update_caption_row()
        cur = ALL_VIDEOS if self._all else (self.video.id if self.video else None)
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        if self.project and self.project.videos:
            self.video_combo.addItem("", ALL_VIDEOS)
            for v in self.project.videos:
                self.video_combo.addItem("", v.id)
            self._refresh_video_labels()
        # 初めて開いたときは、これまでどおり先頭の動画を表示する
        idx = self.video_combo.findData(cur) if cur else -1
        self.video_combo.setCurrentIndex(idx if idx >= 0 else min(1, self.video_combo.count() - 1))
        self.video_combo.blockSignals(False)
        self._on_video_changed()

    @property
    def char_id(self) -> str | None:
        return self._char_id

    def segments(self) -> list[Segment]:
        """表示しているキャラクターの、表示している動画の区間。"""
        if self.video is None or self.char_id is None:
            return []
        return self.video.segments_of(self.char_id)

    def video_of(self, seg_id: str) -> Video | None:
        """一覧に並べた区間の動画。"""
        return self._seg_video.get(seg_id)

    def _refresh_video_labels(self) -> None:
        """動画の選択肢に、採用した区間の数と区間の数を書く。全動画の項目には合計を書く。"""
        if not self.project:
            return
        inc = total = 0
        for i in range(self.video_combo.count()):
            v = self.project.find_video(self.video_combo.itemData(i))
            if v is None:
                continue
            segs = v.segments_of(self.char_id) if self.char_id else []
            n = sum(1 for x in segs if x.included)
            inc, total = inc + n, total + len(segs)
            self.video_combo.setItemText(i, f"{v.name}  ({n}/{len(segs)})")
        k = self.video_combo.findData(ALL_VIDEOS)
        if k >= 0:
            self.video_combo.setItemText(k, f"{i18n.t(ALL_VIDEOS_LABEL)}  ({inc}/{total})")

    def _on_character_changed(self) -> None:
        # 書きかけの文字起こしは、切り替える前のキャラクターの区間に保存する
        self._commit_text()
        self._char_id = self.char_combo.currentData()
        self._refresh_video_labels()
        self._on_video_changed()

    def _view_turns(self) -> list:
        """波形に表示する発話。表示しているキャラクターとの類似度を入れた写し。"""
        from ..pipeline.speaker import turns_for

        if self.video is None or self.char_id is None:
            return []
        return turns_for(self.video.turns, self.char_id, self.project.settings.segment_weight)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self._split_restored:
            return
        # 幅が決まるのは表示されてからなので、ここで左右の幅を決める。保存した幅があればそれを使う
        self._split_restored = True
        saved = config.get(self._SPLIT_KEY)
        if not (saved and self.split.restoreState(QByteArray.fromBase64(saved.encode("ascii")))):
            total = max(self.split.width(), 1000)
            self.split.setSizes([total // 2, total - total // 2])

    def _update_caption_row(self) -> None:
        """書き出し形式に合わせてキャプションの入力欄を出し分ける。

        キャプションを使わない形式では隠す。Style キャプションを使う形式では、キャプションを
        Voice キャプションと呼び、Style キャプションの入力欄を並べる。
        """
        from .tabs_pipeline import uses_caption, uses_style_caption

        show = uses_caption(self.project)
        style = show and uses_style_caption(self.project)
        self.caption_label.setVisible(show)
        self.caption_edit.setVisible(show)
        self.caption_label.setText(i18n.t("review.ReviewTab._build.40" if style else "review.ReviewTab._build.38"))
        self.caption_edit.setPlaceholderText(
            i18n.t("review.ReviewTab._build.43" if style else "review.ReviewTab._build.39"))
        self.style_label.setVisible(style)
        self.style_edit.setVisible(style)

    def on_shown(self) -> None:
        self._update_caption_row()
        if self.project and self.video is None and self.project.videos:
            self._on_video_changed()
        elif self.video is not None and self.char_id:
            # 話者抽出タブでしきい値を変えたときに、発話の色分けを合わせる
            self.wave.set_turns(self._view_turns(), self.project.threshold_of(self.char_id))

    def _on_video_changed(self) -> None:
        """動画の選択が変わったときに、一覧を並べ直す。全動画なら、それまで見ていた動画の区間を選んだままにする。"""
        self._commit_text()
        data = self.video_combo.currentData()
        p = self.project
        self._all = data == ALL_VIDEOS
        self.table.setColumnHidden(C_VIDEO, not self._all)
        self.current_id = None
        if self._all:
            target = self.video if self.video in (p.videos if p else []) else (p.videos[0] if p and p.videos else None)
        else:
            target = p.find_video(data) if (p and data) else None
        if p is not None:
            s = p.settings
            self.model.min_duration, self.model.max_duration = s.min_duration, s.max_duration
        self._activate_video(target, force=True)
        self._reload_model()
        self._apply_filter()
        rows = [r for r in range(self.proxy.rowCount())
                if self.video_of(self.model.segments[self.proxy.mapToSource(self.proxy.index(r, 0)).row()].id)
                is target]
        if self.proxy.rowCount() > 0:
            self.table.selectRow(rows[0] if rows else 0)

    def _listed_videos(self) -> list[Video]:
        if self._all:
            return list(self.project.videos) if self.project else []
        return [self.video] if self.video is not None else []

    def _reload_model(self) -> None:
        """一覧に区間を並べ直し、波形には今の動画の区間を載せる。"""
        segs, videos, self._seg_video = [], {}, {}
        for k, v in enumerate(self._listed_videos()):
            for x in (v.segments_of(self.char_id) if self.char_id else []):
                segs.append(x)
                videos[x.id] = (k, v.name)
                self._seg_video[x.id] = v
        self.model.set_segments(segs, videos if self._all else None)
        self.wave.set_segments(self.segments())

    def _activate_video(self, video: Video | None, force: bool = False, defer: bool = False) -> None:
        """波形と動画の再生、区間の編集に使う動画を切り替える。

        defer が True なら、波形と映像の表示は _view_timer で少し遅れて切り替える。再生と編集は、すぐ新しい動画で行う。
        """
        if video is self.video and not force:
            return
        self.player.stop()
        self.media.stop()
        self.video = video
        self._view_timer.stop()
        if video is None:
            self.wave.set_audio(None, 16000)
            self.wave.set_segments([])
            self.wave.set_turns([], 0.5)
            self._update_editor()
            return
        self.offset_spin.blockSignals(True)
        self.offset_spin.setValue(video.av_offset)
        self.offset_spin.blockSignals(False)
        if defer:
            # 切り替えるまでの間は、前の動画の波形に新しい動画の区間を重ねないように選択の枠を消しておく
            self.wave.set_active(None)
            self._view_timer.start()
        else:
            self._load_video_view()

    def _load_video_view(self) -> None:
        """今の動画の波形、発話、区間、映像を表示する。選んでいる区間があれば、その位置に合わせる。"""
        video = self.video
        if video is None:
            return
        # 選んでいる音源の波形をすぐ表示し、もう一方は裏で準備して非表示のまま載せておく
        self.wave.clear_waves()
        self.waves.keep_only(video.id)
        kind = self._wave_kind()
        res = self.waves.get(self.project, video, kind, wait=True)
        if res is not None:
            self.wave.add_wave(kind, *res, show=True)
        self._ensure_wave(ORIGINAL if kind == VOCALS else VOCALS, show=False)
        self.wave.set_turns(self._view_turns(), self.project.threshold_of(self.char_id) if self.char_id else 0.5)
        self.wave.set_segments(self.segments())

        proxy = self.project.proxy_path(video)
        src = proxy if proxy.exists() else Path(video.path)
        self.media.setSource(QUrl.fromLocalFile(str(src)) if video.has_video else QUrl())
        seg = self.current_segment()
        if seg is not None:
            self.wave.set_active(seg)
            self.wave.set_cursor(seg.start)
            self._seek_video(seg.start)

    def _apply_filter(self) -> None:
        self.proxy.set_filter(self.filter_combo.currentIndex(), self.min_sim.value(), self.search_edit.text())
        self._update_count()

    def _update_count(self) -> None:
        segs = self.model.segments
        inc = [s for s in segs if s.included]
        total = sum(s.duration for s in inc)
        rev = sum(1 for s in segs if s.reviewed)
        shown = self.proxy.rowCount()
        self.count_label.setText(i18n.t("review.ReviewTab._update_count.1", n=len(inc), n2=len(segs), v=total / 60, rev=rev)
                                 + (i18n.t("review.ReviewTab._update_count.2", shown=shown) if shown != len(segs) else ""))
        self._refresh_video_labels()

    # ------------------------------------------------------------ 選択
    def selected_ids(self) -> list[str]:
        rows = sorted({self.proxy.mapToSource(i).row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.segments[r].id for r in rows if 0 <= r < len(self.model.segments)]

    def current_segment(self) -> Segment | None:
        if self.video is None or self.current_id is None:
            return None
        return next((s for s in self.segments() if s.id == self.current_id), None)

    def select_segment(self, seg_id: str) -> None:
        row = self.model.row_of(seg_id)
        if row < 0:
            return
        idx = self.proxy.mapFromSource(self.model.index(row, 0))
        if not idx.isValid():
            self.filter_combo.setCurrentIndex(0)
            self.min_sim.setValue(0)
            self.search_edit.clear()
            idx = self.proxy.mapFromSource(self.model.index(row, 0))
        self.table.selectionModel().setCurrentIndex(
            idx, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        self.table.scrollTo(idx)

    def _on_current_row(self, cur, _prev) -> None:
        self._commit_text()
        if not cur.isValid():
            self.current_id = None
        else:
            row = self.proxy.mapToSource(cur).row()
            self.current_id = self.model.segments[row].id
            if self._all:
                # 全動画を並べているときは、選んだ区間の動画の波形と映像に切り替える
                self._activate_video(self.video_of(self.current_id), defer=True)
        seg = self.current_segment()
        # 波形と映像の切り替えを待っている間は、切り替え終わったときに位置を合わせる
        if not self._view_timer.isActive():
            self.wave.set_active(seg)
            if seg is not None:
                self.wave.set_cursor(seg.start)
                self._seek_video(seg.start)
        self._update_editor()

    def _update_editor(self) -> None:
        seg = self.current_segment()
        self._loading_editor = True
        if seg is None:
            self._set_editor_text("", "", "")
            self.info_label.setText(i18n.t("review.ReviewTab._update_editor.1"))
        else:
            self._set_editor_text(seg.text, seg.caption, seg.style_caption)
            self.info_label.setText(
                (f"[{self.video.name}]  " if self._all else "") +
                i18n.t("review.ReviewTab._update_editor.2", time=fmt_time(seg.start), time2=fmt_time(seg.end), duration=seg.duration, similarity=seg.similarity, seg_similarity=seg.seg_similarity, cluster_similarity=seg.cluster_similarity, note=seg.note))
        self._loading_editor = False
        self.text_edit.setEnabled(seg is not None)
        self.caption_edit.setEnabled(seg is not None)
        self.style_edit.setEnabled(seg is not None)

    def _set_editor_text(self, text: str, caption: str, style_caption: str) -> None:
        """編集欄に値を入れる。中身が同じなら書き換えない。

        入力の確定後に修正内容を保存すると、画面全体を表示し直す流れでここが呼ばれる。
        同じ文字列でも setPlainText するとカーソルが先頭に戻り、日本語入力の変換中なら
        変換も打ち切られるので、保存済みの内容と同じときは何もしない。
        """
        if self.text_edit.toPlainText().strip() != text:
            self.text_edit.setPlainText(text)
            self.text_edit.moveCursor(QTextCursor.MoveOperation.End)
        if self.caption_edit.text().strip() != caption:
            self.caption_edit.setText(caption)
        if self.style_edit.text().strip() != style_caption:
            self.style_edit.setText(style_caption)

    # ------------------------------------------------------------ 編集の共通処理
    def apply_snapshot(self, video_id: str, char_id: str, segments: list[Segment], select: list[str]) -> None:
        video = self.project.find_video(video_id) if self.project else None
        if video is None or self.project.find_character(char_id) is None:
            return
        track = video.track(char_id)
        track.segments = [s.copy() for s in segments]
        track.edited = True
        self.mark_dirty()
        self._applying = True
        try:
            self._apply_snapshot_ui(video_id, char_id, select)
        finally:
            self._applying = False

    def _apply_snapshot_ui(self, video_id: str, char_id: str, select: list[str]) -> None:
        # 元に戻す操作では、編集したときのキャラクターと動画を表示し直す。全動画を並べているときは
        # 一覧に編集した区間があるので、その区間を選べば、区間の動画の波形に切り替わる
        if self.char_id != char_id:
            self.char_combo.setCurrentIndex(self.char_combo.findData(char_id))
        if not self._all and (self.video is None or self.video.id != video_id):
            idx = self.video_combo.findData(video_id)
            self.video_combo.setCurrentIndex(idx)
        keep = self.current_id
        self._reload_model()
        self._update_count()
        target = [i for i in select if self.model.row_of(i) >= 0] or ([keep] if keep and self.model.row_of(keep) >= 0 else [])
        if target:
            self.select_segment(target[0])
            sel = self.table.selectionModel()
            for sid in target[1:]:
                idx = self.proxy.mapFromSource(self.model.index(self.model.row_of(sid), 0))
                if idx.isValid():
                    sel.select(idx, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        if not self._view_timer.isActive():
            self.wave.set_active(self.current_segment(), focus=False)
        self._update_editor()

    def _edit(self, label: str, fn, select: list[str] | None = None, merge_key: str | None = None,
              video: Video | None = None) -> None:
        """区間のコピーに fn を適用し、Undo できる形で反映する。fn は選択したい id を返してよい。

        video は編集する区間の動画で、省くと今の動画にする。
        """
        video = video or self.video
        if video is None or self.char_id is None:
            return
        before = [s.copy() for s in video.segments_of(self.char_id)]
        after = [s.copy() for s in video.segments_of(self.char_id)]
        result = fn(after)
        if result is False:
            return
        after.sort(key=lambda s: s.start)
        # 編集した区間は、文字起こしを直して検索に合わなくなっても表示し続ける。絞り込み直すのは次に条件を変えたとき
        self.proxy.keep_id = self.current_id
        sel = result if isinstance(result, list) else (select if select is not None else self.selected_ids())
        self.undo.push(SnapshotCommand(self, video.id, self.char_id, before, after, label, sel, merge_key))

    def _by_video(self, ids) -> dict[str, tuple[Video, set[str]]]:
        """区間の id を動画ごとに分ける。全動画を並べているときは、選んだ区間が複数の動画にまたがることがある。"""
        out: dict[str, tuple[Video, set[str]]] = {}
        for sid in ids:
            v = self.video_of(sid)
            if v is not None:
                out.setdefault(v.id, (v, set()))[1].add(sid)
        return out

    def _edit_each_video(self, label: str, ids, make_fn) -> None:
        """選んだ区間を動画ごとに編集する。make_fn(その動画の区間の id) が _edit に渡す関数を返す。

        複数の動画にまたがるときも、元に戻すのは 1 回で済むように、ひとまとまりの操作として記録する。
        """
        groups = self._by_video(ids)
        if len(groups) > 1:
            self.undo.beginMacro(label)
        try:
            for v, vids in groups.values():
                self._edit(label, make_fn(vids), select=sorted(ids), video=v)
        finally:
            if len(groups) > 1:
                self.undo.endMacro()

    def _on_cell_edit(self, seg_id: str, field: str, value) -> None:
        def fn(segs):
            for s in segs:
                if s.id == seg_id:
                    setattr(s, field, value)
            return [seg_id]
        self._edit(i18n.t("review.ReviewTab._on_cell_edit.1", field=field), fn, video=self.video_of(seg_id))

    # ------------------------------------------------------------ テキスト編集
    def _on_text_typed(self) -> None:
        if not self._loading_editor:
            self._text_timer.start()

    def _on_caption_typed(self, _text: str) -> None:
        if not self._loading_editor:
            self._text_timer.start()

    def _commit_text(self) -> None:
        self._text_timer.stop()
        if self._applying:
            return
        seg = self.current_segment()
        if seg is None:
            return
        text = self.text_edit.toPlainText().strip()
        caption = self.caption_edit.text().strip()
        style = self.style_edit.text().strip()
        if text == seg.text and caption == seg.caption and style == seg.style_caption:
            return
        sid = seg.id

        def fn(segs):
            for s in segs:
                if s.id == sid:
                    s.text, s.caption, s.style_caption = text, caption, style
            return [sid]
        self._edit(i18n.t("review.ReviewTab._commit_text.1"), fn, merge_key=sid)

    # ------------------------------------------------------------ 区間操作
    def toggle_included(self) -> None:
        ids = set(self.selected_ids())
        if not ids:
            return
        cur = self.current_segment()
        value = not (cur.included if cur else True)

        def make_fn(vids):
            def fn(segs):
                for s in segs:
                    if s.id in vids:
                        s.included = value
            return fn
        self._edit_each_video(i18n.t("review.ReviewTab.toggle_included.1"), ids, make_fn)

    def review_next(self) -> None:
        seg = self.current_segment()
        if seg is None:
            return
        sid = seg.id

        def fn(segs):
            for s in segs:
                if s.id == sid:
                    s.reviewed = True
            return [sid]
        self._edit(i18n.t("review.ReviewTab.review_next.1"), fn)
        cur = self.table.currentIndex()
        nxt = self.proxy.index(cur.row() + 1, 0)
        if nxt.isValid():
            self.table.selectRow(nxt.row())
            self.play_segment(False)

    def merge(self) -> None:
        ids = self.selected_ids()
        if not ids or self.video is None:
            return
        groups = self._by_video(ids)
        if len(groups) != 1:
            self.main.status(i18n.t("review.ReviewTab.merge.1"))
            return
        video = next(iter(groups.values()))[0]
        if len(ids) == 1:
            segs = sorted(video.segments_of(self.char_id), key=lambda s: s.start)
            k = next(i for i, s in enumerate(segs) if s.id == ids[0])
            if k + 1 >= len(segs):
                return
            ids = [segs[k].id, segs[k + 1].id]
        idset = set(ids)

        def fn(segs):
            parts = sorted([s for s in segs if s.id in idset], key=lambda s: s.start)
            first = parts[0]
            w = [p.duration for p in parts]
            first.end = max(p.end for p in parts)
            first.text = "".join(p.text for p in parts)
            first.similarity = float(np.average([p.similarity for p in parts], weights=w))
            first.seg_similarity = float(np.average([p.seg_similarity for p in parts], weights=w))
            first.cluster_similarity = float(np.average([p.cluster_similarity for p in parts], weights=w))
            first.included = any(p.included for p in parts)
            first.note = i18n.t("review.ReviewTab.merge.fn.1")
            for p in parts[1:]:
                segs.remove(p)
            return [first.id]
        self._edit(i18n.t("review.ReviewTab.merge.2"), fn, video=video)
        self._warn_long()

    def split_at_cursor(self) -> None:
        seg = self.current_segment()
        if seg is None:
            return
        t = self.wave.cursor_time()
        if not (seg.start + 0.1 < t < seg.end - 0.1):
            self.main.status(i18n.t("review.ReviewTab.split_at_cursor.1", time=fmt_time(seg.start), time2=fmt_time(seg.end)))
            return
        sid = seg.id
        new = Segment(start=round(t, 3), end=seg.end, similarity=seg.similarity, seg_similarity=seg.seg_similarity,
                      cluster_similarity=seg.cluster_similarity, speaker=seg.speaker, included=seg.included,
                      note=i18n.t("review.ReviewTab.split_at_cursor.2"))

        def fn(segs):
            s = next(x for x in segs if x.id == sid)
            s.end = round(t, 3)
            s.note = i18n.t("review.ReviewTab.split_at_cursor.fn.1")
            segs.append(new.copy())
            return [sid]
        self._edit(i18n.t("review.ReviewTab.split_at_cursor.2"), fn)
        self._retranscribe([sid, new.id])

    def _occupied(self) -> list[tuple[float, float]]:
        """手動で足す区間が避ける範囲。表示しているキャラクターの区間と、ほかのキャラクターの区間。"""
        if self.video is None:
            return []
        return [(s.start, s.end) for track in self.video.tracks.values() for s in track.segments]

    def add_at_cursor(self) -> None:
        if self.video is None or self.char_id is None:
            return
        t = self.wave.cursor_time()
        turns = self._view_turns()
        k = next((i for i, x in enumerate(turns) if x.start <= t <= x.end), None)
        turn = turns[k] if k is not None else None
        start, end = (turn.start, turn.end) if turn else (t, t + 2.0)
        occupied = self._occupied()
        for a, b in occupied:
            if a < end and b > start:
                if a <= start:
                    start = b
                else:
                    end = a
        if end - start < 0.2:
            self.main.status(i18n.t("review.ReviewTab.add_at_cursor.1"))
            return
        notes = [i18n.t("review.ReviewTab.add_at_cursor.2")]
        if turn:
            # 自動で作る区間と同じく、音の途中の境界を直して余白を付ける。前後の区間には、ほかのキャラクターの区間も含めて重ねない
            from ..pipeline.segmenter import MID_SOUND_NOTE
            from ..pipeline.speaker import fit_manual_span

            prev_end = max([b for a, b in occupied if b <= start + 1e-3], default=0.0)
            next_start = min([a for a, b in occupied if a >= end - 1e-3], default=None)
            fitted = fit_manual_span(self.project, self.video, self.char_id, start, end, k, prev_end, next_start)
            if fitted is not None:
                start, end, mid_sound = fitted
                if mid_sound:
                    notes.append(i18n.t(MID_SOUND_NOTE))
        sim = turn.similarity if (turn and turn.similarity is not None) else 0.0
        seg = Segment(start=round(start, 3), end=round(end, 3), similarity=sim,
                      seg_similarity=(turn.seg_similarity or 0.0) if turn else 0.0,
                      cluster_similarity=(turn.cluster_similarity or 0.0) if turn else 0.0,
                      speaker=turn.speaker if turn else "", note=i18n.join_notes(notes))

        def fn(segs):
            segs.append(seg.copy())
            return [seg.id]
        self._edit(i18n.t("review.ReviewTab.add_at_cursor.3"), fn)
        self._retranscribe([seg.id])

    def delete_selected(self) -> None:
        ids = set(self.selected_ids())
        if not ids:
            return
        cur = self.table.currentIndex().row()

        def make_fn(vids):
            def fn(segs):
                segs[:] = [s for s in segs if s.id not in vids]
                return []
            return fn
        self._edit_each_video(i18n.t("review.ReviewTab.delete_selected.1"), ids, make_fn)
        if self.proxy.rowCount():
            self.table.selectRow(min(cur, self.proxy.rowCount() - 1))

    def _set_bounds(self, start: float | None, end: float | None, label: str) -> None:
        seg = self.current_segment()
        if seg is None:
            return
        ns = seg.start if start is None else start
        ne = seg.end if end is None else end
        ns = max(0.0, ns)
        if ne - ns < 0.1:
            return
        sid = seg.id

        def fn(segs):
            s = next(x for x in segs if x.id == sid)
            s.start, s.end = round(ns, 3), round(ne, 3)
            return [sid]
        self._edit(label, fn, merge_key=None)

    def _on_bounds_edited(self, a: float, b: float) -> None:
        self._set_bounds(a, b, i18n.t("review.ReviewTab._on_bounds_edited.1"))

    def _set_nudge_step(self, ms: int) -> None:
        self._nudge_step_ms = ms
        self._step_group.button(ms).setChecked(True)
        for b, sign in self._nudge_buttons:
            b.setText(f"{'+' if sign > 0 else '-'}{ms}ms")
        if config.get(self._STEP_KEY) != ms:
            config.set_value(self._STEP_KEY, ms)

    def _nudge_by(self, sign: int, start: bool) -> None:
        d = sign * self._nudge_step_ms / 1000
        self.nudge(d, 0.0) if start else self.nudge(0.0, d)

    def nudge(self, ds: float, de: float) -> None:
        seg = self.current_segment()
        if seg is not None:
            self._set_bounds(seg.start + ds, seg.end + de, i18n.t("review.ReviewTab.nudge.1"))

    def set_start_to_cursor(self) -> None:
        self._set_bounds(self.wave.cursor_time(), None, i18n.t("review.ReviewTab.set_start_to_cursor.1"))

    def set_end_to_cursor(self) -> None:
        self._set_bounds(None, self.wave.cursor_time(), i18n.t("review.ReviewTab.set_end_to_cursor.1"))

    def _warn_long(self) -> None:
        seg = self.current_segment()
        if seg and self.project and seg.duration > self.project.settings.max_duration:
            self.main.status(i18n.t("review.ReviewTab._warn_long.1", max_duration=self.project.settings.max_duration))

    # ------------------------------------------------------------ 文字起こしと参照音声
    def retranscribe_selected(self) -> None:
        self._retranscribe(self.selected_ids())

    def _retranscribe(self, ids: list[str]) -> None:
        if not ids or self.video is None or self.main.busy:
            return
        from ..pipeline.transcribe import Transcriber, transcribe_segments

        # 全動画を並べているときは、選んだ区間が複数の動画にまたがることがある
        groups = self._by_video(ids)
        targets = [(v, [s.copy() for s in v.segments_of(self.char_id) if s.id in vids]) for v, vids in groups.values()]

        s = self.project.settings
        key = (s.asr_model, s.asr_punctuation)
        if self._transcriber is not None and self._transcriber_key != key:
            self.release_models()

        def task(ctx):
            if self._transcriber is None:
                ctx.log(i18n.t("review.ReviewTab._retranscribe.task.1", asr_model=s.asr_model))
                self._transcriber = Transcriber(s.asr_model, s.asr_punctuation, ctx.log)
                self._transcriber_key = key
            return transcribe_segments(self.project, targets, ctx, self._transcriber)

        def done(results):
            def make_fn(_vids):
                def fn(segs):
                    for s in segs:
                        if s.id in results:
                            s.text, s.asr_logprob = results[s.id]
                return fn
            self._edit_each_video(i18n.t("review.ReviewTab._retranscribe.done.1"), [i for i in ids if i in results], make_fn)

        self.main.run_task(i18n.t("review.ReviewTab._retranscribe.1"), task, done, heavy=False, autosave=False, refresh=False)

    def release_models(self) -> None:
        if self._transcriber is not None:
            self._transcriber.close()
            self._transcriber = None
        self._transcriber_key = None

    def add_to_reference(self) -> None:
        ids = set(self.selected_ids())
        segs = [(v, s) for v, vids in self._by_video(ids).values() for s in v.segments_of(self.char_id) if s.id in vids]
        c = self.project.find_character(self.char_id) if self.char_id else None
        if not segs or c is None:
            return
        p = self.project
        for video, seg in segs:
            data, sr = load_audio(p.vocals_path(video), seg.start, seg.end)
            path = p.refs_dir / f"added_{seg.id}.wav"
            save_audio(path, data, sr)
            c.references.append(Reference(path=str(path), name=f"{video.name} {fmt_time(seg.start)}"))
        self.mark_dirty()
        self.main.refresh_tabs(exclude=self)
        QMessageBox.information(self, i18n.t("review.ReviewTab.add_to_reference.1"), i18n.t("review.ReviewTab.add_to_reference.2", n=len(segs), name=c.name))

    # ------------------------------------------------------------ 再生
    def _wave_kind(self) -> str:
        return VOCALS if self.src_vocals.isChecked() else ORIGINAL

    def _on_source_toggled(self, _checked: bool) -> None:
        # 音は今の位置のまま切り替え、波形は表示している範囲を変えずに差し替える
        src = self._audio_source()
        if src is not None:
            self.player.switch_source(src)
        if self.video is not None and not self._ensure_wave(self._wave_kind(), show=True):
            self.main.status(i18n.t("review.ReviewTab._on_source_toggled.1"))

    def _ensure_wave(self, kind: str, show: bool) -> bool:
        """音源の波形を波形の表示に載せる。載せられたら True を返す。

        準備済みならすぐ載せ、まだなら裏で準備を始めて、終わったら _on_wave_loaded で載せる。
        動画やキャラクターを切り替えると波形の表示からは外すが、準備済みの波形は残っているので、
        その場合も準備の終わりを待たずにここで載せ直す。
        """
        if self.wave.has_wave(kind):
            if show:
                self.wave.show_wave(kind)
            return True
        res = self.waves.get(self.project, self.video, kind)
        if res is None:
            return False
        self.wave.add_wave(kind, *res, show=show)
        return True

    def _on_wave_loaded(self, vid: str, kind: str) -> None:
        if self.video is not None and vid == self.video.id:
            shown = kind == self._wave_kind()
            self.wave.add_wave(kind, *self.waves.get(self.project, self.video, kind), show=shown)
            if shown:
                self.main.status("")

    def _on_wave_failed(self, vid: str, kind: str, msg: str) -> None:
        if self.video is not None and vid == self.video.id and kind == self._wave_kind():
            self.main.status(i18n.t("review.ReviewTab._on_wave_failed.1", msg=msg))

    def _audio_source(self) -> Path | None:
        if self.video is None:
            return None
        p = self.project.vocals_path(self.video) if self.src_vocals.isChecked() else self.project.audio_path(self.video)
        return p if p.exists() else None

    def play_segment(self, context: bool) -> None:
        seg = self.current_segment()
        src = self._audio_source()
        if seg is None or src is None:
            return
        m = 1.0 if context else 0.0
        self._play(src, seg.start - m, seg.end + m)

    def play_from_cursor(self) -> None:
        src = self._audio_source()
        if src is None:
            return
        t = self.wave.cursor_time()
        self._play(src, t, t + 30.0)

    def _play(self, src: Path, start: float, end: float) -> None:
        self._commit_text()
        self.player.play(src, start, end)
        if self.video and self.video.has_video:
            self._seek_video(max(start, 0.0))

    def _on_sounding(self, t: float) -> None:
        if self.video and self.video.has_video and self.player.playing:
            self.video_sync.start(int((t + self.video.av_offset) * 1000))

    def _on_play_position(self, t: float) -> None:
        self.wave.set_playhead(t)
        self.pos_label.setText(fmt_time(t))
        if self.video and self.video.has_video:
            self.video_sync.follow(int((t + self.video.av_offset) * 1000))

    def _on_play_stopped(self) -> None:
        self.wave.set_playhead(None)
        self.media.pause()
        self.pause_btn.setText(i18n.t("review.ReviewTab._on_play_stopped.1"))

    def toggle_pause(self) -> None:
        if self.player.playing:
            self.player.pause()
        elif self.player.is_paused:
            self.player.resume()  # 動画は音が鳴り始めたら _on_sounding で動かす

    def _on_play_paused(self, t: float) -> None:
        self.media.pause()
        self._seek_video(t)
        self.wave.set_playhead(t)
        self.wave.set_cursor(t)
        self.pos_label.setText(fmt_time(t))
        self.pause_btn.setText(i18n.t("review.ReviewTab._on_play_paused.1"))

    def _seek_video(self, t: float) -> None:
        if self.video and self.video.has_video:
            self.media.setPosition(max(0, int((t + self.video.av_offset) * 1000)))
            if self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
                self.media.pause()

    def _on_cursor_moved(self, t: float) -> None:
        self.pos_label.setText(fmt_time(t))
        if not self.player.playing:
            self._seek_video(t)

    def _on_offset_changed(self, v: float) -> None:
        if self.video is not None:
            self.video.av_offset = float(v)
            self.mark_dirty()
            self._seek_video(self.wave.cursor_time())

    def hideEvent(self, e) -> None:
        self.player.stop()
        self.media.pause()
        self._commit_text()
        super().hideEvent(e)

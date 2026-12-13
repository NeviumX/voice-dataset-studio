"""工程 1〜4 と 6 のタブ。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QCoreApplication, QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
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
from ..project import CONVERT, DIARIZE, EXTRACT, SEPARATE, TRANSCRIBE, Character, Reference, Video, char_key
from .common import BaseTab, SettingsForm, fmt_time, hint
from .. import i18n

VIDEO_FILTER = "tabs.module.1"
AUDIO_FILTER = "tabs.module.2"


def _item(text: str, editable: bool = False) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _selected_videos(table: QTableWidget, project) -> list[Video]:
    rows = sorted({i.row() for i in table.selectionModel().selectedRows()})
    return [project.videos[r] for r in rows if r < len(project.videos)]


VIDEO_STATUS = [(CONVERT, "tabs.module.3"), (SEPARATE, "tabs.module.4"), (DIARIZE, "tabs.module.5")]
# キャラクターごとの工程の列。見出し、工程、説明で使う工程の名前
CHARACTER_STATUS = [("tabs.module.6", EXTRACT, "tabs.module.7"), ("tabs.module.8", TRANSCRIBE, "tabs.module.8")]
STATUS_HEADS = [n for _, n in VIDEO_STATUS] + [n for n, _, _ in CHARACTER_STATUS]
DONE = "✓"


def _set_video_columns(t: QTableWidget, lead: list[str], tail: list[str], stretch: int) -> None:
    """動画の一覧表の列を、先頭の列、工程の状態の列、末尾の列の順に並べる。stretch は残りの幅を受け取る列。"""
    heads = [i18n.t(h) for h in lead + STATUS_HEADS + tail]
    t.setColumnCount(len(heads))
    t.setHorizontalHeaderLabels(heads)
    hh = t.horizontalHeader()
    for c in range(len(heads)):
        hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == stretch % len(heads)
                                else QHeaderView.ResizeMode.ResizeToContents)


def _character_cell(main, v: Video, step: str, label: str) -> tuple[str, str]:
    """キャラクターごとの工程の列の値と説明。全キャラクターが済めば ✓、一部だけなら済んだ人数を書く。"""
    chars = main.project.characters
    done = [c.name for c in chars if main.video_status(v, char_key(step, c.id))]
    if not done:
        return "", ""
    text = DONE if len(done) == len(chars) else f"{len(done)}/{len(chars)}"
    return text, i18n.t("tabs._character_cell.1", label=label) + i18n.join_notes(done)


def _set_cell(t: QTableWidget, row: int, col: int, text: str, tip: str = "") -> None:
    """状態の列の値を書く。項目を置き換えずに文字だけ変えて、処理中に表を操作していても選択を崩さない。"""
    it = t.item(row, col)
    if it is None:
        it = _item("")
        it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setItem(row, col, it)
    if it.text() != text:
        it.setText(text)
    if it.toolTip() != tip:
        it.setToolTip(tip)


def _fill_status(main, t: QTableWidget, col: int) -> None:
    """動画の一覧表の、工程の状態の列を col 列目から書き直す。行の並びは動画の並びと同じ。"""
    p = main.project
    if p is None:
        return
    for r, v in enumerate(p.videos[:t.rowCount()]):
        for k, (key, _) in enumerate(VIDEO_STATUS):
            _set_cell(t, r, col + k, DONE if main.video_status(v, key) else "")
        for k, (_, step, label) in enumerate(CHARACTER_STATUS, len(VIDEO_STATUS)):
            _set_cell(t, r, col + k, *_character_cell(main, v, step, i18n.t(label)))


def video_done_status(project, vid: str, step: str, extracted: dict | None = None,
                      transcribing: tuple | None = None) -> dict[str, bool]:
    """動画 1 本の工程 step が済んだとき、結果を反映したあとの状態。apply_prepare などの反映と同じにする。

    extracted は extract_videos の結果で、step が "extract" のときに使う。transcribing は文字起こしの
    (対象, 結果) で、step が "transcribe" のときに使う。対象は (動画, キャラクターの id, 区間) の並び。
    """
    from ..pipeline.speaker import transcribed

    if step in ("convert", "separate"):
        out = {CONVERT: True, SEPARATE: step == "separate", DIARIZE: False}
        for c in project.characters:
            out[char_key(EXTRACT, c.id)] = out[char_key(TRANSCRIBE, c.id)] = False
        return out
    if step == "extract":
        out = {DIARIZE: True}
        for cid, segs in extracted[vid][1].items():
            out[char_key(EXTRACT, cid)] = True
            out[char_key(TRANSCRIBE, cid)] = transcribed(segs)
        return out
    targets, res = transcribing
    return {char_key(TRANSCRIBE, cid): True for v, cid, segs in targets
            if v.id == vid and all(s.id in res for s in segs)}


class CharacterChecks(QListWidget):
    """処理するキャラクターを選ぶチェック付きの一覧。外したキャラクターは、表示し直しても外したままにする。"""

    def __init__(self, tip: str):
        super().__init__()
        self.setToolTip(tip)
        self.setMaximumHeight(110)
        self._off: set[str] = set()
        self._filling = False
        self.itemChanged.connect(self._on_changed)

    def fill(self, project, disabled: dict[str, str] | None = None) -> None:
        """キャラクターを並べ直す。disabled はキャラクターの id ごとの、選べない理由。"""
        self._filling = True
        self.clear()
        for c in (project.characters if project else []):
            why = (disabled or {}).get(c.id)
            it = QListWidgetItem(f"{c.name}  {why}" if why else c.name)
            it.setData(Qt.ItemDataRole.UserRole, c.id)
            if why:
                it.setFlags(Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Unchecked)
            else:
                it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                it.setCheckState(Qt.CheckState.Unchecked if c.id in self._off else Qt.CheckState.Checked)
            self.addItem(it)
        self._filling = False

    def _on_changed(self, it: QListWidgetItem) -> None:
        if self._filling:
            return
        cid = it.data(Qt.ItemDataRole.UserRole)
        if it.checkState() == Qt.CheckState.Checked:
            self._off.discard(cid)
        else:
            self._off.add(cid)

    def checked_ids(self) -> list[str]:
        items = [self.item(k) for k in range(self.count())]
        return [it.data(Qt.ItemDataRole.UserRole) for it in items
                if it.flags() & Qt.ItemFlag.ItemIsEnabled and it.checkState() == Qt.CheckState.Checked]


class VideoListMixin:
    """動画の一覧表と「選択 / すべて」で実行するボタンを持つタブの共通処理。"""

    def _make_video_table(self) -> QTableWidget:
        self.table = QTableWidget(0, 2)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        return self.table

    def _fill_video_table(self) -> None:
        p = self.project
        t = self.table
        t.setRowCount(0)
        _set_video_columns(t, [i18n.t("tabs.VideoListMixin._fill_video_table.1"), i18n.t("tabs.VideoListMixin._fill_video_table.2")], [], 0)
        if p is not None:
            for v in p.videos:
                r = t.rowCount()
                t.insertRow(r)
                t.setItem(r, 0, _item(v.name))
                t.setItem(r, 1, _item(fmt_time(v.duration) if v.duration else "-"))
        _fill_status(self.main, self.table, 2)

    def refresh_status(self) -> None:
        _fill_status(self.main, self.table, 2)

    def _targets(self, t: QTableWidget, all_: bool) -> list[Video]:
        if self.project is None:
            return []
        return list(self.project.videos) if all_ else _selected_videos(t, self.project)


REDO_LABEL = "tabs.module.9"


def _redo_check(tip: str) -> QCheckBox:
    """「処理が完了した動画もやり直す」のチェックボックスを作る。工程 2〜4 のタブで共通に使う。"""
    w = QCheckBox(i18n.t(REDO_LABEL))
    w.setToolTip(tip)
    return w


def next_step(project) -> str:
    """まだ済んでいない最初の工程を返す。プロジェクトを開いたときに、その工程のタブを表示するのに使う。

    戻り値は "reference"、"prepare"、"extract"、"transcribe"、"review" のどれか。工程 2〜4 は、動画と
    キャラクターの組が 1 つでも残っていれば済んでいないとみなす。
    """
    from ..pipeline.speaker import has_reference

    ready = [c for c in project.characters if has_reference(project, c)]
    # 参照音声を入れたのに特徴量を計算していないキャラクターがいれば、まずそれを済ませる
    if not ready or any(c.references and c not in ready for c in project.characters):
        return "reference"
    if not project.videos or not all(v.status.get(SEPARATE) for v in project.videos):
        return "prepare"
    if any(not v.get_status(char_key(EXTRACT, c.id)) for v in project.videos for c in ready):
        return "extract"
    # 採用する区間がない組は文字起こしするものがなく、済んだことにならないので残りに数えない
    if any(v.get_status(char_key(EXTRACT, c.id)) and not v.get_status(char_key(TRANSCRIBE, c.id))
           and any(s.included for s in v.segments_of(c.id)) for v in project.videos for c in ready):
        return "transcribe"
    return "review"


def uses_caption(project) -> bool:
    """選んでいる書き出し形式がキャプションを使うか。使わなければ、キャプションの入力欄を出さない。"""
    from ..pipeline.metadata import TARGETS

    t = TARGETS.get(project.settings.export_target) if project else None
    return bool(t and t.uses_caption)


def uses_style_caption(project) -> bool:
    """選んでいる書き出し形式が Style キャプションを使うか。Irodori-TTS v5 向けで使う。"""
    from ..pipeline.metadata import TARGETS

    t = TARGETS.get(project.settings.export_target) if project else None
    return bool(t and t.uses_caption and t.uses_style_caption)


def _not_done_message(step: str) -> str:
    return i18n.t("tabs._not_done_message.1", step=step, REDO_LABEL=i18n.t(REDO_LABEL))


# ==================================================================== 1. 参照音声

class ReferenceTab(BaseTab):
    title = "tabs.ReferenceTab.1"
    CHAR_COLUMNS = ["tabs.ReferenceTab.2", "tabs.ReferenceTab.3", "tabs.ReferenceTab.4"]

    def __init__(self, main):
        super().__init__(main)
        from ..pipeline.speaker import EMBEDDING_MODELS

        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)

        left = QGroupBox(i18n.t("tabs.ReferenceTab.__init__.1"))
        ll = QVBoxLayout(left)
        self.char_table = QTableWidget(0, len(self.CHAR_COLUMNS))
        self.char_table.setHorizontalHeaderLabels([i18n.t(c) for c in self.CHAR_COLUMNS])
        self.char_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.char_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.char_table.verticalHeader().setVisible(False)
        self.char_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(self.CHAR_COLUMNS)):
            self.char_table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.char_table.itemChanged.connect(self._on_char_changed)
        self.char_table.itemSelectionChanged.connect(self._on_char_selected)
        ll.addWidget(self.char_table, 1)
        row = QHBoxLayout()
        for label, fn in [(i18n.t("tabs.ReferenceTab.__init__.2"), self.add_character), (i18n.t("tabs.ReferenceTab.__init__.3"), self.remove_character)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        ll.addLayout(row)
        split.addWidget(left)

        self.ref_box = QGroupBox(i18n.t("tabs.ReferenceTab.__init__.4"))
        rl = QVBoxLayout(self.ref_box)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([i18n.t("tabs.ReferenceTab.__init__.5"), i18n.t("tabs.ReferenceTab.__init__.6"), i18n.t("tabs.ReferenceTab.__init__.7"), i18n.t("tabs.ReferenceTab.__init__.8")])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)
        rl.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.ref_btns = []
        for label, fn in [(i18n.t("tabs.ReferenceTab.__init__.9"), self.add), (i18n.t("tabs.ReferenceTab.__init__.3"), self.remove)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
            self.ref_btns.append(b)
        self.preview_btn = QPushButton(i18n.t("tabs.ReferenceTab.__init__.10"))
        self.preview_btn.setToolTip(i18n.t("tabs.ReferenceTab.__init__.11"))
        self.preview_btn.clicked.connect(self.preview)
        row.addWidget(self.preview_btn)
        self.table.itemSelectionChanged.connect(
            lambda: self.preview_btn.setEnabled(len(self.table.selectionModel().selectedRows()) == 1))
        self.preview_btn.setEnabled(False)
        row.addStretch(1)
        rl.addLayout(row)
        split.addWidget(self.ref_box)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        lay.addWidget(split, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        self.run_btn = QPushButton(i18n.t("tabs.ReferenceTab.__init__.12"))
        self.run_btn.clicked.connect(lambda: self.run(False))
        row.addWidget(self.run_btn)
        self.run_all_btn = QPushButton(i18n.t("tabs.ReferenceTab.__init__.13"))
        self.run_all_btn.clicked.connect(lambda: self.run(True))
        row.addWidget(self.run_all_btn)
        lay.addLayout(row)

        self.form = SettingsForm(main, i18n.t("tabs.ReferenceTab.__init__.14"))
        self.form.choice(i18n.t("tabs.ReferenceTab.__init__.15"), "embedding_model", EMBEDDING_MODELS, editable=True,
                         tip=i18n.t("tabs.ReferenceTab.__init__.16"))
        lay.addWidget(self.form)
        self.result = QLabel()
        self.result.setWordWrap(True)
        lay.addWidget(self.result)
        self._sims: dict[str, float] = {}
        self._char_id = ""  # 右に参照音声を表示しているキャラクター
        # 最後に特徴量を計算したときの、キャラクターごとの結果の説明
        self._notes: dict[str, str] = {}
        self._filling = False

    def on_project_changed(self) -> None:
        self.form.load()
        self._fill()

    # ---- キャラクター
    def _character(self) -> Character | None:
        return self.project.find_character(self._char_id) if self.project else None

    def _fill(self) -> None:
        self._filling = True
        self.char_table.setRowCount(0)
        p = self.project
        if p:
            if p.find_character(self._char_id) is None:
                self._char_id = p.characters[0].id if p.characters else ""
            for k, c in enumerate(p.characters):
                self.char_table.insertRow(k)
                self.char_table.setItem(k, 0, _item(c.name, editable=True))
                self.char_table.setItem(k, 1, _item(i18n.t("tabs.ReferenceTab._fill.1", n=len(c.references))))
                self.char_table.setItem(k, 2, _item(i18n.t("tabs.ReferenceTab._fill.2") if p.embedding_path(c).exists() else i18n.t("tabs.ReferenceTab._fill.3")))
                if c.id == self._char_id:
                    self.char_table.selectRow(k)
        self._filling = False
        self._fill_refs()

    def _fill_refs(self) -> None:
        self._filling = True
        self.table.setRowCount(0)
        c = self._character()
        self.ref_box.setTitle(i18n.t("tabs.ReferenceTab._fill_refs.1", name=c.name) if c else i18n.t("tabs.ReferenceTab._fill_refs.2"))
        for b in self.ref_btns + [self.run_btn]:
            b.setEnabled(c is not None)
        self.run_all_btn.setEnabled(bool(self.project and self.project.characters))
        if c:
            for r in c.references:
                k = self.table.rowCount()
                self.table.insertRow(k)
                self.table.setItem(k, 0, _item(r.name, editable=True))
                self.table.setItem(k, 1, _item(r.path))
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if r.separate else Qt.CheckState.Unchecked)
                self.table.setItem(k, 2, chk)
                sim = self._sims.get(r.id)
                self.table.setItem(k, 3, _item("" if sim is None else f"{sim:.3f}"))
            done = self.project.embedding_path(c).exists()
            self.result.setText(self._notes.get(c.id) if done and c.id in self._notes else
                                i18n.t("tabs.ReferenceTab._fill_refs.3", name=c.name) if done else i18n.t("tabs.ReferenceTab._fill_refs.4", name=c.name))
        else:
            self.result.setText(i18n.t("tabs.ReferenceTab._fill_refs.5"))
        self._filling = False

    def _on_char_selected(self) -> None:
        if self._filling or not self.project:
            return
        rows = self.char_table.selectionModel().selectedRows()
        if rows:
            self._char_id = self.project.characters[rows[0].row()].id
            self._fill_refs()

    def _on_char_changed(self, item) -> None:
        if self._filling or not self.project or item.column() != 0:
            return
        c = self.project.characters[item.row()]
        name = item.text().strip()
        if not name:
            self._fill()
            return
        c.name = name
        self.mark_dirty()
        self.ref_box.setTitle(i18n.t("tabs.ReferenceTab._on_char_changed.1", name=c.name))
        self.main.refresh_tabs(exclude=self)

    def add_character(self) -> None:
        if not self.project:
            return
        c = Character(name=self.project.new_character_name())
        self.project.characters.append(c)
        self._char_id = c.id
        self.mark_dirty()
        self._fill()
        # すぐ名前を打てるようにする
        self.char_table.editItem(self.char_table.item(len(self.project.characters) - 1, 0))

    def remove_character(self) -> None:
        p = self.project
        c = self._character()
        if c is None:
            return
        n = sum(1 for v in p.videos if v.segments_of(c.id))
        if QMessageBox.question(self, i18n.t("tabs.ReferenceTab.remove_character.1"),
                                i18n.t("tabs.ReferenceTab.remove_character.2", name=c.name, n=len(c.references))
                                + (i18n.t("tabs.ReferenceTab.remove_character.3", n=n, name=c.name) if n else "")
                                + i18n.t("tabs.ReferenceTab.remove_character.4")) != QMessageBox.StandardButton.Yes:
            return
        p.characters.remove(c)
        p.embedding_path(c).unlink(missing_ok=True)
        for v in p.videos:
            v.tracks.pop(c.id, None)
            for t in v.turns:
                t.sims.pop(c.id, None)
        self._char_id = ""
        self.mark_dirty()
        self.main.refresh_tabs()

    # ---- 参照音声
    def _on_item_changed(self, item) -> None:
        c = self._character()
        if self._filling or c is None:
            return
        r = c.references[item.row()]
        if item.column() == 0:
            r.name = item.text()
        elif item.column() == 2:
            r.separate = item.checkState() == Qt.CheckState.Checked
        self.mark_dirty()

    def add(self) -> None:
        c = self._character()
        if c is None:
            return
        files, _ = QFileDialog.getOpenFileNames(self, i18n.t("tabs.ReferenceTab.add.1", name=c.name), "", i18n.t(AUDIO_FILTER))
        for f in files:
            c.references.append(Reference(path=f, name=Path(f).stem))
        if files:
            self._notes.pop(c.id, None)
            self.mark_dirty()
            self._fill()

    def remove(self) -> None:
        c = self._character()
        if c is None:
            return
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()}, reverse=True)
        for r in rows:
            del c.references[r]
        if rows:
            self._notes.pop(c.id, None)
            self.mark_dirty()
            self._fill()

    def preview(self) -> None:
        from .preview_dialogs import ReferencePreviewDialog

        c = self._character()
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        if c is None or len(rows) != 1:
            self.main.status(i18n.t("tabs.ReferenceTab.preview.1"))
            return
        r = c.references[rows[0]]
        if not Path(r.path).exists():
            QMessageBox.warning(self, i18n.t("tabs.ReferenceTab.preview.2"), i18n.t("tabs.ReferenceTab.preview.3", path=r.path))
            return
        try:
            dlg = ReferencePreviewDialog(self, self.project, r)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, i18n.t("tabs.ReferenceTab.preview.2"), i18n.t("tabs.ReferenceTab.preview.4", e=e))
            return
        dlg.exec()

    def run(self, all_: bool) -> None:
        from ..pipeline.speaker import compute_references

        p = self.project
        chars = list(p.characters) if all_ else [c for c in [self._character()] if c]
        empty = [c.name for c in chars if not c.references]
        if empty:
            QMessageBox.information(self, i18n.t("tabs.ReferenceTab.run.1"), i18n.t("tabs.ReferenceTab.run.2") + "\n".join(empty))
            return
        if not chars:
            return

        def done(res):
            # 表示はこのあとタブを表示し直すときに _fill_refs が行う
            for c in chars:
                sims = res[c.id]["to_centroid"]
                self._sims.update({r.id: s for r, s in zip(c.references, sims)})
                low = [r.name for r, s in zip(c.references, sims) if s < 0.6]
                msg = i18n.t("tabs.ReferenceTab.run.done.1", name=c.name)
                if low:
                    msg += i18n.t("tabs.ReferenceTab.run.done.2", join=', '.join(low))
                self._notes[c.id] = msg

        self.main.run_task(i18n.t("tabs.ReferenceTab.run.3"), lambda ctx: compute_references(p, chars, ctx), done)


# ==================================================================== 2. 入力・音声分離

PROBE_WORKERS = 4  # 同時に調べる動画の数。ネットワーク上の動画は 1 本ごとの待ち時間が長いので並行して調べる
PROBING = "tabs.module.10"


def _probe_labels(path: str) -> list[str] | str:
    """動画の音声ストリームの説明の並びを返す。調べられなければメッセージを返す。"""
    try:
        return [a.label() for a in media.probe(path).audio_streams]
    except Exception as e:  # noqa: BLE001  画面に出すためにすべて受ける
        return i18n.t("tabs._probe_labels.1", e=e)


class StreamProber(QObject):
    """音声ストリームの説明をまだ持たない動画を、裏で並行して調べる。

    説明を残すようになる前のプロジェクトは、開くたびに全動画を 1 本ずつ ffprobe で調べていて、動画が多いと
    起動に時間がかかっていた。調べている間も画面は使え、調べ終わった動画から一覧に反映する。
    """

    probed = pyqtSignal(str, object)  # 動画の id と、_probe_labels の結果

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=PROBE_WORKERS, thread_name_prefix="probe")
        self._pending: set[str] = set()
        # 受け取る側より先につなぎ、結果を受け取った時点で調べ終わったことにする
        self.probed.connect(lambda vid, _: self._pending.discard(vid))
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    @property
    def busy(self) -> bool:
        return bool(self._pending)

    def request(self, video_id: str, path: str) -> None:
        if video_id not in self._pending:
            self._pending.add(video_id)
            self._pool.submit(lambda: self.probed.emit(video_id, _probe_labels(path)))

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class PrepareTab(BaseTab):
    title = "tabs.PrepareTab.1"
    LEAD = ["tabs.PrepareTab.2", "tabs.PrepareTab.3", "tabs.PrepareTab.4", "tabs.PrepareTab.5", "tabs.PrepareTab.6"]

    def __init__(self, main):
        super().__init__(main)
        from ..pipeline.convert import PREVIEW_VIDEO_MODES
        from ..pipeline.separate import DENOISE_MODELS, DEREVERB_MODELS, SEPARATION_MODES, VOCAL_MODELS

        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, len(self.LEAD))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_menu)
        self.table.doubleClicked.connect(lambda _: self.preview())
        lay.addWidget(self.table, 1)
        self.setAcceptDrops(True)

        row = QHBoxLayout()
        for label, fn in [(i18n.t("tabs.PrepareTab.__init__.1"), self.add), (i18n.t("tabs.PrepareTab.__init__.2"), self.remove)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.preview_btn = QPushButton(i18n.t("tabs.PrepareTab.__init__.3"))
        self.preview_btn.clicked.connect(self.preview)
        row.addWidget(self.preview_btn)
        self.range_btn = QPushButton(i18n.t("tabs.PrepareTab.__init__.4"))
        self.range_btn.clicked.connect(self.edit_ranges)
        row.addWidget(self.range_btn)
        row.addStretch(1)
        self.redo_check = _redo_check(
            i18n.t("tabs.PrepareTab.__init__.5"))
        row.addWidget(self.redo_check)
        for label, all_ in [(i18n.t("tabs.PrepareTab.__init__.6"), False), (i18n.t("tabs.PrepareTab.__init__.7"), True)]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, a=all_: self.run(a))
            row.addWidget(b)
        lay.addLayout(row)

        cols = QHBoxLayout()
        f1 = SettingsForm(main, i18n.t("tabs.PrepareTab.__init__.8"))
        f1.double(i18n.t("tabs.PrepareTab.__init__.9"), "target_lufs", -40, -5, 1, 1, " LUFS",
                  tip=i18n.t("tabs.PrepareTab.__init__.10"))
        f1.choice(i18n.t("tabs.PrepareTab.__init__.11"), "preview_video", PREVIEW_VIDEO_MODES,
                  tip=i18n.t("tabs.PrepareTab.__init__.12"))
        f1.integer(i18n.t("tabs.PrepareTab.__init__.13"), "proxy_height", 240, 1080, " px")
        f1.integer(i18n.t("tabs.PrepareTab.__init__.14"), "parallel_convert", 1, 8, i18n.t("tabs.PrepareTab.__init__.15"),
                   tip=i18n.t("tabs.PrepareTab.__init__.16"))
        cols.addWidget(f1)
        f2 = SettingsForm(main, i18n.t("tabs.PrepareTab.__init__.17"))
        self.mode_combo = f2.choice(
            i18n.t("tabs.PrepareTab.__init__.18"), "separation_mode", SEPARATION_MODES,
            tip=i18n.t("tabs.PrepareTab.__init__.19"))
        self.vocal_combo = f2.choice(i18n.t("tabs.PrepareTab.__init__.20"), "separation_model", VOCAL_MODELS, editable=True,
                                     tip=i18n.t("tabs.PrepareTab.__init__.21"))
        self.mode_combo.currentIndexChanged.connect(self._update_mode)
        f2.choice(i18n.t("tabs.PrepareTab.__init__.22"), "dereverb_model", DEREVERB_MODELS)
        f2.choice(i18n.t("tabs.PrepareTab.__init__.23"), "denoise_model", DENOISE_MODELS)
        f2.integer(i18n.t("tabs.PrepareTab.__init__.24"), "separation_batch_size", 1, 16,
                   tip=i18n.t("tabs.PrepareTab.__init__.25"))
        f2.integer(i18n.t("tabs.PrepareTab.__init__.26"), "separation_overlap", 2, 8,
                   tip=i18n.t("tabs.PrepareTab.__init__.27"))
        f2.check(i18n.t("tabs.PrepareTab.__init__.28"), "use_autocast")
        cols.addWidget(f2, 1)
        lay.addLayout(cols)
        lay.addWidget(hint(i18n.t("tabs.PrepareTab.__init__.29")))
        self.forms = [f1, f2]
        self._prober = StreamProber(self)
        self._prober.probed.connect(self._on_probed)
        self._probe_errors: dict[str, str] = {}  # 調べられなかった動画。同じ起動の間は調べ直さない
        self._labels_added = False  # 裏で調べた説明を、まだ保存していないか

    def on_project_changed(self) -> None:
        for f in self.forms:
            f.load()
        self._update_mode()
        self._fill()

    def _update_mode(self) -> None:
        # BandIt v2 だけで分けるときは、声の分離モデルは使わない
        p = self.project
        self.vocal_combo.setEnabled(p is None or p.settings.separation_mode != "dialogue")

    def _fill(self) -> None:
        self.table.setRowCount(0)
        p = self.project
        _set_video_columns(self.table, self.LEAD, [i18n.t("tabs.PrepareTab._fill.1")], -1)
        if not p:
            return
        path_col = self.table.columnCount() - 1
        for v in p.videos:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, _item(v.name))
            self.table.setItem(r, 1, _item(fmt_time(v.duration) if v.duration else "-"))
            combo = QComboBox()
            self._fill_streams(combo, v)
            if not v.stream_labels and v.id not in self._probe_errors:
                self._prober.request(v.id, v.path)
            combo.currentIndexChanged.connect(lambda _, v=v, c=combo: self._set_stream(v, c))
            self.table.setCellWidget(r, 2, combo)
            ch = QComboBox()
            for key, label in [("stereo", i18n.t("tabs.PrepareTab._fill.2")), ("left", i18n.t("tabs.PrepareTab._fill.3")), ("right", i18n.t("tabs.PrepareTab._fill.4"))]:
                ch.addItem(label, key)
            ch.setCurrentIndex(max(0, ch.findData(v.channel_mode)))
            ch.currentIndexChanged.connect(lambda _, v=v, c=ch: self._set_channel(v, c))
            self.table.setCellWidget(r, 3, ch)
            ranges = v.merged_ranges()
            self.table.setItem(r, 4, _item(
                i18n.t("tabs.PrepareTab._fill.5", n=len(ranges), v=sum(e - s for s, e in ranges) / 60) if ranges else i18n.t("tabs.PrepareTab._fill.6")))
            self.table.setItem(r, path_col, _item(v.path))
        _fill_status(self.main, self.table, len(self.LEAD))
        self._update_buttons()

    def refresh_status(self) -> None:
        _fill_status(self.main, self.table, len(self.LEAD))

    def _fill_streams(self, combo: QComboBox, v: Video) -> None:
        """音声ストリームの選択肢を並べる。まだ調べていなければ、調べている途中であることを表示する。"""
        combo.blockSignals(True)
        combo.clear()
        if v.stream_labels:
            for k, label in enumerate(v.stream_labels):
                combo.addItem(label, k)
            combo.setCurrentIndex(max(0, combo.findData(v.audio_stream)))
        else:
            combo.addItem(self._probe_errors.get(v.id, i18n.t(PROBING)))
        combo.setEnabled(bool(v.stream_labels))
        combo.blockSignals(False)

    def _on_probed(self, vid: str, res) -> None:
        p = self.project
        v = p.find_video(vid) if p else None
        if v is None:
            return
        if isinstance(res, list):
            v.stream_labels = res
            self._labels_added = True
        else:
            self._probe_errors[vid] = res
        row = p.videos.index(v)
        combo = self.table.cellWidget(row, 2) if row < self.table.rowCount() else None
        if isinstance(combo, QComboBox):
            self._fill_streams(combo, v)
        # 調べ終わったら保存し、次に開くときは調べずに済ませる。未保存の編集があるときは、
        # 利用者が保存するときに一緒に残るので、ここでは保存しない
        if self._labels_added and not self._prober.busy and not p.dirty:
            p.save()
            self._labels_added = False

    def _reset_status(self, v: Video) -> None:
        v.status.clear()
        v.clear_character_status()
        self.mark_dirty()
        self._fill()

    def _set_stream(self, v: Video, combo: QComboBox) -> None:
        if combo.currentData() is not None and combo.currentData() != v.audio_stream:
            v.audio_stream = int(combo.currentData())
            self._reset_status(v)

    def _set_channel(self, v: Video, combo: QComboBox) -> None:
        if combo.currentData() != v.channel_mode:
            v.channel_mode = combo.currentData()
            self._reset_status(v)

    # ---- 選択中の動画に対する操作
    def _single_selected(self) -> Video | None:
        vids = _selected_videos(self.table, self.project) if self.project else []
        return vids[0] if len(vids) == 1 else None

    def _can_preview(self, v: Video | None) -> bool:
        return v is not None and v.status.get(SEPARATE, False) and self.project.vocals16k_path(v).exists()

    def _update_buttons(self) -> None:
        v = self._single_selected()
        self.preview_btn.setEnabled(self._can_preview(v))
        self.range_btn.setEnabled(v is not None)
        tip = i18n.t("tabs.PrepareTab._update_buttons.1") if v is None else ""
        self.preview_btn.setToolTip(tip or ("" if self._can_preview(v) else i18n.t("tabs.PrepareTab._update_buttons.2")))
        self.range_btn.setToolTip(tip or i18n.t("tabs.PrepareTab._update_buttons.3"))

    def _show_menu(self, pos) -> None:
        if self.table.indexAt(pos).row() < 0:
            return
        v = self._single_selected()
        menu = QMenu(self)
        a = menu.addAction(i18n.t("tabs.PrepareTab._show_menu.1"), self.preview)
        a.setEnabled(self._can_preview(v))
        b = menu.addAction(i18n.t("tabs.PrepareTab._show_menu.2"), self.edit_ranges)
        b.setEnabled(v is not None)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def preview(self) -> None:
        from .preview_dialogs import SeparationPreviewDialog

        v = self._single_selected()
        if not self._can_preview(v):
            self.main.status(i18n.t("tabs.PrepareTab.preview.1"))
            return
        SeparationPreviewDialog(self, self.project, v).exec()

    def edit_ranges(self) -> None:
        from .preview_dialogs import RangeDialog, warn_needs_redo

        v = self._single_selected()
        if v is None:
            self.main.status(i18n.t("tabs.PrepareTab.edit_ranges.1"))
            return
        dlg = RangeDialog(self, self.project, v)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new = dlg.result_ranges()
        if new == [[round(s, 3), round(e, 3)] for s, e in v.merged_ranges()]:
            return
        if not warn_needs_redo(self, v):
            return
        v.ranges = new
        # wav 化は動画全体を対象にするのでそのまま使える。音声分離からやり直す
        for key in (SEPARATE, DIARIZE):
            v.status.pop(key, None)
        v.clear_character_status()
        excluded = exclude_outside_ranges(v)
        self.mark_dirty()
        self.main.refresh_tabs()
        msg = i18n.t("tabs.PrepareTab.edit_ranges.2")
        if excluded:
            msg += i18n.t("tabs.PrepareTab.edit_ranges.3", excluded=excluded)
        self.main.status(msg)
        self.main.log(f"[{v.name}] {msg}")

    # ---- 動画の追加
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dragMoveEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        files = [f for f in files if Path(f).is_file()]
        if files:
            e.acceptProposedAction()
            self.add_files(files)

    def add(self) -> None:
        if not self.project:
            return
        files, _ = QFileDialog.getOpenFileNames(self, i18n.t("tabs.PrepareTab.add.1"), "", i18n.t(VIDEO_FILTER))
        self.add_files(files)

    def add_files(self, files: list[str]) -> None:
        if not self.project or not files:
            return
        known = {str(Path(v.path).resolve()).lower() for v in self.project.videos}
        errors = []

        def probe(f):
            try:
                return media.probe(f)
            except Exception as e:  # noqa: BLE001
                return e

        # まとめて足したときは、1 本ずつ待たずに並行して調べる
        with ThreadPoolExecutor(max_workers=PROBE_WORKERS) as pool:
            infos = list(pool.map(probe, files))
        for f, info in zip(files, infos):
            if isinstance(info, Exception):
                errors.append(f"{Path(f).name}: {info}")
                continue
            if not info.audio_streams:
                errors.append(i18n.t("tabs.PrepareTab.add_files.1", name=Path(f).name))
                continue
            if str(Path(f).resolve()).lower() in known:
                errors.append(i18n.t("tabs.PrepareTab.add_files.2", name=Path(f).name))
                continue
            v = Video(path=f, name=Path(f).name, duration=info.duration, has_video=info.has_video,
                      stream_labels=[a.label() for a in info.audio_streams])
            self.project.videos.append(v)
            known.add(str(Path(f).resolve()).lower())
        if errors:
            QMessageBox.warning(self, i18n.t("tabs.PrepareTab.add_files.3"), "\n".join(errors))
        self.mark_dirty()
        self.main.refresh_tabs()

    def remove(self) -> None:
        vids = _selected_videos(self.table, self.project)
        if not vids:
            return
        if QMessageBox.question(self, i18n.t("tabs.PrepareTab.remove.1"), i18n.t("tabs.PrepareTab.remove.2", n=len(vids))) \
                != QMessageBox.StandardButton.Yes:
            return
        for v in vids:
            self.project.videos.remove(v)
        self.mark_dirty()
        self.main.refresh_tabs()

    def run(self, all_: bool) -> None:
        targets = list(self.project.videos) if all_ else _selected_videos(self.table, self.project)
        if not targets:
            return
        redo = self.redo_check.isChecked()
        if redo:
            edited = [v.name for v in targets if any(t.edited for t in v.tracks.values())]
            if edited and QMessageBox.question(
                    self, i18n.t("tabs.PrepareTab.run.1"),
                    i18n.t("tabs.PrepareTab.run.2") + "\n".join(edited)) != QMessageBox.StandardButton.Yes:
                return
        run_prepare(self.main, self.project, targets, redo)


OUT_OF_RANGE_NOTE = "tabs.module.11"


def exclude_outside_ranges(v: Video) -> int:
    """処理対象の範囲の外にある区間を採用から外し、メモに「範囲外」と書く。外した数を返す。

    範囲を変えてから話者抽出をやり直すまでの間に、古い区間がそのまま書き出されないようにする。
    """
    n = 0
    for seg in (s for t in v.tracks.values() for s in t.segments):
        if seg.included and not v.in_ranges(seg.start, seg.end):
            seg.included = False
            seg.note = i18n.join_notes([seg.note, i18n.t(OUT_OF_RANGE_NOTE)])
            n += 1
    return n


def run_prepare(main, project, videos, redo: bool | set[str] = False, on_done=None) -> None:
    """wav 化と音声分離をバックグラウンドで実行し、結果を反映する。

    中断したときは、済んだ動画の結果を反映し、残りの動画を続きとして処理できるようにする。
    やり直しの指定は、残りのうちまだ何も処理していない動画にだけ引き継ぐ。
    """
    from ..pipeline.prepare import apply_prepare, new_results, prepare_videos, redo_for

    res = new_results()

    def apply():
        apply_prepare(project, res)
        if res["errors"]:
            names = {v.id: v.name for v in project.videos}
            QMessageBox.warning(main, i18n.t("tabs.run_prepare.apply.1"),
                                "\n".join(f"{names.get(k, k)}: {m}" for k, m in res["errors"].items()))

    def done(_):
        apply()
        if on_done:
            on_done(res)

    def interrupted():
        apply()
        finished = set(res["separated"]) | set(res["errors"])
        rest = [v for v in videos if v.id not in finished and project.find_video(v.id) is not None]
        if not rest:
            return None
        rest_redo = {v.id for v in rest if redo_for(redo, v) and v.id not in res["convert"]}
        return lambda: run_prepare(main, project, rest, rest_redo, on_done)

    main.run_task(i18n.t("tabs.run_prepare.1"), lambda ctx: prepare_videos(project, videos, ctx, redo, res), done,
                  on_interrupted=interrupted, on_video_done=lambda vid, step: video_done_status(project, vid, step))


# ==================================================================== 3. 話者抽出

class ExtractTab(VideoListMixin, BaseTab):
    title = "tabs.ExtractTab.1"

    def __init__(self, main):
        super().__init__(main)
        from ..pipeline.speaker import DIARIZATION_MODELS

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self._make_video_table()
        self.table.itemSelectionChanged.connect(self._update_hist)
        top.addWidget(self.table, 3)
        side = QVBoxLayout()
        box = QGroupBox(i18n.t("tabs.ExtractTab.__init__.1"))
        bl = QVBoxLayout(box)
        self.chars = CharacterChecks(i18n.t("tabs.ExtractTab.__init__.2"))
        bl.addWidget(self.chars)
        side.addWidget(box)
        self.hist = pg.PlotWidget()
        self.hist.setBackground(None)
        self.hist.setLabel("bottom", i18n.t("tabs.ExtractTab.__init__.3"))
        self.hist.setLabel("left", i18n.t("tabs.ExtractTab.__init__.4"))
        self.hist.setMinimumWidth(320)
        self.hist_line = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen((255, 80, 80), width=2))
        self.hist_line.sigPositionChangeFinished.connect(self._on_hist_line)
        side.addWidget(self.hist, 1)
        top.addLayout(side, 2)
        lay.addLayout(top, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        rb = QPushButton(i18n.t("tabs.ExtractTab.__init__.5"))
        rb.setToolTip(i18n.t("tabs.ExtractTab.__init__.6"))
        rb.clicked.connect(self.rebuild)
        row.addWidget(rb)
        self.redo_check = _redo_check(
            i18n.t("tabs.ExtractTab.__init__.7"))
        row.addWidget(self.redo_check)
        for label, all_ in [(i18n.t("tabs.ExtractTab.__init__.8"), False), (i18n.t("tabs.ExtractTab.__init__.9"), True)]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, a=all_: self.run(a))
            row.addWidget(b)
        lay.addLayout(row)

        cols = QHBoxLayout()
        f1 = SettingsForm(main, i18n.t("tabs.ExtractTab.__init__.10"))
        self.hist_char = QComboBox()
        self.hist_char.currentIndexChanged.connect(self._on_character_changed)
        f1.add_row(i18n.t("tabs.ExtractTab.__init__.11"), self.hist_char,
                   tip=i18n.t("tabs.ExtractTab.__init__.12"))
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0, 1)
        self.thr.setSingleStep(0.01)
        self.thr.setDecimals(3)
        self.thr.valueChanged.connect(self._on_threshold_changed)
        f1.add_row(i18n.t("tabs.ExtractTab.__init__.13"), self.thr,
                   tip=i18n.t("tabs.ExtractTab.__init__.14"))
        f1.double(i18n.t("tabs.ExtractTab.__init__.15"), "extend_margin", 0, 0.3, 0.01, 2,
                  tip=i18n.t("tabs.ExtractTab.__init__.16"))
        f1.double(i18n.t("tabs.ExtractTab.__init__.17"), "segment_weight", 0, 1, 0.05, 2,
                  tip=i18n.t("tabs.ExtractTab.__init__.18"))
        f1.double(i18n.t("tabs.ExtractTab.__init__.19"), "min_turn", 0.1, 3, 0.1, 2, " s")
        f1.choice(i18n.t("tabs.ExtractTab.__init__.20"), "diarization_model", DIARIZATION_MODELS, editable=True,
                  tip=i18n.t("tabs.ExtractTab.__init__.21"))
        cols.addWidget(f1)
        f2 = SettingsForm(main, i18n.t("tabs.ExtractTab.__init__.22"))
        f2.double(i18n.t("tabs.ExtractTab.__init__.23"), "merge_gap", 0, 3, 0.05, 2, " s",
                  tip=i18n.t("tabs.ExtractTab.__init__.24"))
        f2.double(i18n.t("tabs.ExtractTab.__init__.25"), "min_duration", 0.5, 10, 0.5, 1, " s")
        f2.double(i18n.t("tabs.ExtractTab.__init__.26"), "max_duration", 3, 60, 1, 1, " s",
                  tip=i18n.t("tabs.ExtractTab.__init__.27"))
        f2.double(i18n.t("tabs.ExtractTab.__init__.28"), "pad_start", 0, 1, 0.01, 2, " s")
        f2.double(i18n.t("tabs.ExtractTab.__init__.29"), "pad_end", 0, 1, 0.01, 2, " s")
        f2.double(i18n.t("tabs.ExtractTab.__init__.30"), "split_silence", 0.05, 1, 0.01, 2, " s")
        cols.addWidget(f2)
        lay.addLayout(cols)
        self.forms = [f1, f2]

    def on_project_changed(self) -> None:
        from ..pipeline.speaker import has_reference

        for f in self.forms:
            f.load()
        p = self.project
        self._fill_video_table()
        self.chars.fill(p, {c.id: i18n.t("tabs.ExtractTab.on_project_changed.1") for c in (p.characters if p else []) if not has_reference(p, c)})
        cur = self.hist_char.currentData()
        self.hist_char.blockSignals(True)
        self.hist_char.clear()
        for c in (p.characters if p else []):
            self.hist_char.addItem(c.name, c.id)
        self.hist_char.setCurrentIndex(max(0, self.hist_char.findData(cur)))
        self.hist_char.blockSignals(False)
        self._on_character_changed()

    def _on_character_changed(self) -> None:
        """しきい値の欄とヒストグラムを、選んだキャラクターのものにする。"""
        p = self.project
        cid = self.hist_char.currentData()
        self.thr.setEnabled(cid is not None)
        self.thr.blockSignals(True)
        self.thr.setValue(p.threshold_of(cid) if p and cid else 0.0)
        self.thr.blockSignals(False)
        self._update_hist()

    def _on_threshold_changed(self, value: float) -> None:
        p = self.project
        c = p.find_character(self.hist_char.currentData()) if p else None
        if c is None:
            return
        c.threshold = round(float(value), 3)
        self.mark_dirty()
        self.hist_line.setValue(value)

    def _on_hist_line(self, line) -> None:
        self.thr.setValue(float(line.value()))

    def _update_hist(self) -> None:
        from ..pipeline.speaker import turn_scores

        self.hist.clear()
        p = self.project
        if p is None:
            return
        cid = self.hist_char.currentData()
        vids = _selected_videos(self.table, p) or p.videos
        sims, w = [], []
        for v in vids if cid else []:
            for i, sc in turn_scores(v.turns, cid, p.settings.segment_weight).items():
                sims.append(sc[0])
                w.append(v.turns[i].end - v.turns[i].start)
        if sims:
            hist, edges = np.histogram(sims, bins=40, range=(min(-0.1, min(sims)), 1.0), weights=w)
            self.hist.addItem(pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], height=hist, brush=(90, 140, 220, 160)))
        self.hist.setTitle(i18n.t("tabs.ExtractTab._update_hist.1", currentText=self.hist_char.currentText()) if cid else "")
        self.hist_line.setValue(p.threshold_of(cid) if cid else p.settings.similarity_threshold)
        self.hist.addItem(self.hist_line)

    def _checked_characters(self) -> list[str] | None:
        cids = self.chars.checked_ids()
        if not cids:
            QMessageBox.information(self, i18n.t("tabs.ExtractTab._checked_characters.1"), i18n.t("tabs.ExtractTab._checked_characters.2"))
            return None
        return cids

    def _confirm_overwrite(self, jobs) -> bool:
        p = self.project
        edited = []
        for v, cids in jobs:
            for cid in cids:
                tr = v.tracks.get(cid)
                if tr and (tr.edited or any(s.reviewed for s in tr.segments)):
                    edited.append(f"{v.name}  {p.find_character(cid).name}")
        if not edited:
            return True
        return QMessageBox.question(
            self, i18n.t("tabs.ExtractTab._confirm_overwrite.1"),
            i18n.t("tabs.ExtractTab._confirm_overwrite.2")
            + "\n".join(edited)) == QMessageBox.StandardButton.Yes

    def run(self, all_: bool) -> None:
        cids = self._checked_characters()
        if cids is None:
            return
        videos = [v for v in self._targets(self.table, all_) if v.status.get(SEPARATE)]
        if not videos:
            QMessageBox.information(self, i18n.t("tabs.ExtractTab.run.1"), i18n.t("tabs.ExtractTab.run.2"))
            return
        redo = self.redo_check.isChecked()
        jobs = [(v, todo) for v in videos
                if (todo := [c for c in cids if redo or not v.get_status(char_key(EXTRACT, c))])]
        if not jobs:
            QMessageBox.information(self, i18n.t("tabs.ExtractTab.run.1"), _not_done_message(i18n.t("tabs.ExtractTab.run.1")))
            return
        if self._confirm_overwrite(jobs):
            self._start_extract(jobs, i18n.t("tabs.ExtractTab.run.1"), rebuild=False)

    def rebuild(self) -> None:
        from ..pipeline.speaker import needs_diarization

        p = self.project
        cids = self._checked_characters()
        if cids is None:
            return
        videos = [v for v in (_selected_videos(self.table, p) or p.videos) if v.status.get(DIARIZE)]
        stale = [v.name for v in videos if needs_diarization(p, v)]
        if stale:
            QMessageBox.information(self, i18n.t("tabs.ExtractTab.rebuild.1"), i18n.t("tabs.ExtractTab.rebuild.2") + "\n".join(stale))
        jobs = [(v, cids) for v in videos if not needs_diarization(p, v)]
        if jobs and self._confirm_overwrite(jobs):
            self._start_extract(jobs, i18n.t("tabs.ExtractTab.rebuild.1"), rebuild=True)

    def _start_extract(self, jobs, title: str, rebuild: bool) -> None:
        from ..pipeline.speaker import extract_videos

        p = self.project
        res: dict = {}

        def done(_):
            apply_extract(p, res)
            self._update_hist()
            if rebuild:
                n = sum(len(segs) for _, by_char, _ in res.values() for segs in by_char.values())
                self.main.status(i18n.t("tabs.ExtractTab._start_extract.done.2", n=n))

        def interrupted():
            # 済んだ動画の結果を反映し、残りの動画を続きとして処理する
            apply_extract(p, res)
            rest = [(v, c) for v, c in jobs if v.id not in res and p.find_video(v.id) is not None]
            return (lambda: self._start_extract(rest, title, rebuild)) if rest else None

        self.main.run_task(title, lambda ctx: extract_videos(p, jobs, ctx, res), done, on_interrupted=interrupted,
                           on_video_done=lambda vid, step: video_done_status(p, vid, step, extracted=res))


def apply_extract(project, res) -> None:
    """extract_videos の結果を反映する。作ったキャラクターの区間だけを置き換え、ほかのキャラクターの区間は残す。"""
    from ..pipeline.speaker import transcribed

    for vid, (turns, segs_by_char, diarized) in res.items():
        v = project.find_video(vid)
        if v is None:
            continue
        v.turns = turns
        v.status[DIARIZE] = True
        if diarized:
            v.diarization = project.settings.diarization_model
        for cid, segs in segs_by_char.items():
            if project.find_character(cid) is None:
                continue
            tr = v.track(cid)
            tr.segments, tr.edited = segs, False
            # MOSS で話者分離して、採用する区間がすべて文章を持っていれば、文字起こしは済んでいる
            tr.status = {EXTRACT: True, TRANSCRIBE: transcribed(segs)}


# ==================================================================== 4. 文字起こし

class TranscribeTab(VideoListMixin, BaseTab):
    title = "tabs.TranscribeTab.1"

    def __init__(self, main):
        super().__init__(main)
        from ..pipeline.transcribe import ASR_MODELS, PUNCTUATION_MODES

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self._make_video_table()
        top.addWidget(self.table, 3)
        box = QGroupBox(i18n.t("tabs.TranscribeTab.__init__.1"))
        bl = QVBoxLayout(box)
        self.chars = CharacterChecks(i18n.t("tabs.TranscribeTab.__init__.2"))
        bl.addWidget(self.chars)
        bl.addStretch(1)
        top.addWidget(box, 1)
        lay.addLayout(top, 1)
        row = QHBoxLayout()
        self.only_empty = QRadioButton(i18n.t("tabs.TranscribeTab.__init__.3"))
        self.all_segs = QRadioButton(i18n.t("tabs.TranscribeTab.__init__.4"))
        self.only_empty.setChecked(True)
        row.addWidget(self.only_empty)
        row.addWidget(self.all_segs)
        self.include_excluded = QCheckBox(i18n.t("tabs.TranscribeTab.__init__.5"))
        row.addWidget(self.include_excluded)
        row.addStretch(1)
        self.redo_check = _redo_check(
            i18n.t("tabs.TranscribeTab.__init__.6"))
        row.addWidget(self.redo_check)
        for label, all_ in [(i18n.t("tabs.TranscribeTab.__init__.7"), False), (i18n.t("tabs.TranscribeTab.__init__.8"), True)]:
            b = QPushButton(label)
            b.clicked.connect(lambda _, a=all_: self.run(a))
            row.addWidget(b)
        lay.addLayout(row)

        self.form = SettingsForm(main, i18n.t("tabs.TranscribeTab.__init__.9"))
        self.form.choice(i18n.t("tabs.TranscribeTab.__init__.10"), "asr_model", ASR_MODELS, editable=True,
                         tip=i18n.t("tabs.TranscribeTab.__init__.11"))
        self.form.choice(i18n.t("tabs.TranscribeTab.__init__.12"), "asr_punctuation", PUNCTUATION_MODES,
                         tip=i18n.t("tabs.TranscribeTab.__init__.13"))
        self.form.integer(i18n.t("tabs.TranscribeTab.__init__.14"), "asr_beam_size", 1, 10, tip=i18n.t("tabs.TranscribeTab.__init__.15"))
        self.form.text(i18n.t("tabs.TranscribeTab.__init__.16"), "asr_initial_prompt", i18n.t("tabs.TranscribeTab.__init__.17"),
                       tip=i18n.t("tabs.TranscribeTab.__init__.18"))
        lay.addWidget(self.form)

    def on_project_changed(self) -> None:
        self.form.load()
        self._fill_video_table()
        p = self.project
        # 話者抽出がどの動画でも済んでいないキャラクターには、文字起こしする区間がない
        self.chars.fill(p, {c.id: i18n.t("tabs.TranscribeTab.on_project_changed.1") for c in (p.characters if p else [])
                            if not any(v.get_status(char_key(EXTRACT, c.id)) for v in p.videos)})

    def run(self, all_: bool) -> None:
        cids = self.chars.checked_ids()
        if not cids:
            QMessageBox.information(self, i18n.t("tabs.TranscribeTab.run.1"), i18n.t("tabs.TranscribeTab.run.2"))
            return
        # 話者抽出が済んでいない組は、区間が古いか空なので文字起こししない
        pairs = [(v, cid, v.tracks[cid]) for v in self._targets(self.table, all_) for cid in cids
                 if v.get_status(char_key(EXTRACT, cid)) and v.tracks[cid].segments]
        if pairs and not self.redo_check.isChecked():
            pairs = [x for x in pairs if not x[2].status.get(TRANSCRIBE)]
            if not pairs:
                QMessageBox.information(self, i18n.t("tabs.TranscribeTab.run.1"), _not_done_message(i18n.t("tabs.TranscribeTab.run.1")))
                return
        targets = []
        for v, cid, tr in pairs:
            segs = [s for s in tr.segments if (s.included or self.include_excluded.isChecked())
                    and (self.all_segs.isChecked() or not s.text)]
            targets.append((v, cid, [s.copy() for s in segs]))
        if not any(segs for _, _, segs in targets):
            QMessageBox.information(self, i18n.t("tabs.TranscribeTab.run.1"), i18n.t("tabs.TranscribeTab.run.3"))
            return
        self._start_transcribe(targets)

    def _start_transcribe(self, targets) -> None:
        from ..pipeline.transcribe import transcribe_segments

        p = self.project
        res: dict = {}

        def interrupted():
            apply_transcribe(p, targets, res, finished=False)
            # 残りの区間を続きとして文字起こしする。区間はその時点のものを使う
            rest = []
            for v, cid, segs in targets:
                if p.find_video(v.id) is None:
                    continue
                cur = {s.id: s for s in v.segments_of(cid)}
                left = [cur[s.id].copy() for s in segs if s.id not in res and s.id in cur]
                if left:
                    rest.append((v, cid, left))
            return (lambda: self._start_transcribe(rest)) if rest else None

        self.main.run_task(i18n.t("tabs.TranscribeTab._start_transcribe.1"),
                           lambda ctx: transcribe_segments(p, [(v, segs) for v, _, segs in targets], ctx, results=res),
                           lambda _: apply_transcribe(p, targets, res), on_interrupted=interrupted,
                           on_video_done=lambda vid, step: video_done_status(p, vid, step, transcribing=(targets, res)))


def apply_transcribe(project, targets, res, finished: bool = True) -> None:
    """文字起こしの結果を区間に反映する。targets は (動画, キャラクターの id, 対象の区間) の並び。

    finished が False なら中断したときで、対象の区間がすべて済んだものだけを文字起こし済みにする。
    """
    for v, cid, segs in targets:
        tr = v.track(cid)
        for s in tr.segments:
            if s.id in res:
                s.text, s.asr_logprob = res[s.id]
        if finished or all(s.id in res for s in segs):
            tr.status[TRANSCRIBE] = True


# ==================================================================== 6. 書き出し

class ExportTab(BaseTab):
    title = "tabs.ExportTab.1"
    # 3 列目の既定の Style キャプションは、Irodori-TTS v5 向けのときだけ出す
    CHAR_COLUMNS = ["tabs.ExportTab.2", "speaker", "tabs.ExportTab.3", "tabs.ExportTab.6", "tabs.ExportTab.4"]

    def __init__(self, main):
        super().__init__(main)
        lay = QVBoxLayout(self)
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel(i18n.t("tabs.ExportTab.__init__.1")))
        self.dir_label = QLabel()
        dir_row.addWidget(self.dir_label, 1)
        b = QPushButton(i18n.t("tabs.ExportTab.__init__.2"))
        b.clicked.connect(self.choose_dir)
        dir_row.addWidget(b)
        lay.addLayout(dir_row)

        box = QGroupBox(i18n.t("tabs.ExportTab.__init__.3"))
        bl = QVBoxLayout(box)
        self.char_table = QTableWidget(0, len(self.CHAR_COLUMNS))
        self.char_table.setHorizontalHeaderLabels([i18n.t(c) for c in self.CHAR_COLUMNS])
        self.char_table.verticalHeader().setVisible(False)
        hh = self.char_table.horizontalHeader()
        for c in range(len(self.CHAR_COLUMNS)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c in (2, 3) else QHeaderView.ResizeMode.ResizeToContents)
        self.char_table.setMaximumHeight(160)
        self.char_table.itemChanged.connect(self._on_char_changed)
        bl.addWidget(self.char_table)
        lay.addWidget(box)
        self._filling = False

        cols = QHBoxLayout()
        f1 = SettingsForm(main, i18n.t("tabs.ExportTab.__init__.4"))
        self.sr_combo = f1.choice(i18n.t("tabs.ExportTab.__init__.5"), "export_sample_rate",
                                  [(48000, "48000 Hz"), (44100, "44100 Hz"), (24000, "24000 Hz"), (22050, "22050 Hz")])
        self.sr_warn = QLabel()
        self.sr_warn.setWordWrap(True)
        self.sr_warn.setStyleSheet("color: #e0a030;")
        self.sr_warn.hide()
        f1.form.addRow("", self.sr_warn)
        f1.choice(i18n.t("tabs.ExportTab.__init__.6"), "export_source", [("vocals", i18n.t("tabs.ExportTab.__init__.7")), ("original", i18n.t("tabs.ExportTab.__init__.8"))])
        f1.double(i18n.t("tabs.ExportTab.__init__.9"), "export_lufs", -40, -10, 1, 1, " LUFS")
        f1.double(i18n.t("tabs.ExportTab.__init__.10"), "export_fade_ms", 0, 50, 1, 1, " ms", tip=i18n.t("tabs.ExportTab.__init__.11"))
        f1.double(i18n.t("tabs.ExportTab.__init__.12"), "min_duration", 0.5, 10, 0.5, 1, " s")
        f1.double(i18n.t("tabs.ExportTab.__init__.13"), "max_duration", 3, 60, 1, 1, " s")
        cols.addWidget(f1)

        from ..pipeline.metadata import TARGETS

        f2 = SettingsForm(main, i18n.t("tabs.ExportTab.__init__.14"))
        self.target_combo = QComboBox()
        for k, t in TARGETS.items():
            self.target_combo.addItem(i18n.t(t.label), k)
        self.target_combo.currentIndexChanged.connect(self._on_target_changed)
        self.target_desc = hint("")
        target_box = QWidget()
        tv = QVBoxLayout(target_box)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.target_combo)
        tv.addWidget(self.target_desc)
        f2.form.addRow(i18n.t("tabs.ExportTab.__init__.15"), target_box)
        f2.text(i18n.t("tabs.ExportTab.__init__.16"), "export_prefix")
        split = f2.check(i18n.t("tabs.ExportTab.__init__.17"), "export_split",
                         tip=i18n.t("tabs.ExportTab.__init__.18"))
        split.toggled.connect(lambda _: self.on_shown())
        cols.addWidget(f2, 1)
        lay.addLayout(cols)
        self.forms = [f1, f2]
        self.sr_combo.currentIndexChanged.connect(lambda _: self._update_target_info())

        row = QHBoxLayout()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        run = QPushButton(i18n.t("tabs.ExportTab.__init__.19"))
        run.clicked.connect(self.run)
        row.addWidget(run)
        lay.addLayout(row)
        lay.addStretch(1)

    def _on_target_changed(self) -> None:
        p = self.project
        key = self.target_combo.currentData()
        if p is not None and key and key != p.settings.export_target:
            p.settings.export_target = key
            self.mark_dirty()
        self._update_target_info()

    def _uses_caption(self) -> bool:
        return uses_caption(self.project)

    def _update_target_info(self) -> None:
        """選んだ書き出し形式の説明、書き出すファイル、推奨サンプルレートを表示する。"""
        from ..pipeline.metadata import FORMATS, TARGETS, target_formats

        p = self.project
        t = TARGETS.get(p.settings.export_target) if p else None
        if t is None:
            self.target_desc.setText("")
            self.sr_warn.hide()
            return
        files = i18n.join_notes(FORMATS[k].label for k in target_formats(t) if k in FORMATS)
        self.target_desc.setText(i18n.t("tabs.ExportTab._update_target_info.1", description=i18n.t(t.description),
                                        files=files))
        rec = t.recommended_sample_rate
        self.sr_warn.setText(i18n.t("tabs.ExportTab._update_target_info.2", label=i18n.t(t.label), rec=rec))
        self.sr_warn.setVisible(bool(rec) and rec != p.settings.export_sample_rate)
        self._fill_characters()

    def _out_dir(self) -> Path:
        p = self.project
        return Path(p.settings.export_dir) if p.settings.export_dir else p.default_export_dir()

    def on_project_changed(self) -> None:
        for f in self.forms:
            f.load()
        if self.project:
            self.target_combo.blockSignals(True)
            self.target_combo.setCurrentIndex(max(0, self.target_combo.findData(self.project.settings.export_target)))
            self.target_combo.blockSignals(False)
            self._update_target_info()
        self.on_shown()

    def _fill_characters(self) -> None:
        from ..pipeline.export import export_targets

        p = self.project
        self._filling = True
        self.char_table.setRowCount(0)
        caption = self._uses_caption()
        style = uses_style_caption(p)
        # キャプションを使わない書き出し形式では、キャプションの列を出さず入力も求めない
        self.char_table.setColumnHidden(2, not caption)
        self.char_table.setColumnHidden(3, not style)
        self.char_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents if caption else QHeaderView.ResizeMode.Stretch)
        # Style キャプションを使う形式では、既定のキャプションは Voice キャプションにあたる
        self.char_table.setHorizontalHeaderItem(
            2, QTableWidgetItem(i18n.t("tabs.ExportTab.5" if style else "tabs.ExportTab.3")))
        note = ""
        if caption:
            note = i18n.t("tabs.ExportTab._fill_characters.4" if style else "tabs.ExportTab._fill_characters.2")
        self.char_table.setToolTip(i18n.t("tabs.ExportTab._fill_characters.1") + note)
        for k, c in enumerate(p.characters if p else []):
            self.char_table.insertRow(k)
            chk = QTableWidgetItem(c.name)
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked if c.export else Qt.CheckState.Unchecked)
            self.char_table.setItem(k, 0, chk)
            self.char_table.setItem(k, 1, _item(c.speaker_id, editable=True))
            self.char_table.setItem(k, 2, _item(c.caption, editable=True))
            self.char_table.setItem(k, 3, _item(c.style_caption, editable=True))
            t = export_targets(p, [c])
            self.char_table.setItem(k, 4, _item(i18n.t("tabs.ExportTab._fill_characters.3", n=len(t), v=sum(s.duration for _, _, s in t) / 60)))
        self._filling = False

    def _on_char_changed(self, item) -> None:
        if self._filling or not self.project:
            return
        c = self.project.characters[item.row()]
        if item.column() == 0:
            c.export = item.checkState() == Qt.CheckState.Checked
        elif item.column() == 1:
            c.speaker_id = item.text().strip()
        elif item.column() == 2:
            c.caption = item.text().strip()
        elif item.column() == 3:
            c.style_caption = item.text().strip()
        self.mark_dirty()
        self.on_shown()

    def _export_characters(self) -> list:
        return [c for c in self.project.characters if c.export]

    def _stale(self, chars) -> list[tuple]:
        """書き出すキャラクターのうち、話者抽出が済んでいない動画との組。"""
        return [(v, c) for c in chars for v in self.project.videos if not v.get_status(char_key(EXTRACT, c.id))]

    def on_shown(self) -> None:
        from ..pipeline.export import export_targets

        p = self.project
        if p is None:
            return
        out = self._out_dir()
        self.dir_label.setText(str(out))
        if self.char_table.rowCount() != len(p.characters):
            self._fill_characters()
        chars = self._export_characters()
        t = export_targets(p, chars)
        sec = sum(s.duration for _, _, s in t)
        empty = sum(1 for _, _, s in t if not s.text.strip())
        stale = self._stale(chars)
        where = ""
        if p.settings.export_split:
            where = i18n.t("tabs.ExportTab.on_shown.1")
        elif len(chars) > 1:
            where = i18n.t("tabs.ExportTab.on_shown.2")
        self.summary.setText((i18n.t("tabs.ExportTab.on_shown.3", n=len(chars), n2=len(t), v=sec / 60) if chars
                              else i18n.t("tabs.ExportTab.on_shown.4"))
                             + where
                             + (i18n.t("tabs.ExportTab.on_shown.5", empty=empty) if empty else "")
                             + (i18n.t("tabs.ExportTab.on_shown.6", n=len(stale)) if stale else ""))

    def choose_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, i18n.t("tabs.ExportTab.choose_dir.1"), str(self._out_dir()))
        if d:
            self.project.settings.export_dir = d
            self.mark_dirty()
            self.on_shown()

    def _confirm_unextracted(self, chars) -> bool:
        """話者抽出が済んでいない動画とキャラクターの組があれば、書き出してよいか確認する。"""
        stale = self._stale(chars)
        if not stale:
            return True
        old = [i18n.t("tabs.ExportTab._confirm_unextracted.1", name=v.name, name2=c.name, n=len(n)) for v, c in stale if (n := [s for s in v.segments_of(c.id) if s.included])]
        none = [f"{v.name}  {c.name}" for v, c in stale if not any(s.included for s in v.segments_of(c.id))]
        lines = [i18n.t("tabs.ExportTab._confirm_unextracted.2")]
        if old:
            lines += ["", i18n.t("tabs.ExportTab._confirm_unextracted.3")] + old
        if none:
            lines += ["", i18n.t("tabs.ExportTab._confirm_unextracted.4")] + none
        lines += ["", i18n.t("tabs.ExportTab._confirm_unextracted.5")]
        return QMessageBox.question(self, i18n.t("tabs.ExportTab._confirm_unextracted.6"), "\n".join(lines)) \
            == QMessageBox.StandardButton.Yes

    def run(self) -> None:
        from ..pipeline.export import export_dataset

        chars = self._export_characters()
        if not chars:
            QMessageBox.information(self, i18n.t("tabs.ExportTab.run.1"), i18n.t("tabs.ExportTab.run.2"))
            return
        if not self._confirm_unextracted(chars):
            return
        out = self._out_dir()

        def done(res):
            QMessageBox.information(
                self, i18n.t("tabs.ExportTab.run.done.1"),
                i18n.t("tabs.ExportTab.run.done.2", res=res['count'], v=res['seconds'] / 60, res2=res['dir'], v2=', '.join(res['files']) or i18n.t("tabs.ExportTab.run.none"))
                + (i18n.t("tabs.ExportTab.run.done.3", res=res['empty_text']) if res["empty_text"] else ""))
        self.main.run_task(i18n.t("tabs.ExportTab.run.1"), lambda ctx: export_dataset(self.project, out, chars, ctx), done, heavy=False)


__all__ = ["ReferenceTab", "PrepareTab", "ExtractTab", "TranscribeTab", "ExportTab",
           "run_prepare", "apply_extract", "apply_transcribe", "video_done_status", "next_step"]

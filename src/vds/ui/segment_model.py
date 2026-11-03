"""確認画面の区間一覧のモデルと、一覧の絞り込み。

列ごとの表示、並べ替えの値、編集できる項目は COLUMNS にまとめて定義する。
列を足すときは COLUMNS に 1 行足し、列番号の定数を合わせる。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Callable

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt
from PyQt6.QtGui import QBrush, QColor

from ..pipeline.segmenter import MID_SOUND_NOTE
from ..project import Segment
from .common import fmt_time
from .. import i18n

EXCLUDED_BG = QColor(128, 128, 128, 45)  # 採用しない区間の背景
EXCLUDED_FG = QColor(140, 140, 140)  # 採用しない区間の文字
OUT_OF_RANGE_BG = QColor(230, 160, 40, 110)  # 長さが書き出しの範囲外の区間の、長さの列の背景


@dataclass(frozen=True)
class Column:
    title: str
    # 既定の幅を決めるための見本の文字列。None の列は表の残りの幅を受け取る
    sample: str | None
    sort_key: Callable[[Segment, int], Any]  # (区間, 行) から並べ替えの値を返す
    display: Callable[[Segment, int], Any] | None = None  # 表示する値。None なら文字を出さない
    check_attr: str = ""  # チェックボックスにする Segment の属性
    edit_attr: str = ""  # 一覧で直接編集できる Segment の属性
    right: bool = False  # 右寄せにする
    video: bool = False  # 区間の動画の名前を出す列。全動画を並べるときだけ表示する


# 文字起こしは長いので一番右に置き、表の残りの幅を受け取らせる。
# 時刻の見本は 1 時間未満の表示に合わせる。メモは短いことが多いので狭くし、必要なら手で広げてもらう
COLUMNS = [
    Column("segments.module.1", "segments.module.1", lambda s, r: int(s.included), check_attr="included"),
    Column("segments.module.2", "segments.module.2", lambda s, r: int(s.reviewed), check_attr="reviewed"),
    Column("#", "000", lambda s, r: r, lambda s, r: r + 1, right=True),
    # 並べ替えの値は行の番号にする。全動画を並べるときは、動画の順、開始時刻の順に並んでいる
    Column("segments.module.3", "segments.module.4", lambda s, r: r, video=True),
    Column("segments.module.5", "00:00.000", lambda s, r: s.start, lambda s, r: fmt_time(s.start), right=True),
    Column("segments.module.6", "00:00.000", lambda s, r: s.end, lambda s, r: fmt_time(s.end), right=True),
    Column("segments.module.7", "00.00", lambda s, r: s.duration, lambda s, r: f"{s.duration:.2f}", right=True),
    Column("segments.module.8", "0.000", lambda s, r: s.similarity, lambda s, r: f"{s.similarity:.3f}", right=True),
    Column("segments.module.9", "segments.module.10", lambda s, r: s.note, lambda s, r: s.note, edit_attr="note"),
    Column("segments.module.11", None, lambda s, r: s.text, lambda s, r: s.text, edit_attr="text"),
]
C_INC, C_REV, C_NO, C_VIDEO, C_START, C_END, C_DUR, C_SIM, C_NOTE, C_TEXT = range(len(COLUMNS))
COLUMN_SAMPLES = {c: col.sample for c, col in enumerate(COLUMNS) if col.sample is not None}


def sim_color(v: float) -> QColor:
    """類似度の背景色。0.3 以下は赤、0.8 以上は緑で、その間はなめらかに変える。"""
    v = max(0.0, min(1.0, (v - 0.3) / 0.5))
    return QColor(int(220 - 150 * v), int(90 + 110 * v), 90, 90)


def _tooltip(s: Segment) -> str:
    text = i18n.t("segments._tooltip.1", seg_similarity=s.seg_similarity, cluster_similarity=s.cluster_similarity, speaker=s.speaker)
    if s.asr_logprob is not None:
        text += f"\nASR logprob {s.asr_logprob:.2f}"
    return text


class SegmentTableModel(QAbstractTableModel):
    """区間を開始時刻順に並べる。複数の動画の区間を並べるときは、動画の順、開始時刻の順にする。

    チェックや文字の編集は、区間を直接変えずに on_edit(区間 id, 属性名, 値) で知らせる。
    確認画面が元に戻す操作の記録を取ってから反映するため。
    """

    def __init__(self, on_edit: Callable[[str, str, object], None]):
        super().__init__()
        self.segments: list[Segment] = []
        self.video_names: dict[str, str] = {}  # 区間の id ごとの動画の名前。複数の動画を並べるときだけ入る
        # 書き出しの最短と最大の長さ。範囲外の区間の長さに色を付けるのに使う
        self.min_duration = 0.0
        self.max_duration = 1e9
        self._on_edit = on_edit

    def set_segments(self, segs: list[Segment], videos: dict[str, tuple[int, str]] | None = None) -> None:
        """区間を並べ直す。videos は区間の id ごとの (動画の順番, 動画の名前) で、複数の動画を並べるときに渡す。"""
        self.beginResetModel()
        if videos:
            self.segments = sorted(segs, key=lambda s: (videos[s.id][0], s.start))
            self.video_names = {sid: name for sid, (_, name) in videos.items()}
        else:
            self.segments = sorted(segs, key=lambda s: s.start)
            self.video_names = {}
        self.endResetModel()

    def refresh_rows(self) -> None:
        if self.segments:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.segments) - 1, len(COLUMNS) - 1))

    def row_of(self, seg_id: str) -> int:
        return next((i for i, s in enumerate(self.segments) if s.id == seg_id), -1)

    def length_ok(self, s: Segment) -> bool:
        """区間の長さが書き出しの範囲に入っているか。"""
        return self.min_duration <= s.duration <= self.max_duration

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.segments)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return i18n.t(COLUMNS[section].title)
        return None

    def flags(self, index):
        col = COLUMNS[index.column()]
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if col.check_attr:
            f |= Qt.ItemFlag.ItemIsUserCheckable
        if col.edit_attr:
            f |= Qt.ItemFlag.ItemIsEditable
        return f

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        s, r, c = self.segments[index.row()], index.row(), index.column()
        col = COLUMNS[c]
        R = Qt.ItemDataRole
        if role == R.CheckStateRole and col.check_attr:
            return Qt.CheckState.Checked if getattr(s, col.check_attr) else Qt.CheckState.Unchecked
        if role in (R.DisplayRole, R.EditRole):
            if col.video:
                return self.video_names.get(s.id, "")
            return col.display(s, r) if col.display else None
        if role == R.UserRole:
            return col.sort_key(s, r)
        if role == R.ToolTipRole:
            return self.video_names.get(s.id, "") if col.video else _tooltip(s)
        if role == R.BackgroundRole:
            return self._background(s, c)
        if role == R.ForegroundRole and not s.included and c != C_SIM:
            return QBrush(EXCLUDED_FG)
        if role == R.TextAlignmentRole and col.right:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def _background(self, s: Segment, c: int) -> QBrush | None:
        if c == C_SIM:
            return QBrush(sim_color(s.similarity))
        if c == C_DUR and not self.length_ok(s):
            return QBrush(OUT_OF_RANGE_BG)
        if not s.included:
            return QBrush(EXCLUDED_BG)
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if not index.isValid():
            return False
        s, col = self.segments[index.row()], COLUMNS[index.column()]
        if role == Qt.ItemDataRole.CheckStateRole and col.check_attr:
            self._on_edit(s.id, col.check_attr, Qt.CheckState(value) == Qt.CheckState.Checked)
            return True
        if role == Qt.ItemDataRole.EditRole and col.edit_attr:
            self._on_edit(s.id, col.edit_attr, str(value))
            return True
        return False


# 絞り込みの種類。(表示名のキー, 区間を表示するか)
FILTERS: list[tuple[str, Callable[[Segment, SegmentTableModel], bool]]] = [
    ("segments.module.12", lambda s, m: True),
    ("segments.module.13", lambda s, m: s.included),
    ("segments.module.14", lambda s, m: not s.included),
    ("segments.module.15", lambda s, m: not s.reviewed),
    ("segments.module.16", lambda s, m: not m.length_ok(s)),
    # メモは書いたときの言語で残っているので、どの言語の文言でも見分ける
    (MID_SOUND_NOTE, lambda s, m: any(n in s.note for n in i18n.variants(MID_SOUND_NOTE))),
]


def normalize_text(text: str) -> str:
    """検索で比べるための形にする。全角と半角、大文字と小文字の違いを無視する。"""
    return unicodedata.normalize("NFKC", text).casefold()


class SegmentFilter(QSortFilterProxyModel):
    """絞り込みの種類、類似度の下限、文字起こしの検索で区間を絞り込み、列ごとの値で並べ替える。"""

    MODES = [name for name, _ in FILTERS]

    def __init__(self):
        super().__init__()
        self.mode = 0
        self.min_sim = 0.0
        self.words: list[str] = []
        # 検索に合わなくなっても表示し続ける区間。文字起こしを直している区間が、直した途端に消えないようにする。
        # 絞り込みの条件を変えたら外す
        self.keep_id: str | None = None
        self.setSortRole(Qt.ItemDataRole.UserRole)

    def set_filter(self, mode: int, min_sim: float, text: str = "") -> None:
        """mode は MODES の番号。text は空白で区切った語で、すべてを含む文字起こしの区間を残す。"""
        self.mode, self.min_sim = mode, min_sim
        self.words = normalize_text(text).split()
        self.keep_id = None
        self.invalidateFilter()

    def matches(self, s: Segment) -> bool:
        if not self.words or s.id == self.keep_id:
            return True
        text = normalize_text(s.text)
        return all(w in text for w in self.words)

    def filterAcceptsRow(self, row, parent):
        m: SegmentTableModel = self.sourceModel()
        s = m.segments[row]
        return s.similarity >= self.min_sim and FILTERS[self.mode][1](s, m) and self.matches(s)

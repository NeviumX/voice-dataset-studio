"""UI の共通部品。バックグラウンド処理、タブの基底クラス、設定値と結び付いた入力欄など。"""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING, Any, Callable

from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from .. import i18n
from ..pipeline.base import Cancelled, TaskContext
from ..project import Project

if TYPE_CHECKING:
    from .main_window import MainWindow


class Worker(QThread):
    """関数 fn(ctx) を別スレッドで動かす。結果は finished_ok で UI スレッドに返す。"""

    progress = pyqtSignal(float, str)
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str, str)
    cancelled_sig = pyqtSignal()
    video_done = pyqtSignal(str, str)

    def __init__(self, fn: Callable[[TaskContext], Any], parent: QObject | None = None):
        super().__init__(parent)
        self.fn = fn
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        ctx = TaskContext(progress=lambda f, m: self.progress.emit(f, m), log=lambda m: self.log.emit(m),
                          is_cancelled=lambda: self._cancel, video_done=lambda v, s: self.video_done.emit(v, s))
        try:
            result = self.fn(ctx)
        except (Cancelled, InterruptedError):
            self.cancelled_sig.emit()
        except Exception as e:  # noqa: BLE001  UI に表示するためにすべて受ける
            self.failed.emit(str(e) or type(e).__name__, traceback.format_exc())
        else:
            self.finished_ok.emit(result)


class BaseTab(QWidget):
    title = ""

    def __init__(self, main: "MainWindow"):
        super().__init__()
        self.main = main

    @property
    def project(self) -> Project | None:
        return self.main.project

    def on_project_changed(self) -> None:
        """プロジェクトを開いたとき、または別の工程が終わったときに呼ばれる。"""

    def on_shown(self) -> None:
        """タブが表示されたときに呼ばれる。"""

    def refresh_status(self) -> None:
        """実行中の処理で動画の工程が済んだときに呼ばれる。動画ごとの状態の表示だけを書き直す。"""

    def mark_dirty(self) -> None:
        self.main.mark_dirty()


class SettingsForm(QGroupBox):
    """project.settings の値と結び付いた入力欄を並べるフォーム。"""

    def __init__(self, main: "MainWindow", title: str):
        super().__init__(title)
        self.main = main
        self.form = QFormLayout(self)
        self._loaders: list[Callable[[], None]] = []

    def _settings(self):
        return self.main.project.settings if self.main.project else None

    def _set(self, attr: str, value) -> None:
        s = self._settings()
        if s is not None and getattr(s, attr) != value:
            setattr(s, attr, value)
            self.main.mark_dirty()

    def load(self) -> None:
        if self._settings() is None:
            return
        for f in self._loaders:
            f()

    def add_row(self, label: str, widget: QWidget, tip: str = "") -> QWidget:
        if tip:
            widget.setToolTip(tip)
        self.form.addRow(label, widget)
        return widget

    def double(self, label: str, attr: str, lo: float, hi: float, step: float = 0.05, decimals: int = 2,
               suffix: str = "", tip: str = "") -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        if suffix:
            w.setSuffix(suffix)
        w.valueChanged.connect(lambda v: self._set(attr, float(v)))
        self._loaders.append(lambda: w.setValue(getattr(self._settings(), attr)))
        return self.add_row(label, w, tip)

    def integer(self, label: str, attr: str, lo: int, hi: int, suffix: str = "", tip: str = "") -> QSpinBox:
        w = QSpinBox()
        w.setRange(lo, hi)
        if suffix:
            w.setSuffix(suffix)
        w.valueChanged.connect(lambda v: self._set(attr, int(v)))
        self._loaders.append(lambda: w.setValue(getattr(self._settings(), attr)))
        return self.add_row(label, w, tip)

    def check(self, label: str, attr: str, tip: str = "") -> QCheckBox:
        w = QCheckBox(label)
        w.toggled.connect(lambda v: self._set(attr, bool(v)))
        self._loaders.append(lambda: w.setChecked(getattr(self._settings(), attr)))
        if tip:
            w.setToolTip(tip)
        self.form.addRow("", w)
        return w

    def text(self, label: str, attr: str, placeholder: str = "", tip: str = "") -> QLineEdit:
        w = QLineEdit()
        w.setPlaceholderText(placeholder)
        w.textChanged.connect(lambda v: self._set(attr, v))
        self._loaders.append(lambda: w.setText(getattr(self._settings(), attr)))
        return self.add_row(label, w, tip)

    def choice(self, label: str, attr: str, options: list[tuple[Any, str]], editable: bool = False,
               tip: str = "") -> QComboBox:
        """options は (保存する値, 表示名のキー) の並び。editable なら一覧にない値も入力できる。"""
        w = QComboBox()
        w.setEditable(editable)
        for value, desc in options:
            desc = i18n.t(desc)
            w.addItem(f"{desc}  [{value}]" if editable and value else desc, value)

        def on_change():
            idx = w.currentIndex()
            if editable and w.currentText() != w.itemText(idx):
                value = w.currentText().strip()
            else:
                value = w.itemData(idx)
            self._set(attr, value)

        def load():
            value = getattr(self._settings(), attr)
            w.blockSignals(True)
            idx = w.findData(value)
            if idx < 0 and editable:
                w.addItem(str(value), value)
                idx = w.count() - 1
            w.setCurrentIndex(max(idx, 0))
            w.blockSignals(False)

        w.currentIndexChanged.connect(lambda _: on_change())
        if editable:
            w.lineEdit().editingFinished.connect(on_change)
        self._loaders.append(load)
        return self.add_row(label, w, tip)


class ElidedLabel(QLabel):
    """1 行で表示し、入りきらない部分を「…」で省略するラベル。全文はツールチップに出す。

    折り返すラベルは、画面の配置を決めるときに 1 行分の高さしか確保されないことがあり、
    狭い欄では下の部品と重なってしまう。1 行に固定すれば必要な高さが常に正しく計算される。
    """

    def __init__(self, text: str = ""):
        super().__init__()
        self._full = ""
        self.setStyleSheet("color: palette(placeholder-text);")
        self.setMinimumWidth(40)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._update()

    def _update(self) -> None:
        from PyQt6.QtCore import Qt

        super().setText(self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, max(self.width(), 40)))

    def minimumSizeHint(self):
        sz = super().minimumSizeHint()
        sz.setWidth(40)
        return sz

    def sizeHint(self):
        sz = super().sizeHint()
        sz.setWidth(min(sz.width(), 200))
        return sz


def hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: palette(placeholder-text);")
    return lab


def fmt_time(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}"

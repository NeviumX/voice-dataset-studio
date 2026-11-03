"""音声波形の表示と区間の編集。

- 選択中の区間はドラッグで開始位置と終了位置を動かせる。
- ほかの区間は薄く表示し、クリックするとその区間を選択できる。
- 下端の帯は話者分離の発話区間。参照音声に似ているものほど濃く表示する。
- クリックした位置にカーソルを置き、分割や境界の設定に使う。
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor

from ..project import Segment, Turn
from .. import i18n

pg.setConfigOptions(antialias=False, useOpenGL=False)

COL_INCLUDED = QColor(60, 160, 255, 50)
COL_EXCLUDED = QColor(160, 160, 160, 40)
COL_ACTIVE = QColor(255, 170, 0, 70)
COL_TURN_HIT = QColor(40, 200, 120, 150)
COL_TURN_MISS = QColor(200, 80, 80, 90)


class WaveformView(pg.PlotWidget):
    boundsEdited = pyqtSignal(float, float)
    cursorMoved = pyqtSignal(float)
    segmentClicked = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackground(None)
        self.setMenuEnabled(False)
        self.showGrid(x=True, y=False, alpha=0.2)
        self.getPlotItem().hideAxis("left")
        # 目盛りの数値で秒とわかるので見出しは付けず、波形の表示に高さを回す
        self.getPlotItem().getAxis("bottom").setHeight(24)
        vb = self.getViewBox()
        vb.setMouseEnabled(x=True, y=False)
        vb.setYRange(-1.05, 1.05, padding=0)
        vb.setLimits(yMin=-1.1, yMax=1.1)
        self.setMinimumHeight(140)

        # 波形は音源ごとに別の線として持ち、切り替えは表示と非表示の入れ替えだけで行う。
        # 長い動画では波形のデータを線に渡すだけで 100ms 以上かかり、その間は動画の再生も止まるため
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._shown: str | None = None

        self._regions: dict[str, pg.LinearRegionItem] = {}
        self._turn_items: list[pg.LinearRegionItem] = []
        self.active = pg.LinearRegionItem(brush=COL_ACTIVE, pen=pg.mkPen((255, 140, 0), width=2))
        self.active.setZValue(20)
        self.active.hide()
        self.active.sigRegionChangeFinished.connect(self._on_active_changed)
        self.addItem(self.active)
        self._active_id: str | None = None
        self._suppress = False

        self.cursor = pg.InfiniteLine(pos=0, angle=90, movable=True, pen=pg.mkPen((255, 80, 80), width=1))
        self.cursor.setZValue(30)
        self.cursor.sigPositionChangeFinished.connect(lambda l: self.cursorMoved.emit(float(l.value())))
        self.addItem(self.cursor)
        self.playhead = pg.InfiniteLine(pos=0, angle=90, movable=False, pen=pg.mkPen((40, 200, 40), width=2))
        self.playhead.setZValue(31)
        self.playhead.hide()
        self.addItem(self.playhead)

        self.scene().sigMouseClicked.connect(self._on_click)
        self._sr = 16000
        self._duration = 0.0
        self._segments: list[Segment] = []

    # ---- データ ----
    @staticmethod
    def prepare(mono: np.ndarray, sr: int, x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """表示用の (時刻, 振幅) の配列を作る。重いので、長い音声では別スレッドで呼ぶ。

        x に同じ長さの時刻の配列を渡すと、それを使い回してメモリを節約する。
        """
        peak = float(np.max(np.abs(mono))) if mono.size else 1.0
        y = (mono / (peak or 1.0)).astype(np.float32)
        if x is None or len(x) != len(y):
            x = (np.arange(len(y), dtype=np.float64) / sr).astype(np.float32)
        return x, y

    def set_audio(self, mono: np.ndarray | None, sr: int) -> None:
        """波形を 1 つだけ表示する。"""
        self.clear_waves()
        if mono is None or mono.size == 0:
            self._duration = 0.0
            return
        self.add_wave("main", *self.prepare(mono, sr), show=True)

    def has_wave(self, key: str) -> bool:
        return key in self._curves

    def add_wave(self, key: str, x: np.ndarray, y: np.ndarray, show: bool = False) -> None:
        """波形を線として載せる。show が False なら非表示のまま載せておく。"""
        if key in self._curves:
            self.removeItem(self._curves.pop(key))
        c = self.plot(x, y, pen=pg.mkPen((90, 140, 220), width=1))
        c.setDownsampling(auto=True, method="peak")
        c.setClipToView(True)
        c.setVisible(False)
        self._curves[key] = c
        if show or self._shown is None:
            self.show_wave(key)

    def show_wave(self, key: str) -> None:
        """載せてある波形のうち key のものだけを表示する。表示している時間の範囲は変えない。"""
        if key not in self._curves:
            return
        for k, c in self._curves.items():
            c.setVisible(k == key)
        self._shown = key
        x = self._curves[key].xData
        self._duration = float(x[-1]) if x is not None and len(x) else 0.0
        self.getViewBox().setLimits(xMin=-1, xMax=self._duration + 1)

    def clear_waves(self) -> None:
        for c in self._curves.values():
            self.removeItem(c)
        self._curves.clear()
        self._shown = None

    def set_turns(self, turns: list[Turn], threshold: float) -> None:
        for it in self._turn_items:
            self.removeItem(it)
        self._turn_items.clear()
        for t in turns:
            hit = t.similarity is not None and t.similarity >= threshold
            col = COL_TURN_HIT if hit else COL_TURN_MISS
            it = pg.LinearRegionItem(values=(t.start, t.end), movable=False, brush=col,
                                     pen=pg.mkPen(None), span=(0.0, 0.05))
            it.setZValue(5)
            sim = "-" if t.similarity is None else f"{t.similarity:.3f}"
            it.setToolTip(i18n.t("waveform.WaveformView.set_turns.1", speaker=t.speaker, sim=sim))
            self.addItem(it)
            self._turn_items.append(it)

    def set_segments(self, segments: list[Segment]) -> None:
        self._segments = segments
        keep = {s.id for s in segments}
        for sid in list(self._regions):
            if sid not in keep:
                self.removeItem(self._regions.pop(sid))
        for s in segments:
            it = self._regions.get(s.id)
            if it is None:
                it = pg.LinearRegionItem(values=(s.start, s.end), movable=False, pen=pg.mkPen(None),
                                         span=(0.07, 1.0))
                it.setZValue(10)
                self.addItem(it)
                self._regions[s.id] = it
            it.setRegion((s.start, s.end))
            it.setBrush(pg.mkBrush(COL_INCLUDED if s.included else COL_EXCLUDED))
            it.update()
        if self._active_id is not None:
            seg = next((s for s in segments if s.id == self._active_id), None)
            self.set_active(seg, focus=False)

    def set_active(self, seg: Segment | None, focus: bool = True) -> None:
        for sid, it in self._regions.items():
            it.setVisible(seg is None or sid != seg.id)
        if seg is None:
            self._active_id = None
            self.active.hide()
            return
        self._active_id = seg.id
        self._suppress = True
        self.active.setRegion((seg.start, seg.end))
        self._suppress = False
        self.active.show()
        if focus:
            self.focus_range(seg.start, seg.end)

    def focus_range(self, start: float, end: float, margin: float = 1.5) -> None:
        lo, hi = self.getViewBox().viewRange()[0]
        width = max(end - start + 2 * margin, 4.0)
        if start < lo or end > hi or (hi - lo) > width * 3:
            self.setXRange(start - margin, start - margin + width, padding=0)

    def ensure_visible(self, t: float) -> None:
        """t が表示範囲の外なら、表示の幅を変えずに t が見える位置まで動かす。"""
        lo, hi = self.getViewBox().viewRange()[0]
        width = hi - lo
        if t < lo or t > hi:
            start = max(0.0, t - width * 0.1)
            self.setXRange(start, start + width, padding=0)

    def set_cursor(self, t: float) -> None:
        self.cursor.setValue(t)

    def cursor_time(self) -> float:
        return float(self.cursor.value())

    def set_playhead(self, t: float | None) -> None:
        if t is None:
            self.playhead.hide()
        else:
            self.playhead.setValue(t)
            self.playhead.show()

    # ---- イベント ----
    def _on_active_changed(self) -> None:
        if self._suppress or self._active_id is None:
            return
        a, b = self.active.getRegion()
        self.boundsEdited.emit(float(a), float(b))

    def _on_click(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        vb = self.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        t = float(vb.mapSceneToView(ev.scenePos()).x())
        self.cursor.setValue(t)
        self.cursorMoved.emit(t)
        if ev.double():
            hit = next((s for s in self._segments if s.start <= t <= s.end), None)
            if hit is not None:
                self.segmentClicked.emit(hit.id)

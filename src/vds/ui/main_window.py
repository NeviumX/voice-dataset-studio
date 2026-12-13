"""メインウィンドウ。工程ごとのタブ、ログ、進捗バー、プロジェクトの保存と読み込みを受け持つ。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QCloseEvent, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
)

from .. import config
from ..pipeline.base import TaskContext
from ..project import EXTRACT, Project, char_key
from .common import BaseTab, Worker
from .tab_review import ReviewTab
from .tabs_pipeline import (
    ExportTab,
    ExtractTab,
    PrepareTab,
    ReferenceTab,
    TranscribeTab,
    apply_extract,
    apply_transcribe,
    next_step,
    video_done_status,
)
from .. import i18n


class MainWindow(QMainWindow):
    current: "MainWindow | None" = None  # 表示しているウィンドウ。言語を切り替えると作り直すので、ここで持っておく

    def __init__(self, adopt: "MainWindow | None" = None):
        """adopt を渡すと、そのウィンドウのプロジェクトと表示を引き継ぐ。言語を切り替えたときに使う。"""
        super().__init__()
        MainWindow.current = self
        self._switching = False  # 言語の切り替えで閉じるところか
        self.project: Project | None = None
        self.worker: Worker | None = None
        # 中断した処理の続きを始める関数と、その処理の名前
        self._resume: tuple[str, Callable[[], None]] | None = None
        # 実行中の処理で済んだ工程の、結果を反映したあとの状態。反映は処理の最後にまとめて行うので、
        # それまでの間、動画の一覧にはこちらを優先して表示する。動画 id ごとに {工程: 済んだか}
        self._pending_status: dict[str, dict[str, bool]] = {}
        self._task_started = 0.0
        self.resize(1500, 950)

        self.tabs = QTabWidget()
        self.tab_list: list[BaseTab] = [
            ReferenceTab(self), PrepareTab(self), ExtractTab(self),
            TranscribeTab(self), ReviewTab(self), ExportTab(self),
        ]
        for t in self.tab_list:
            self.tabs.addTab(t, i18n.t(t.title))
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.setCentralWidget(self.tabs)
        self.review: ReviewTab = next(t for t in self.tab_list if isinstance(t, ReviewTab))

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        dock = QDockWidget(i18n.t("main.MainWindow.__init__.1"), self)
        dock.setWidget(self.log_view)
        dock.setObjectName("log")
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [130], Qt.Orientation.Vertical)

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(360)
        self.progress.setTextVisible(True)
        self.progress.hide()
        self.task_label = QLabel()
        self.cancel_btn = QPushButton(i18n.t("main.MainWindow.__init__.2"))
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self.cancel_task)
        self.resume_btn = QPushButton(i18n.t("main.MainWindow.__init__.3"))
        self.resume_btn.hide()
        self.resume_btn.clicked.connect(self.resume_task)
        sb = self.statusBar()
        sb.addPermanentWidget(self.task_label)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.cancel_btn)
        sb.addPermanentWidget(self.resume_btn)

        self._build_menu()
        self._update_title()
        self._set_enabled(False)

        if adopt is not None:
            self._adopt(adopt)
            return
        last = config.get("last_project")
        if last and (Path(last) / "project.json").exists():
            try:
                self.open_project(Path(last))
            except Exception as e:  # noqa: BLE001
                self.log(i18n.t("main.MainWindow.__init__.4", e=e))

    # ------------------------------------------------------------ メニュー
    def _build_menu(self) -> None:
        m = self.menuBar().addMenu(i18n.t("main.MainWindow._build_menu.1"))
        for label, key, fn in [
            (i18n.t("main.MainWindow._build_menu.2"), QKeySequence.StandardKey.New, self.new_project),
            (i18n.t("main.MainWindow._build_menu.3"), QKeySequence.StandardKey.Open, self.choose_project),
            (i18n.t("main.MainWindow._build_menu.4"), QKeySequence.StandardKey.Save, self.save_project),
        ]:
            a = QAction(label, self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        m.addSeparator()
        a = QAction(i18n.t("main.MainWindow._build_menu.5"), self)
        a.triggered.connect(self.close)
        m.addAction(a)

        r = self.menuBar().addMenu(i18n.t("main.MainWindow._build_menu.6"))
        a = QAction(i18n.t("main.MainWindow._build_menu.7"), self)
        a.setShortcut("Ctrl+Shift+R")
        a.triggered.connect(self.run_all)
        r.addAction(a)

        s = self.menuBar().addMenu(i18n.t("main.MainWindow._build_menu.8"))
        a = QAction(i18n.t("main.MainWindow._build_menu.9"), self)
        a.triggered.connect(self.set_hf_token)
        s.addAction(a)
        a = QAction(i18n.t("main.MainWindow._build_menu.10"), self)
        a.triggered.connect(self.show_gpu)
        s.addAction(a)

        # 言語の選択はメニューバーの右端に置く。言語の名前は、その言語で書く
        self.language_combo = QComboBox()
        self.language_combo.setToolTip(i18n.t("main.language.tip"))
        for code, name in i18n.LANGUAGES.items():
            self.language_combo.addItem(name, code)
        self.language_combo.setCurrentIndex(self.language_combo.findData(i18n.language()))
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        self.menuBar().setCornerWidget(self.language_combo, Qt.Corner.TopRightCorner)

    # ------------------------------------------------------------ 言語
    def _on_language_changed(self) -> None:
        """言語を切り替える。文言は画面を作るときに引くので、新しい言語でウィンドウを作り直す。

        開いているプロジェクトは未保存の変更も含めてそのまま引き継ぐ。元に戻す操作の記録は引き継がない。
        """
        code = self.language_combo.currentData()
        if code == i18n.language():
            return
        if self.busy:
            QMessageBox.information(self, i18n.t("main.MainWindow.run_task.1"), i18n.t("main.language.busy"))
            self.language_combo.blockSignals(True)
            self.language_combo.setCurrentIndex(self.language_combo.findData(i18n.language()))
            self.language_combo.blockSignals(False)
            return
        self.review._commit_text()
        i18n.set_language(code)
        new = MainWindow(adopt=self)
        new.show()
        self._switching = True
        self.close()
        self.deleteLater()

    def _adopt(self, old: "MainWindow") -> None:
        """前のウィンドウのプロジェクト、大きさ、表示しているタブ、ログを引き継ぐ。"""
        self.restoreGeometry(old.saveGeometry())
        self.log_view.setPlainText(old.log_view.toPlainText())
        self.project = old.project
        if self.project is not None:
            self._set_enabled(True)
            self.refresh_tabs()
            self.tabs.setCurrentIndex(old.tabs.currentIndex())
        self._update_title()
        self.log(i18n.t("main.language.switched", name=i18n.LANGUAGES[i18n.language()]))

    # ------------------------------------------------------------ プロジェクト
    def _set_enabled(self, on: bool) -> None:
        for i in range(self.tabs.count()):
            self.tabs.setTabEnabled(i, on)

    def _update_title(self) -> None:
        name = self.project.name if self.project else i18n.t("main.MainWindow._update_title.1")
        dirty = " *" if self.project and self.project.dirty else ""
        self.setWindowTitle(f"Voice-Dataset-Studio - {name}{dirty}")

    def mark_dirty(self) -> None:
        if self.project and not self.project.dirty:
            self.project.dirty = True
            self._update_title()

    def new_project(self) -> None:
        if not self._maybe_save():
            return
        d = QFileDialog.getExistingDirectory(self, i18n.t("main.MainWindow.new_project.1"))
        if not d:
            return
        root = Path(d)
        if (root / "project.json").exists():
            self.open_project(root)
            return
        if any(root.iterdir()):
            name, ok = QInputDialog.getText(self, i18n.t("main.MainWindow.new_project.2"), i18n.t("main.MainWindow.new_project.3"))
            if not ok or not name.strip():
                return
            root = root / name.strip()
        self.project = Project.create(root)
        self._after_open()

    def choose_project(self) -> None:
        if not self._maybe_save():
            return
        f, _ = QFileDialog.getOpenFileName(self, i18n.t("main.MainWindow.choose_project.1"), "", "project.json (project.json)")
        if f:
            self.open_project(Path(f).parent)

    def open_project(self, root: Path) -> None:
        self.project = Project.load(root)
        self._after_open()

    def _after_open(self) -> None:
        self._set_resume(None)
        config.set_value("last_project", str(self.project.root))
        self._set_enabled(True)
        self.refresh_tabs()
        self._show_next_step()
        self._update_title()
        self.log(i18n.t("main.MainWindow._after_open.1", root=self.project.root))

    STEP_TABS = {"reference": ReferenceTab, "prepare": PrepareTab, "extract": ExtractTab,
                 "transcribe": TranscribeTab, "review": ReviewTab}

    def _show_next_step(self) -> None:
        """まだ済んでいない最初の工程のタブを表示する。すべて済んでいれば確認・修正のタブにする。"""
        cls = self.STEP_TABS[next_step(self.project)]
        self.tabs.setCurrentWidget(next(t for t in self.tab_list if isinstance(t, cls)))

    def save_project(self) -> None:
        if self.project:
            self.review._commit_text()
            self.project.save()
            self._update_title()
            self.status(i18n.t("main.MainWindow.save_project.1"))

    def _maybe_save(self) -> bool:
        if not self.project or not self.project.dirty:
            return True
        r = QMessageBox.question(self, i18n.t("main.MainWindow._maybe_save.1"), i18n.t("main.MainWindow._maybe_save.2"),
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                 | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Cancel:
            return False
        if r == QMessageBox.StandardButton.Save:
            self.save_project()
        return True

    def refresh_tabs(self, exclude: BaseTab | None = None) -> None:
        for t in self.tab_list:
            if t is not exclude:
                t.on_project_changed()

    def _on_tab_changed(self, idx: int) -> None:
        w = self.tabs.widget(idx)
        if isinstance(w, BaseTab) and self.project:
            w.on_shown()

    # ------------------------------------------------------------ バックグラウンド処理
    @property
    def busy(self) -> bool:
        return self.worker is not None

    def run_task(self, title: str, fn: Callable[[TaskContext], Any], on_done: Callable[[Any], None] | None = None,
                 heavy: bool = True, autosave: bool = True, refresh: bool = True,
                 on_interrupted: Callable[[], Callable[[], None] | None] | None = None,
                 on_video_done: Callable[[str, str], dict[str, bool]] | None = None) -> None:
        """fn(ctx) を別スレッドで実行する。終わったら on_done(result) を UI スレッドで呼ぶ。

        autosave が True なら、終わったあとにプロジェクトを保存する。時間のかかる工程の結果を失わないためで、
        確認画面での再文字起こしのように編集の一部として行う処理では False にし、ほかの編集と同じく
        保存するまでタイトルに「*」を残す。refresh が False なら、ほかのタブを表示し直さない。

        on_interrupted は、中断したときに UI スレッドで呼ぶ。それまでに済んだ結果をプロジェクトに反映し、
        続きを始める関数を返す。返した関数は「再開」ボタンで呼ぶ。None を返せば、続きはないとみなす。

        on_video_done(動画 id, 工程) は、処理側が動画 1 本の工程を済ませるたびに UI スレッドで呼ぶ。
        結果を反映したあとのその動画の状態を返すと、処理全体が終わる前から動画の一覧に表示する。
        """
        if self.busy:
            QMessageBox.information(self, i18n.t("main.MainWindow.run_task.1"), i18n.t("main.MainWindow.run_task.2"))
            return
        # 別の処理を始めたら、前に中断した処理の続きは捨てる。状態が変わって続きとして正しくなくなるため
        self._set_resume(None)
        if heavy:
            self.review.release_models()
            # 再生中の音声ファイルはメモリに対応付けていて、Windows では書き換えられないので手放す
            self.review.player.stop()
        self.review._commit_text()
        self.log(i18n.t("main.MainWindow.run_task.3", title=title))
        self._task_started = time.time()
        w = Worker(fn, self)
        w.progress.connect(self._on_progress)
        w.log.connect(self.log)
        if on_video_done:
            w.video_done.connect(lambda vid, step: self._show_video_done(vid, on_video_done(vid, step)))

        def ok(result):
            if on_done:
                on_done(result)
            self._finish(i18n.t("main.MainWindow.run_task.ok.1", title=title, v=time.time() - self._task_started))
            if self.project and autosave:
                self.project.save()
            if refresh:
                self.refresh_tabs()
            self._update_title()

        def failed(msg, tb):
            self.log(tb)
            self._finish(i18n.t("main.MainWindow.run_task.failed.1", title=title))
            QMessageBox.critical(self, i18n.t("main.MainWindow.run_task.failed.2", title=title), msg)

        w.finished_ok.connect(ok)
        w.failed.connect(failed)
        def interrupted():
            resume = on_interrupted() if on_interrupted else None
            if resume is None:
                self._finish(i18n.t("main.MainWindow.run_task.interrupted.1", title=title))
                return
            self._finish(i18n.t("main.MainWindow.run_task.interrupted.2", title=title))
            if self.project and autosave:
                self.project.save()
            if refresh:
                self.refresh_tabs()
            self._update_title()
            self._set_resume((title, resume))

        w.cancelled_sig.connect(interrupted)
        self.worker = w
        self.task_label.setText(title)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_btn.show()
        self.cancel_btn.setEnabled(True)
        w.start()

    def _on_progress(self, frac: float, msg: str) -> None:
        self.progress.setValue(int(frac * 1000))
        self.progress.setMaximum(1000)
        self.progress.setFormat(f"{frac * 100:.0f}%  {msg}")

    def video_status(self, v, key: str) -> bool:
        """動画の工程 key が済んでいるか。実行中の処理で済んだ工程は、結果を反映する前でも済んだとみなす。"""
        return self._pending_status.get(v.id, {}).get(key, v.get_status(key))

    def _show_video_done(self, vid: str, status: dict[str, bool]) -> None:
        self._pending_status.setdefault(vid, {}).update(status)
        for t in self.tab_list:
            t.refresh_status()

    def _finish(self, msg: str) -> None:
        if self.worker:
            self.worker.wait(2000)
            self.worker.deleteLater()
        self.worker = None
        if self._pending_status:
            # 結果はもう反映したか、エラーで反映しなかったので、プロジェクトの状態の表示に戻す
            self._pending_status.clear()
            for t in self.tab_list:
                t.refresh_status()
        self.progress.hide()
        self.cancel_btn.hide()
        self.task_label.setText("")
        self.log(msg)
        self.status(msg)

    def cancel_task(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.log(i18n.t("main.MainWindow.cancel_task.1"))

    def _set_resume(self, resume: tuple[str, Callable[[], None]] | None) -> None:
        self._resume = resume
        self.resume_btn.setVisible(resume is not None)
        self.resume_btn.setToolTip(i18n.t("main.MainWindow._set_resume.1", resume=resume[0]) if resume else "")

    def resume_task(self) -> None:
        if self._resume is None or self.busy:
            return
        title, fn = self._resume
        self._set_resume(None)
        self.log(i18n.t("main.MainWindow.resume_task.1", title=title))
        fn()

    def run_all(self) -> None:
        """工程 2〜4 を、まだ済んでいない動画とキャラクターの組についてまとめて実行する。"""
        p = self.project
        if not p or not p.videos:
            return
        from ..pipeline.prepare import apply_prepare, new_results, prepare_videos
        from ..pipeline.speaker import extract_videos, has_reference
        from ..pipeline.transcribe import transcribe_segments

        chars = [c.id for c in p.characters if has_reference(p, c)]
        if not chars:
            QMessageBox.information(self, i18n.t("main.MainWindow.run_all.1"), i18n.t("main.MainWindow.run_all.2"))
            return
        videos = list(p.videos)
        # 処理側が結果を書き込んでいく入れ物。中断したときは、ここに入っている分だけを反映する
        # targets は文字起こしの (動画, キャラクターの id, 区間) の並び
        out: dict[str, Any] = {"prepare": new_results(), "extract": {}, "transcribe": {}, "targets": []}

        def task(ctx: TaskContext):
            # 音声分離が全体の時間の大半を占めるので、進捗の配分もそれに合わせる
            ctx.span(0.0, 0.6, i18n.t("main.MainWindow.run_all.task.1"))
            prep = prepare_videos(p, videos, ctx, results=out["prepare"])
            ctx.span(0.6, 0.85, i18n.t("main.MainWindow.run_all.task.2"))
            jobs = []
            for v in videos:
                if v.id in prep["errors"] or not p.vocals16k_path(v).exists():
                    continue
                # 声が変わった動画は全キャラクターを、それ以外はまだ抽出していないキャラクターだけを抽出する
                todo = [c for c in chars if v.id in prep["separated"] or not v.get_status(char_key(EXTRACT, c))]
                if todo:
                    jobs.append((v, todo))
            if jobs:
                extract_videos(p, jobs, ctx, results=out["extract"])
            ctx.span(0.85, 1.0, i18n.t("main.MainWindow.run_all.task.3"))
            for v in videos:
                for c in chars:
                    if v.id in out["extract"] and c in out["extract"][v.id][1]:
                        segs = out["extract"][v.id][1][c]
                    elif v.get_status(char_key(EXTRACT, c)):
                        segs = [s.copy() for s in v.segments_of(c)]
                    else:
                        continue
                    out["targets"].append((v, c, [s for s in segs if s.included and not s.text]))
            transcribe_segments(p, [(v, segs) for v, _, segs in out["targets"]], ctx, results=out["transcribe"])
            return out

        def apply(finished: bool):
            apply_prepare(p, out["prepare"])
            apply_extract(p, out["extract"])
            apply_transcribe(p, out["targets"], out["transcribe"], finished)
            errors = out["prepare"]["errors"]
            if errors:
                names = {v.id: v.name for v in p.videos}
                QMessageBox.warning(self, i18n.t("main.MainWindow.run_all.apply.1"),
                                    "\n".join(f"{names.get(k, k)}: {m}" for k, m in errors.items()))

        def interrupted():
            apply(False)
            # 一括実行は済んでいない動画と工程だけを処理するので、もう一度実行すれば続きになる
            return self.run_all

        def video_done(vid: str, step: str) -> dict[str, bool]:
            return video_done_status(p, vid, step, extracted=out["extract"],
                                     transcribing=(out["targets"], out["transcribe"]))

        self.run_task(i18n.t("main.MainWindow.run_all.3"), task, lambda _: apply(True), on_interrupted=interrupted,
                      on_video_done=video_done)

    # ------------------------------------------------------------ その他
    def log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg)

    def status(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 8000)

    def set_hf_token(self) -> None:
        cur = config.get("hf_token", "")
        token, ok = QInputDialog.getText(
            self, i18n.t("main.MainWindow.set_hf_token.1"),
            i18n.t("main.MainWindow.set_hf_token.2"),
            QLineEdit.EchoMode.Password, cur)
        if ok:
            config.set_value("hf_token", token.strip())

    def show_gpu(self) -> None:
        import torch

        if not torch.cuda.is_available():
            QMessageBox.warning(self, "GPU", i18n.t("main.MainWindow.show_gpu.1"))
            return
        free, total = torch.cuda.mem_get_info()
        QMessageBox.information(
            self, "GPU", i18n.t("main.MainWindow.show_gpu.2", get_device_name=torch.cuda.get_device_name(0), v=free / 2**30, v2=total / 2**30, version=torch.__version__, cuda=torch.version.cuda))

    def dispose(self) -> None:
        """再生を止め、裏で動いている読み込みを待つ。保存は確かめない。

        このあとウィンドウを破棄しても、動いているスレッドを捨てて異常終了することはない。
        """
        self.review.player.stop()
        self.review.waves.wait()
        self.tab_list[1]._prober.shutdown()

    def closeEvent(self, e: QCloseEvent) -> None:
        if self._switching:
            # 言語を切り替えて作り直したウィンドウに引き継いだので、保存は確かめずに片付けて閉じる
            self.dispose()
            e.accept()
            return
        if self.busy:
            QMessageBox.information(self, i18n.t("main.MainWindow.closeEvent.1"), i18n.t("main.MainWindow.closeEvent.2"))
            e.ignore()
            return
        self.review.player.stop()
        if not self._maybe_save():
            e.ignore()
            return
        # 波形を裏で読み込んでいる途中で閉じると、動いているスレッドを捨てることになり異常終了するので待つ
        self.review.waves.wait()
        e.accept()

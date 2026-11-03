import re
import string

from vds import config, i18n
from vds.strings import STRINGS

JP = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _fields(text):
    return sorted({f for _, f, _, _ in string.Formatter().parse(text) if f is not None})


def test_every_string_has_both_languages_with_same_placeholders():
    for key, entry in STRINGS.items():
        assert entry["ja"] and entry["en"], key
        assert _fields(entry["ja"]) == _fields(entry["en"]), key


def test_t_switches_language_and_passes_through_unknown_text():
    assert i18n.t("main.MainWindow._build_menu.4") == "保存"
    i18n.set_language("en", save=False)
    assert i18n.t("main.MainWindow._build_menu.4") == "Save"
    assert i18n.t("main.MainWindow.run_task.ok.1", title="Export", v=3.4) == "Export finished in 3 seconds."
    assert i18n.t("ユーザーが付けた名前") == "ユーザーが付けた名前"  # キーでなければそのまま
    # メモは書いたときの言語で残るので、どちらの言語の区切りでも分けられる
    assert i18n.join_notes(["Merged", "Short"]) == "Merged, Short"
    assert i18n.split_notes("結合、短い") == ["結合", "短い"] and i18n.split_notes("Merged, Short") == ["Merged", "Short"]


def _window(tmp_path, monkeypatch):
    from vds.app import create_app
    from vds.project import Character, Project, Segment, Video

    monkeypatch.setattr(config, "get", lambda *a, **k: None)
    monkeypatch.setattr(config, "set_value", lambda *a, **k: None)
    app = create_app(["t"])
    from vds.ui.main_window import MainWindow

    w = MainWindow()
    p = Project.create(tmp_path / "p")
    p.characters = [Character(name="Alice", id="A")]
    v = Video(path="v.ts", name="v", duration=4.0, has_video=False, stream_labels=["#0 / aac"])
    v.status = {"convert": True, "separate": True, "diarize": True}
    v.track("A").segments = [Segment(0.0, 1.0, text="hello")]
    v.track("A").status = {"extract": True}
    p.videos = [v]
    w.project = p
    w._after_open()
    return app, w


def _texts(w):
    """ウィンドウに出ている文言を集める。"""
    from PyQt6.QtWidgets import (QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QListWidget,
                                 QPlainTextEdit, QTableView, QTabWidget, QWidget)

    out = []
    for m in w.menuBar().actions():
        out.append(m.text())
        out += [a.text() for a in m.menu().actions()] if m.menu() else []
    for x in w.findChildren(QWidget):
        out.append(x.toolTip())
        if isinstance(x, QLabel):
            out.append(x.text())
        elif isinstance(x, QAbstractButton):
            out.append(x.text())
        elif isinstance(x, QGroupBox):
            out.append(x.title())
        elif isinstance(x, (QLineEdit, QPlainTextEdit)):
            out.append(x.placeholderText())
        elif isinstance(x, QComboBox) and x is not w.language_combo:
            out += [x.itemText(i) for i in range(x.count())]
        elif isinstance(x, QTabWidget):
            out += [x.tabText(i) for i in range(x.count())]
        elif isinstance(x, QTableView):
            m = x.model()
            out += [str(m.headerData(c, __import__("PyQt6.QtCore", fromlist=["Qt"]).Qt.Orientation.Horizontal) or "")
                    for c in range(m.columnCount())]
        elif isinstance(x, QListWidget):
            out += [x.item(i).text() for i in range(x.count())]
    return [s for s in out if s]


def test_switching_language_rebuilds_window_in_english(tmp_path, monkeypatch):
    from vds.ui.main_window import MainWindow

    app, w = _window(tmp_path, monkeypatch)
    p = w.project
    p.dirty = True
    w.tabs.setCurrentIndex(2)
    w.language_combo.setCurrentIndex(w.language_combo.findData("en"))
    app.processEvents()
    new = MainWindow.current
    assert new is not w and i18n.language() == "en"
    # プロジェクトは未保存の変更も含めて引き継ぎ、表示していたタブもそのまま
    assert new.project is p and p.dirty and new.windowTitle().endswith("*")
    assert new.tabs.currentIndex() == 2 and new.tabs.tabText(0) == "1. Reference audio"
    # 英語の画面に、訳し忘れた日本語が残っていない。日本語の例文は、日本語の文字起こし用の初期プロンプトなので除く
    leftovers = [s for s in _texts(new) if JP.search(s) and "こんにちは。今日はいい天気ですね。" not in s]
    assert leftovers == []
    # 日本語に戻せる
    new.language_combo.setCurrentIndex(new.language_combo.findData("ja"))
    app.processEvents()
    back = MainWindow.current
    assert i18n.language() == "ja" and back.tabs.tabText(0) == "1. 参照音声" and back.project is p
    back.review.waves.wait()

import sys

import pytest

from vds import i18n


@pytest.fixture(autouse=True)
def japanese():
    """テストは日本語の文言で書いてあるので、設定ファイルで選んだ言語に関係なく日本語にする。"""
    i18n.set_language("ja", save=False)
    yield
    i18n.set_language("ja", save=False)


@pytest.fixture(autouse=True)
def close_windows(monkeypatch):
    """テストで作った MainWindow を、テストの終わりに片付けて破棄する。

    残したままだと、次のテストでウィンドウを作ったときなどに、裏で動いている読み込みを残したまま
    古いウィンドウが破棄され、プロセスが異常終了することがある。
    monkeypatch に依存させ、差し替えた config を戻すより前に片付ける。
    """
    yield
    main_window = sys.modules.get("vds.ui.main_window")
    if main_window is None:
        return
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    # 破棄するのは MainWindow だけにする。pyqtgraph のメニューのように、親を持たずに Python 側の
    # オブジェクトが持っているウィジェットもあり、それを単独で破棄すると、持ち主が触って異常終了する
    for w in app.topLevelWidgets():
        if isinstance(w, main_window.MainWindow):
            w.dispose()
            w.hide()
            w.deleteLater()
    main_window.MainWindow.current = None
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()

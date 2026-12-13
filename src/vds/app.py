"""アプリの起動。

QApplication はかならず create_app() で作る。テストやスクリプトから画面を作るときも同じ関数を使い、
実際に起動したときと同じ見た目にする。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Windows の標準スタイル。新しい Qt では windows11、それより前は windowsvista
_WINDOWS_STYLES = ["windows11", "windowsvista"]
ICON_PATH = Path(__file__).parent / "resources" / "icon.png"
# Windows のタスクバーで、python.exe ではなくこのアプリとしてまとめ、アイコンを出すための識別子
APP_USER_MODEL_ID = "VoiceDatasetStudio"
# 作った QApplication。呼び出し側が参照を捨てても消えないよう、プロセスが終わるまでここで持っておく。
# 消えると、残っていたウィンドウや裏で動いているスレッドも一緒に壊れ、プロセスが異常終了する
_app = None


def pick_style(platform: str, available: list[str]) -> str:
    """使う描画スタイルの名前を返す。Windows では OS の標準スタイル、それ以外では Fusion にする。"""
    names = {s.lower(): s for s in available}
    if platform == "win32":
        for style in _WINDOWS_STYLES:
            if style in names:
                return names[style]
    return "Fusion"


def create_app(argv: list[str] | None = None):
    # torch を PyQt より先に読み込むと、Windows で CUDA の DLL の読み込み順の問題を避けられる
    import torch  # noqa: F401

    os.environ.setdefault("QT_MEDIA_BACKEND", "ffmpeg")
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QApplication, QStyleFactory

    if sys.platform == "win32":
        # 指定しないと、タスクバーには python.exe のアイコンが出る
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    global _app
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    _app = app
    app.setApplicationName("Voice-Dataset-Studio")
    app.setStyle(pick_style(sys.platform, QStyleFactory.keys()))
    app.setWindowIcon(QIcon(str(ICON_PATH)))
    return app


def main() -> None:
    app = create_app()
    from .ui.main_window import MainWindow

    MainWindow().show()
    # 言語を切り替えるとウィンドウを作り直すので、ウィンドウは MainWindow.current で持つ
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

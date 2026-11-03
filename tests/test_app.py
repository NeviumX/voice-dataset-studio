from vds.app import create_app, pick_style


def test_pick_style_per_platform():
    assert pick_style("win32", ["windows11", "windowsvista", "Windows", "Fusion"]) == "windows11"
    assert pick_style("win32", ["windowsvista", "Windows", "Fusion"]) == "windowsvista"
    assert pick_style("win32", ["Windows", "Fusion"]) == "Fusion"
    assert pick_style("linux", ["Windows", "Fusion"]) == "Fusion"
    assert pick_style("darwin", ["macOS", "Fusion"]) == "Fusion"


def test_create_app_applies_style():
    import sys

    from PyQt6.QtWidgets import QStyleFactory

    app = create_app(["test"])
    assert app.style().name().lower() == pick_style(sys.platform, QStyleFactory.keys()).lower()


def test_create_app_sets_icon():
    from vds.app import ICON_PATH

    app = create_app(["test"])
    assert ICON_PATH.exists() and ICON_PATH.name == "icon.png"
    icon = app.windowIcon()
    assert not icon.isNull() and icon.availableSizes()

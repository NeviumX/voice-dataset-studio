import pytest

from vds import i18n


@pytest.fixture(autouse=True)
def japanese():
    """テストは日本語の文言で書いてあるので、設定ファイルで選んだ言語に関係なく日本語にする。"""
    i18n.set_language("ja", save=False)
    yield
    i18n.set_language("ja", save=False)

"""表示する文言の言語を切り替える。

画面やログに出す文言は strings.py の STRINGS に、キーごとに日本語と英語をまとめてある。
コードではキーを t() に渡して、そのときの言語の文言を受け取る。

    i18n.t("review.ReviewTab.merge.1")       # 置き換えのない文言
    i18n.t("prepare.prepare_videos.3", n=2)  # {n} を置き換える

呼ぶときは i18n.t() と書く。t という名前の変数がある関数でも、取り違えずに済むようにするため。

言語は設定ファイルに残し、次に起動したときも同じ言語にする。
"""

from __future__ import annotations

import re

from .strings import STRINGS

LANGUAGES = {"ja": "日本語", "en": "English"}  # 言語の選択肢。名前はその言語で書く
DEFAULT_LANGUAGE = "ja"
_language: str | None = None


def language() -> str:
    global _language
    if _language is None:
        from . import config

        code = config.get("language", DEFAULT_LANGUAGE)
        _language = code if code in LANGUAGES else DEFAULT_LANGUAGE
    return _language


def set_language(code: str, save: bool = True) -> None:
    """言語を切り替える。save が True なら設定ファイルにも残す。"""
    global _language
    if code not in LANGUAGES:
        raise ValueError(f"unknown language: {code}")
    _language = code
    if save:
        from . import config

        config.set_value("language", code)


def t(key: str, **kwargs) -> str:
    """キーの文言を、そのときの言語で返す。kwargs があれば文言の {名前} を置き換える。

    キーとして登録されていない文字列はそのまま返す。利用者が入力した名前のように、
    訳さない文字列を同じ口から渡せるようにするため。
    """
    entry = STRINGS.get(key)
    text = key if entry is None else (entry.get(language()) or entry[DEFAULT_LANGUAGE])
    return text.format(**kwargs) if kwargs else text


def join_notes(notes) -> str:
    """区間のメモをつなげる。区切りはそのときの言語のものにする。"""
    return t("common.note_separator").join(n for n in notes if n)


def split_notes(note: str) -> list[str]:
    """つなげたメモを分ける。どの言語の区切りでつなげたものでも分けられるようにする。"""
    seps = sorted(variants("common.note_separator"), key=len, reverse=True)
    return [n for n in re.split("|".join(re.escape(s) for s in seps), note) if n]


def variants(key: str) -> set[str]:
    """キーの文言を全言語分返す。区間のメモのように、書いたときの言語で残る文言を見分けるのに使う。"""
    entry = STRINGS.get(key, {})
    return {v for v in entry.values() if v} or {key}

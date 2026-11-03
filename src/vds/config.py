"""アプリ全体の設定。プロジェクトをまたいで使う値だけをここに置く。"""

from __future__ import annotations

import json
import os
from pathlib import Path

APP_ID = "voice-dataset-studio"
CONFIG_DIR = Path.home() / ".config" / APP_ID
CONFIG_FILE = CONFIG_DIR / "config.json"


def cache_dir(name: str) -> Path:
    """取得したモデルや変換したモデルを置くフォルダ。~/.cache/voice-dataset-studio/name を作って返す。"""
    d = Path.home() / ".cache" / APP_ID / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def get(key: str, default=None):
    return load().get(key, default)


def set_value(key: str, value) -> None:
    data = load()
    data[key] = value
    save(data)


def hf_token() -> str | None:
    """アプリの設定、環境変数、huggingface-cli login の順に探す。"""
    token = get("hf_token") or os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None

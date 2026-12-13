@echo off
chcp 65001 >nul
rem Voice-Dataset-Studio を起動する。初回は依存パッケージをインストールする。
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo uv が見つかりません。https://docs.astral.sh/uv/ からインストールしてください。
    pause
    exit /b 1
)

uv sync
if errorlevel 1 (
    echo 依存パッケージのインストールに失敗しました。
    pause
    exit /b 1
)

uv run voice-dataset-studio
if errorlevel 1 (
    echo アプリが異常終了しました。
    pause
    exit /b 1
)
endlocal

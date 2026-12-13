# Voice-Dataset-Studio

[English](README.md) | 日本語

動画ファイルから特定のキャラクターの声だけを切り出してwavファイルのデータセットとして書き出すGUIツールです。１つのプロジェクトで複数のキャラクターを扱えます。

## 必要なもの

- Windows 10/11 または Linux
- NVIDIA GPU と、CUDA 12.8 に対応したドライバ。VRAM は 8GB 以上を推奨します。
- [uv](https://docs.astral.sh/uv/)
- PATH の通った ffmpeg と ffprobe
- Hugging Face のアカウント。[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) のページで利用条件に同意し、読み取り権限のトークンを発行しておきます。

## インストールと起動

```bash
uv sync
uv run voice-dataset-studio
```

初回は「設定 → Hugging Face トークン」でトークンを入力します。モデルは初めて使うときに自動でダウンロードされます。画面右上のプルダウンで、表示する言語を日本語と英語から選べます。

## 使い方

1. 「ファイル → 新規プロジェクト」で、プロジェクト用の空のフォルダを選びます。動画 1 本あたり数百 MB を使います。
2. **1. 参照音声** で、切り出したいキャラクターを追加し、その声のファイルを入れて特徴量を計算します。BGM の少ない数秒から数十秒の声を、話し方の違うものも含めて複数入れると判定が安定します。
3. **2. 入力・音声分離** で動画を追加し、処理します。OP や ED などを除きたいときは「処理対象範囲を手動指定」で範囲を決められます。
4. **3. 話者抽出** で抽出し、ヒストグラムを見ながらキャラクターごとにしきい値を調整します。
5. **4. 文字起こし** で文字起こしします。
6. **5. 確認・修正** で、動画と波形を見ながら区間と文字起こしを直します。キー操作は「ショートカット一覧」で確かめられます。
7. **6. 書き出し** で書き出すキャラクターと書き出し形式を選び、書き出します。

工程 2〜4 は「実行 → 工程 2〜4 をまとめて実行」で続けて実行できます。実行中は「中断」で止め、「再開」で続きから処理できます。

## 出力

```
<出力先>/<speaker>/
  wavs/clip_00001.wav ...   モノラル、16bit
  metadata.csv              audio_path, text, speaker_id, caption
  <書き出し形式のファイル>
```

書き出し形式は次から選べます。

- Irodori-TTS v4.1 の学習
- Irodori-TTS v5 の学習
- Hugging Face datasets
- LJSpeech 形式
- Style-Bert-VITS2

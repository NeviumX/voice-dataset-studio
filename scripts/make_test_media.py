"""動作確認用のテスト素材を作る。

Windows の音声合成で複数の話者の台詞を作り、BGM と効果音、テスト映像を重ねて
地デジ録画に近い MPEG-TS を出力する。映像は MPEG-2、音声は AAC にする。
OneCore の日本語音声を使うため、PowerShell 7 が必要。

    uv run python scripts/make_test_media.py <出力フォルダ>
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SR = 48000

TARGET = "Microsoft Haruka Desktop"
OTHERS = ["Microsoft Ayumi", "Microsoft Ichiro"]

DIALOGUE = [
    (TARGET, "おはようございます。今日はとてもいい天気ですね。"),
    (OTHERS[1], "そうだね。散歩にでも行こうか。"),
    (TARGET, "いいですね、公園まで歩いてみましょう。途中でパン屋さんにも寄りたいです。"),
    (OTHERS[0], "私も一緒に行ってもいいかな。"),
    (TARGET, "もちろんです。みんなで行った方が楽しいですから。"),
    (OTHERS[1], "じゃあ準備ができたら出発しよう。"),
    (TARGET, "はい、すぐに準備しますね。少しだけ待っていてください。"),
    (OTHERS[0], "急がなくても大丈夫だよ。"),
    (TARGET, "ありがとうございます。それでは、帽子と水筒を持ってきます。"),
    (OTHERS[1], "天気予報では午後から雨になるらしいよ。"),
    (TARGET, "それなら傘も持っていきましょう。念のため、折りたたみ傘を二本用意しておきますね。"),
]
REFERENCE = [
    "これは参照用の音声です。私の声の特徴をよく覚えてください。",
    "明日は図書館に行って、新しい本を借りる予定です。",
]

PS = r"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('{voice}')
$s.Rate = 0
$s.SetOutputToWaveFile('{path}')
$s.Speak([IO.File]::ReadAllText('{text}', [Text.Encoding]::UTF8))
$s.Dispose()
"""


def tts(voice: str, text: str, path: Path) -> np.ndarray:
    tf = path.with_suffix(".txt")
    tf.write_text(text, encoding="utf-8")
    script = PS.format(voice=voice, path=str(path), text=str(tf))
    subprocess.run(["pwsh", "-NoProfile", "-Command", script], check=True)
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    data = data.mean(1)
    return soxr.resample(data, sr, SR).astype(np.float32)


def bgm(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    chords = [(261.6, 329.6, 392.0), (220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7)]
    out = np.zeros(n, np.float32)
    bar = 2 * SR
    for b in range(0, n, bar):
        seg = slice(b, min(n, b + bar))
        for f in chords[(b // bar) % 4]:
            out[seg] += 0.05 * np.sin(2 * np.pi * f * t[seg]) * np.exp(-((t[seg] - t[b]) % 0.5) * 2)
    rng = np.random.default_rng(0)
    out += 0.004 * rng.standard_normal(n).astype(np.float32)
    for k in range(int(n / SR / 7)):  # 効果音の代わりのクリック音
        p = int((k * 7 + 3.3) * SR)
        if p + 2000 < n:
            out[p:p + 2000] += 0.3 * np.exp(-np.arange(2000) / 200) * rng.standard_normal(2000)
    return out


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_tts"
    tmp.mkdir(exist_ok=True)
    pieces = []
    truth = []
    pos = 1.5 * SR
    rng = np.random.default_rng(1)
    for k, (voice, text) in enumerate(DIALOGUE):
        wav = tts(voice, text, tmp / f"line{k:02d}.wav")
        pieces.append((int(pos), wav))
        truth.append((pos / SR, (pos + len(wav)) / SR, voice, text))
        pos += len(wav) + int(rng.uniform(0.35, 0.9) * SR)
    n = int(pos + 2 * SR)
    voice_track = np.zeros(n, np.float32)
    for p, w in pieces:
        voice_track[p:p + len(w)] += w
    mix = 0.8 * voice_track + bgm(n)
    stereo = np.stack([mix, mix * 0.97], 1)
    sf.write(str(out_dir / "mix.wav"), stereo, SR, subtype="PCM_16")

    ref = np.concatenate([np.concatenate([tts(TARGET, t, tmp / f"ref{k}.wav"), np.zeros(SR // 2, np.float32)])
                          for k, t in enumerate(REFERENCE)])
    sf.write(str(out_dir / "reference.wav"), ref, SR, subtype="PCM_16")

    dur = n / SR
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1440x1080:rate=29.97:duration={dur}",
        "-itsoffset", "0.3", "-i", str(out_dir / "mix.wav"),
        "-map", "0:v", "-map", "1:a",
        "-vf", r"tinterlace=mode=interleave_top,drawtext=text='%{pts\:hms}':fontsize=96:x=40:y=40:fontcolor=white:box=1",
        "-c:v", "mpeg2video", "-b:v", "8M", "-flags", "+ilme+ildct", "-top", "1",
        "-c:a", "aac", "-b:a", "192k", "-f", "mpegts", str(out_dir / "test_broadcast.ts"),
    ], check=True)
    with open(out_dir / "truth.tsv", "w", encoding="utf-8") as f:
        for s, e, v, t in truth:
            f.write(f"{s + 0.3:.3f}\t{e + 0.3:.3f}\t{v}\t{t}\n")
    print("done", out_dir)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "testdata"))

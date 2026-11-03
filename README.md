# Voice-Dataset-Studio

English | [日本語](README_JP.md)

A GUI tool that cuts out only a specific character's voice from video files and exports it as a dataset of wav files. One project can handle multiple characters.

## Requirements

- Windows 10/11 or Linux
- An NVIDIA GPU with a driver that supports CUDA 12.8. 8 GB of VRAM or more is recommended.
- [uv](https://docs.astral.sh/uv/)
- ffmpeg and ffprobe on PATH
- A Hugging Face account. Accept the terms on the [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) page and create a token with read access.

## Install and run

```bash
uv sync
uv run voice-dataset-studio
```

On first launch, enter your token under "Settings → Hugging Face token...". Models are downloaded automatically the first time they are used. Use the dropdown at the top right to switch the display language between Japanese and English.

## Usage

1. Choose an empty folder for the project with "File → New project...". Each video uses a few hundred MB.
2. In **1. Reference audio**, add the characters you want to cut out, add files of their voices, and compute the features. Several clips of a few to a few tens of seconds with little background music, including different speaking styles, make detection more stable.
3. In **2. Input & separation**, add videos and process them. To exclude parts such as the opening or ending, set ranges with "Set processing ranges".
4. In **3. Speaker extraction**, run the extraction and adjust each character's threshold while looking at the histogram.
5. In **4. Transcription**, transcribe the segments.
6. In **5. Review**, fix the segments and transcripts while watching the video and waveform. The keyboard shortcuts are listed under "Shortcuts".
7. In **6. Export**, choose the characters and the export format, then export.

Steps 2 to 4 can be run in one go with "Run → Run steps 2-4 together". While a task is running, "Stop" halts it and "Resume" continues from where it stopped.

## Output

```
<output folder>/<speaker>/
  wavs/clip_00001.wav ...   mono, 16-bit
  metadata.csv              audio_path, text, speaker_id, caption
  <files for the export format>
```

The export format can be Irodori-TTS LoRA training, Hugging Face datasets, LJSpeech format or Style-Bert-VITS2. Uncheck "Separate folder per character" to export all characters together into the output folder.

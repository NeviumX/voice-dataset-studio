"""画面やログに出す文言。キーごとに日本語と英語をまとめる。

キーは「モジュール.関数やクラス.番号」の形で、文言を使うコードの場所を表す。コードでは i18n.t() にキーを渡して引く。
文言の {名前} は、t() に渡した値で置き換える。英語が空なら日本語を使う。
"""

STRINGS: dict[str, dict[str, str]] = {
    # ---- common
    'common.note_separator': {
        'ja': '、',
        'en': ', ',
    },
    # ---- convert
    'convert.convert_video.1': {
        'ja': '{name}: 音声ストリームがありません',
        'en': '{name}: no audio stream',
    },
    'convert.convert_video.2': {
        'ja': '[{name}] 音声を取り出しています: {label}',
        'en': '[{name}] Extracting audio: {label}',
    },
    'convert.convert_video.3': {
        'ja': '音声の取り出し',
        'en': 'Extracting audio',
    },
    'convert.convert_video.4': {
        'ja': '[{name}] ラウドネスを {target_lufs:.1f} LUFS に合わせました。ゲインは {gain:+.1f} dB です。',
        'en': '[{name}] Adjusted loudness to {target_lufs:.1f} LUFS. Gain: {gain:+.1f} dB.',
    },
    'convert.convert_video.5': {
        'ja': '音量調節',
        'en': 'Adjusting volume',
    },
    'convert.convert_video.6': {
        'ja': '[{name}] プレビュー用の動画を作っています',
        'en': '[{name}] Creating a preview video',
    },
    'convert.convert_video.7': {
        'ja': 'プレビュー動画',
        'en': 'Preview video',
    },
    'convert.module.1': {
        'ja': '作らずに元の動画を使う',
        'en': "Don't create; use the original video",
    },
    'convert.module.2': {
        'ja': 'TS など MPEG-2 やインターレースの動画だけ作る',
        'en': 'Create only for MPEG-2 or interlaced videos such as TS',
    },
    'convert.module.3': {
        'ja': 'すべての動画で作る',
        'en': 'Create for all videos',
    },
    # ---- dialogue
    'dialogue.checkpoint_path.1': {
        'ja': 'BandIt v2 の重みを取得しています。約 450MB あり、初回だけ時間がかかります: {url}',
        'en': 'Downloading the BandIt v2 weights (about 450 MB; first time only): {url}',
    },
    # ---- export
    'export.export_dataset.1': {
        'ja': '未対応の出力先です: {export_target}',
        'en': 'Unsupported export target: {export_target}',
    },
    'export.export_dataset.2': {
        'ja': '書き出す区間がありません。採用にチェックが入っているか、長さの範囲を確認してください。',
        'en': 'There are no segments to export. Check that segments are marked as included and that their lengths are within range.',
    },
    'export.export_dataset.3': {
        'ja': 'メタデータ',
        'en': 'Metadata',
    },
    # ---- main
    'main.MainWindow.__init__.1': {
        'ja': 'ログ',
        'en': 'Log',
    },
    'main.MainWindow.__init__.2': {
        'ja': '中断',
        'en': 'Stop',
    },
    'main.MainWindow.__init__.3': {
        'ja': '再開',
        'en': 'Resume',
    },
    'main.MainWindow.__init__.4': {
        'ja': '前回のプロジェクトを開けませんでした: {e}',
        'en': 'Could not open the last project: {e}',
    },
    'main.MainWindow._after_open.1': {
        'ja': 'プロジェクトを開きました: {root}',
        'en': 'Opened project: {root}',
    },
    'main.MainWindow._build_menu.1': {
        'ja': 'ファイル(&F)',
        'en': '&File',
    },
    'main.MainWindow._build_menu.10': {
        'ja': 'GPU の状態を表示',
        'en': 'Show GPU status',
    },
    'main.MainWindow._build_menu.2': {
        'ja': '新規プロジェクト...',
        'en': 'New project...',
    },
    'main.MainWindow._build_menu.3': {
        'ja': 'プロジェクトを開く...',
        'en': 'Open project...',
    },
    'main.MainWindow._build_menu.4': {
        'ja': '保存',
        'en': 'Save',
    },
    'main.MainWindow._build_menu.5': {
        'ja': '終了',
        'en': 'Quit',
    },
    'main.MainWindow._build_menu.6': {
        'ja': '実行(&R)',
        'en': '&Run',
    },
    'main.MainWindow._build_menu.7': {
        'ja': '工程 2〜4 をまとめて実行',
        'en': 'Run steps 2-4 together',
    },
    'main.MainWindow._build_menu.8': {
        'ja': '設定(&S)',
        'en': '&Settings',
    },
    'main.MainWindow._build_menu.9': {
        'ja': 'Hugging Face トークン...',
        'en': 'Hugging Face token...',
    },
    'main.MainWindow._maybe_save.1': {
        'ja': '保存の確認',
        'en': 'Save changes',
    },
    'main.MainWindow._maybe_save.2': {
        'ja': '変更を保存しますか?',
        'en': 'Save your changes?',
    },
    'main.MainWindow._set_resume.1': {
        'ja': '中断した「{resume}」を続きから処理します',
        'en': 'Continue the stopped "{resume}"',
    },
    'main.MainWindow._update_title.1': {
        'ja': 'プロジェクトなし',
        'en': 'No project',
    },
    'main.MainWindow.cancel_task.1': {
        'ja': '中断しています。区切りのよいところで止まります。',
        'en': 'Stopping. It will stop at the next safe point.',
    },
    'main.MainWindow.choose_project.1': {
        'ja': 'プロジェクトを開く',
        'en': 'Open project',
    },
    'main.MainWindow.closeEvent.1': {
        'ja': '終了',
        'en': 'Quit',
    },
    'main.MainWindow.closeEvent.2': {
        'ja': '処理が実行中です。中断してから終了してください。',
        'en': 'A task is running. Stop it before quitting.',
    },
    'main.MainWindow.new_project.1': {
        'ja': 'プロジェクトを作る空のフォルダを選ぶか、新しく作成してください',
        'en': 'Choose an empty folder for the project, or create a new one',
    },
    'main.MainWindow.new_project.2': {
        'ja': '新規プロジェクト',
        'en': 'New project',
    },
    'main.MainWindow.new_project.3': {
        'ja': 'フォルダが空ではないので、中にサブフォルダを作ります。名前:',
        'en': 'The folder is not empty, so a subfolder will be created in it. Name:',
    },
    'main.MainWindow.resume_task.1': {
        'ja': '中断した {title} を再開します',
        'en': 'Resuming the stopped {title}',
    },
    'main.MainWindow.run_all.1': {
        'ja': '一括実行',
        'en': 'Run all',
    },
    'main.MainWindow.run_all.2': {
        'ja': '先に 1. 参照音声で、キャラクターの特徴量を計算してください。',
        'en': 'First compute the character features in 1. Reference audio.',
    },
    'main.MainWindow.run_all.3': {
        'ja': '工程 2〜4 の一括実行',
        'en': 'Steps 2-4 together',
    },
    'main.MainWindow.run_all.apply.1': {
        'ja': '処理できなかった動画',
        'en': 'Videos that could not be processed',
    },
    'main.MainWindow.run_all.task.1': {
        'ja': 'wav 化と音声分離',
        'en': 'wav conversion and separation',
    },
    'main.MainWindow.run_all.task.2': {
        'ja': '話者抽出',
        'en': 'Speaker extraction',
    },
    'main.MainWindow.run_all.task.3': {
        'ja': '文字起こし',
        'en': 'Transcription',
    },
    'main.MainWindow.run_task.1': {
        'ja': '実行中',
        'en': 'Busy',
    },
    'main.MainWindow.run_task.2': {
        'ja': 'ほかの処理が実行中です。終わるまで待つか、中断してください。',
        'en': 'Another task is running. Wait for it to finish or stop it.',
    },
    'main.MainWindow.run_task.3': {
        'ja': '=== {title} を開始します',
        'en': '=== Starting {title}',
    },
    'main.MainWindow.run_task.failed.1': {
        'ja': '{title} でエラーが起きました',
        'en': 'An error occurred in {title}',
    },
    'main.MainWindow.run_task.failed.2': {
        'ja': '{title} のエラー',
        'en': '{title} error',
    },
    'main.MainWindow.run_task.interrupted.1': {
        'ja': '{title} を中断しました',
        'en': 'Stopped {title}',
    },
    'main.MainWindow.run_task.interrupted.2': {
        'ja': '{title} を中断しました。済んだところまでの結果は保存してあり、「再開」で続きから処理します。',
        'en': 'Stopped {title}. Results so far are saved; press Resume to continue.',
    },
    'main.MainWindow.run_task.ok.1': {
        'ja': '{title} が終わりました。{v:.0f} 秒かかりました。',
        'en': '{title} finished in {v:.0f} seconds.',
    },
    'main.MainWindow.save_project.1': {
        'ja': '保存しました',
        'en': 'Saved',
    },
    'main.MainWindow.set_hf_token.1': {
        'ja': 'Hugging Face トークン',
        'en': 'Hugging Face token',
    },
    'main.MainWindow.set_hf_token.2': {
        'ja': 'pyannote/speaker-diarization-community-1 を使うには、Hugging Face でモデルの利用条件に同意し、\n読み取り権限のトークンを発行して入力してください。空欄なら huggingface-cli login の設定を使います。',
        'en': "To use pyannote/speaker-diarization-community-1, accept the model's terms on Hugging Face,\nthen create a token with read access and enter it here. If left empty, the huggingface-cli login settings are used.",
    },
    'main.MainWindow.show_gpu.1': {
        'ja': 'CUDA が使えません。CPU で処理するのでかなり遅くなります。',
        'en': 'CUDA is not available. Processing will run on the CPU and be much slower.',
    },
    'main.MainWindow.show_gpu.2': {
        'ja': '{get_device_name}\nVRAM 空き {v:.1f} GB / {v2:.1f} GB\nPyTorch {version} / CUDA {cuda}',
        'en': '{get_device_name}\nFree VRAM {v:.1f} GB / {v2:.1f} GB\nPyTorch {version} / CUDA {cuda}',
    },
    'main.language.busy': {
        'ja': '処理が実行中です。言語は処理が終わってから切り替えてください。',
        'en': 'A task is running. Switch the language after it finishes.',
    },
    'main.language.switched': {
        'ja': '表示する言語を{name}にしました',
        'en': 'Switched the display language to {name}',
    },
    'main.language.tip': {
        'ja': '表示する言語',
        'en': 'Display language',
    },
    # ---- media
    'media.ffmpeg_exe.1': {
        'ja': 'ffmpeg が見つかりません。PATH に ffmpeg を追加してください。',
        'en': 'ffmpeg was not found. Add ffmpeg to PATH.',
    },
    'media.ffprobe_exe.1': {
        'ja': 'ffprobe が見つかりません。PATH に ffprobe を追加してください。',
        'en': 'ffprobe was not found. Add ffprobe to PATH.',
    },
    'media.probe.1': {
        'ja': 'ffprobe に失敗しました: {strip}',
        'en': 'ffprobe failed: {strip}',
    },
    'media.run_ffmpeg.1': {
        'ja': 'キャンセルされました',
        'en': 'Cancelled',
    },
    'media.run_ffmpeg.2': {
        'ja': 'ffmpeg に失敗しました:\n',
        'en': 'ffmpeg failed:\n',
    },
    # ---- metadata
    'metadata.AudioFolderCsv.1': {
        'ja': 'Hugging Face datasets の audiofolder 形式。列は file_name, text, speaker, caption。load_dataset("audiofolder", data_dir=出力先) で読み込める。',
        'en': 'Hugging Face datasets audiofolder format. Columns: file_name, text, speaker, caption. Load with load_dataset("audiofolder", data_dir=<output folder>).',
    },
    'metadata.DatasetCsv.1': {
        'ja': '既定で書き出す CSV。列は audio_path, text, speaker_id, caption。audio_path は metadata.csv から見た wav ファイルの相対パス、text は確認画面で修正したあとの文字起こし、speaker_id は speaker の名前。',
        'en': 'Default CSV. Columns: audio_path, text, speaker_id, caption. audio_path is the wav path relative to metadata.csv, text is the transcript after edits in the review screen, and speaker_id is the speaker name.',
    },
    'metadata.DatasetCsvNoCaption.1': {
        'ja': 'キャプションを使わない出力先で書き出す、既定の CSV。列は audio_path, text, speaker_id。',
        'en': "Default CSV for export targets that don't use captions. Columns: audio_path, text, speaker_id.",
    },
    'metadata.IrodoriV5Parquet.1': {
        'ja': 'Irodori-TTS v5 向けの、音声を埋め込んだ Hugging Face datasets の parquet 形式。列は audio, text, speaker, voice_caption, style_caption, duration。キャプションの列は文字列のリストで、空なら null になる。',
        'en': 'Hugging Face datasets parquet with embedded audio for Irodori-TTS v5. Columns: audio, text, speaker, voice_caption, style_caption, duration. The caption columns are lists of strings, or null when empty.',
    },
    'metadata.DatasetCsvV5.1': {
        'ja': 'Irodori-TTS v5 向けの CSV。列は audio_path, text, speaker_id, voice_caption, style_caption。キャプションの列は文字列のリストを JSON の配列で書いたもので、空なら [] になる。',
        'en': 'CSV for Irodori-TTS v5. Columns: audio_path, text, speaker_id, voice_caption, style_caption. The caption columns hold lists of strings written as JSON arrays, or [] when empty.',
    },
    'metadata.HfParquet.1': {
        'ja': '音声を埋め込んだ Hugging Face datasets の parquet 形式。列は audio, text, speaker, caption, duration。load_dataset("parquet", data_files=...) で読み込める。',
        'en': 'Hugging Face datasets parquet with embedded audio. Columns: audio, text, speaker, caption, duration. Load with load_dataset("parquet", data_files=...).',
    },
    'metadata.JsonLines.1': {
        'ja': '全項目を 1 行 1 クリップの JSON で書き出す。切り出し元の動画名、時刻、類似度も含む。',
        'en': 'All fields as one JSON object per clip per line, including the source video name, times and similarity.',
    },
    'metadata.LJSpeech.1': {
        'ja': 'LJSpeech 形式。拡張子なしのファイル名|テキスト|テキスト の 3 列を | 区切りで書く。ヘッダーはない。',
        'en': 'LJSpeech format: three |-separated columns, file name without extension|text|text. No header.',
    },
    'metadata.StyleBertVits2.1': {
        'ja': 'Style-Bert-VITS2 などで使う esd.list 形式。wav ファイル名|話者|JP|テキスト を 1 行ずつ書く。',
        'en': 'esd.list format used by Style-Bert-VITS2 and others: one line per clip, wav file name|speaker|JP|text.',
    },
    'metadata.module.1': {
        'ja': 'Irodori-TTS v4.1 の学習',
        'en': 'Irodori-TTS v4.1 training',
    },
    'metadata.module.9': {
        'ja': 'Irodori-TTS v5 の学習',
        'en': 'Irodori-TTS v5 training',
    },
    'metadata.module.10': {
        'ja': '音声を埋め込んだ train.parquet を書き出す。Irodori-TTS v5 の prepare_manifest.py に --dataset parquet で渡せる。キャプションは Voice と Style に分かれ、voice_caption と style_caption の列に入るので、--voice-caption-column voice_caption と --style-caption-column style_caption を指定する。metadata.csv にも同じ 2 列を JSON の配列で書く。確認用に metadata.jsonl も書き出す。',
        'en': 'Writes train.parquet with embedded audio, which can be passed to Irodori-TTS v5 prepare_manifest.py with --dataset parquet. Captions are split into Voice and Style and go in the voice_caption and style_caption columns, so pass --voice-caption-column voice_caption and --style-caption-column style_caption. metadata.csv has the same two columns as JSON arrays. Also writes metadata.jsonl for checking.',
    },
    'metadata.module.2': {
        'ja': '音声を埋め込んだ train.parquet を書き出す。Irodori-TTS v4.1 の prepare_manifest.py に --dataset parquet で渡せる。キャプションは caption 列に入るので --caption-column caption を指定する。確認用に metadata.jsonl も書き出す。',
        'en': 'Writes train.parquet with embedded audio, which can be passed to Irodori-TTS v4.1 prepare_manifest.py with --dataset parquet. Captions go in the caption column, so pass --caption-column caption. Also writes metadata.jsonl for checking.',
    },
    'metadata.module.3': {
        'ja': 'audiofolder 形式の metadata.csv を書き出す。load_dataset("audiofolder", data_dir=出力先) で読み込める。audiofolder 形式は file_name の列が必要なので、既定の metadata.csv の代わりにこちらを書き出す。確認用に metadata.jsonl も書き出す。',
        'en': 'Writes metadata.csv in audiofolder format, loadable with load_dataset("audiofolder", data_dir=<output folder>). The audiofolder format needs a file_name column, so this is written instead of the default metadata.csv. Also writes metadata.jsonl for checking.',
    },
    'metadata.module.4': {
        'ja': 'LJSpeech 形式',
        'en': 'LJSpeech format',
    },
    'metadata.module.5': {
        'ja': 'LJSpeech 形式の metadata_ljspeech.csv を書き出す。多くの TTS の学習コードが読み込める。',
        'en': 'Writes metadata_ljspeech.csv in LJSpeech format, which many TTS training scripts can read.',
    },
    'metadata.module.6': {
        'ja': 'esd.list を書き出す。Style-Bert-VITS2 などで使う「ファイル名|話者|言語|テキスト」の形式。',
        'en': 'Writes esd.list, the "file name|speaker|language|text" format used by Style-Bert-VITS2 and others.',
    },
    'metadata.module.7': {
        'ja': 'すべての形式',
        'en': 'All formats',
    },
    'metadata.module.8': {
        'ja': '登録しているすべての形式のメタデータを書き出す。metadata.csv は、Hugging Face datasets の audiofolder 形式で書き出す。',
        'en': 'Writes metadata in every registered format. metadata.csv is written in the Hugging Face datasets audiofolder format.',
    },
    'metadata.register.1': {
        'ja': '形式の key が空か重複しています: {key!r}',
        'en': 'Format key is empty or duplicated: {key!r}',
    },
    'metadata.register_target.1': {
        'ja': '出力先の key が空か重複しています: {key!r}',
        'en': 'Export target key is empty or duplicated: {key!r}',
    },
    'metadata.write_metadata.1': {
        'ja': '未対応のメタデータ形式です: {key}',
        'en': 'Unsupported metadata format: {key}',
    },
    # ---- moss
    'moss.MossModel.__init__.1': {
        'ja': '{model_name} を読み込んでいます。初回は約 1.7GB を取得します。',
        'en': 'Loading {model_name}. The first run downloads about 1.7 GB.',
    },
    'moss.diarize.1': {
        'ja': '話者分離 {v}/{n}',
        'en': 'Diarization {v}/{n}',
    },
    'moss.diarize.on_token.1': {
        'ja': '話者分離 {v}/{n}',
        'en': 'Diarization {v}/{n}',
    },
    # ---- player
    'player._open_output.1': {
        'ja': 'WASAPI の出力装置がありません',
        'en': 'No WASAPI output device',
    },
    # ---- prepare
    'prepare._Progress._emit.1': {
        'ja': 'wav 化 {n_conv}/{n}  分離 {n_sep}/{n2}',
        'en': 'wav {n_conv}/{n}  separation {n_sep}/{n2}',
    },
    'prepare.prepare_videos.1': {
        'ja': 'wav 化と音声分離はすべて済んでいます',
        'en': 'wav conversion and separation are already done for all videos',
    },
    'prepare.prepare_videos.2': {
        'ja': '{n} 本の動画を、{workers} 本ずつ並行して wav 化します',
        'en': 'Converting {n} videos to wav, {workers} at a time',
    },
    'prepare.prepare_videos.3': {
        'ja': '[{name}] 前回中断した分離を {v} 段目から再開します',
        'en': '[{name}] Resuming the interrupted separation from stage {v}',
    },
    'prepare.prepare_videos.4': {
        'ja': '分離モデルを読み込んでいます: {model}',
        'en': 'Loading separation model: {model}',
    },
    'prepare.prepare_videos.5': {
        'ja': 'wav 化: {e}',
        'en': 'wav conversion: {e}',
    },
    'prepare.prepare_videos.6': {
        'ja': '[{name}] wav 化に失敗しました: {e}',
        'en': '[{name}] wav conversion failed: {e}',
    },
    'prepare.prepare_videos.7': {
        'ja': '[{name}] {kind} を分離しました',
        'en': '[{name}] Separated {kind}',
    },
    'prepare.prepare_videos.separate_first.1': {
        'ja': '[{name}] 指定した {n} 個の範囲だけを分離します',
        'en': '[{name}] Separating only the {n} specified ranges',
    },
    'prepare.prepare_videos.separate_first.2': {
        'ja': '[{name}] {stages} を分離しました',
        'en': '[{name}] Separated {stages}',
    },
    'prepare.prepare_videos.separate_first.3': {
        'ja': '音声分離: {e}',
        'en': 'Separation: {e}',
    },
    'prepare.prepare_videos.separate_first.4': {
        'ja': '[{name}] 音声分離に失敗しました: {e}',
        'en': '[{name}] Separation failed: {e}',
    },
    # ---- preview
    'preview.RangeDialog.__init__.1': {
        'ja': '処理対象範囲を手動指定 - {name}',
        'en': 'Set processing ranges - {name}',
    },
    'preview.RangeDialog.__init__.10': {
        'ja': '範囲を追加',
        'en': 'Add range',
    },
    'preview.RangeDialog.__init__.11': {
        'ja': 'カーソル位置から 60 秒の範囲を追加します。波形で枠の端をドラッグして調整できます',
        'en': 'Adds a 60-second range from the cursor. Drag the edges of the box on the waveform to adjust it',
    },
    'preview.RangeDialog.__init__.12': {
        'ja': '開始をカーソル位置に',
        'en': 'Start at cursor',
    },
    'preview.RangeDialog.__init__.13': {
        'ja': '選択中の範囲の開始を、カーソル位置か再生中の位置にします',
        'en': 'Sets the start of the selected range to the cursor or the playback position',
    },
    'preview.RangeDialog.__init__.14': {
        'ja': '終了をカーソル位置に',
        'en': 'End at cursor',
    },
    'preview.RangeDialog.__init__.15': {
        'ja': '選択中の範囲の終了を、カーソル位置か再生中の位置にします',
        'en': 'Sets the end of the selected range to the cursor or the playback position',
    },
    'preview.RangeDialog.__init__.16': {
        'ja': '範囲を反転',
        'en': 'Invert ranges',
    },
    'preview.RangeDialog.__init__.17': {
        'ja': '指定した範囲と範囲の外を入れ替えます。除きたい場面を指定してから反転すると、それ以外を処理対象にできます',
        'en': 'Swaps the ranges and everything outside them. Mark the scenes to exclude, then invert to process everything else',
    },
    'preview.RangeDialog.__init__.18': {
        'ja': '範囲を削除',
        'en': 'Delete range',
    },
    'preview.RangeDialog.__init__.19': {
        'ja': 'すべて削除して全体を対象にする',
        'en': 'Delete all and process the whole video',
    },
    'preview.RangeDialog.__init__.2': {
        'ja': '▶ カーソルから',
        'en': '▶ From cursor',
    },
    'preview.RangeDialog.__init__.20': {
        'ja': 'キャンセル',
        'en': 'Cancel',
    },
    'preview.RangeDialog.__init__.3': {
        'ja': '波形のカーソル位置から再生します (Space)',
        'en': 'Play from the waveform cursor (Space)',
    },
    'preview.RangeDialog.__init__.4': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.RangeDialog.__init__.5': {
        'ja': '■ 停止',
        'en': '■ Stop',
    },
    'preview.RangeDialog.__init__.6': {
        'ja': '波形を読み込んでいます…',
        'en': 'Loading the waveform…',
    },
    'preview.RangeDialog.__init__.7': {
        'ja': '開始',
        'en': 'Start',
    },
    'preview.RangeDialog.__init__.8': {
        'ja': '終了',
        'en': 'End',
    },
    'preview.RangeDialog.__init__.9': {
        'ja': '長さ',
        'en': 'Length',
    },
    'preview.RangeDialog._load_wave.1': {
        'ja': '波形を読み込めませんでした: {msg}',
        'en': 'Could not load the waveform: {msg}',
    },
    'preview.RangeDialog._on_state.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.RangeDialog._on_state.2': {
        'ja': '▶ 再開',
        'en': '▶ Resume',
    },
    'preview.RangeDialog._on_wave_loaded.1': {
        'ja': '波形をクリックするとカーソルを置き、ダブルクリックでその位置の範囲を選択します。選択中の範囲は橙色の枠で表示され、枠の端をドラッグして動かせます。',
        'en': 'Click the waveform to place the cursor; double-click to select the range there. The selected range is shown with an orange box; drag its edges to move them.',
    },
    'preview.RangeDialog._refresh.1': {
        'ja': '{duration:.1f} 秒',
        'en': '{duration:.1f} s',
    },
    'preview.RangeDialog._refresh.2': {
        'ja': '{n} 個の範囲、合計 {v:.1f} 分を処理します。範囲の外は音声分離と話者抽出の対象になりません。',
        'en': 'Processing {n} ranges, {v:.1f} minutes in total. Outside the ranges, no separation or speaker extraction is done.',
    },
    'preview.RangeDialog._refresh.3': {
        'ja': '範囲を指定していないので、動画全体を処理します。',
        'en': 'No ranges are set, so the whole video will be processed.',
    },
    'preview.RangeDialog.invert_ranges.1': {
        'ja': '範囲を反転',
        'en': 'Invert ranges',
    },
    'preview.RangeDialog.invert_ranges.2': {
        'ja': '波形の読み込みが終わってから反転してください。',
        'en': 'Wait for the waveform to finish loading before inverting.',
    },
    'preview.RangeDialog.invert_ranges.3': {
        'ja': '範囲がないので反転できません。今は動画全体が処理対象です。',
        'en': 'There are no ranges to invert. The whole video is currently processed.',
    },
    'preview.RangeDialog.invert_ranges.4': {
        'ja': '範囲が動画全体を覆っているので、反転すると処理対象がなくなります。',
        'en': 'The ranges cover the whole video, so inverting would leave nothing to process.',
    },
    'preview.ReferencePreviewDialog.__init__.1': {
        'ja': '参照音声を試聴 - {name}',
        'en': 'Listen to reference audio - {name}',
    },
    'preview.ReferencePreviewDialog.__init__.2': {
        'ja': '▶ 再生',
        'en': '▶ Play',
    },
    'preview.ReferencePreviewDialog.__init__.3': {
        'ja': 'カーソル位置から再生します (Space で再生と一時停止を切り替え)',
        'en': 'Play from the cursor (Space toggles play and pause)',
    },
    'preview.ReferencePreviewDialog.__init__.4': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.ReferencePreviewDialog.__init__.5': {
        'ja': '一時停止し、もう一度押すと同じ位置から再開します',
        'en': 'Pause; press again to resume from the same position',
    },
    'preview.ReferencePreviewDialog.__init__.6': {
        'ja': '■ 停止',
        'en': '■ Stop',
    },
    'preview.ReferencePreviewDialog.__init__.7': {
        'ja': '再生を止め、カーソル位置に戻ります',
        'en': 'Stop playback and return to the cursor',
    },
    'preview.ReferencePreviewDialog.__init__.8': {
        'ja': '波形をクリックするとカーソルを置き、その位置から再生できます。',
        'en': 'Click the waveform to place the cursor and play from there.',
    },
    'preview.ReferencePreviewDialog.__init__.9': {
        'ja': '閉じる',
        'en': 'Close',
    },
    'preview.ReferencePreviewDialog._on_paused.1': {
        'ja': '▶ 再開',
        'en': '▶ Resume',
    },
    'preview.ReferencePreviewDialog._on_stopped.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.ReferencePreviewDialog.play.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.ReferencePreviewDialog.toggle_pause.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.SeparationPreviewDialog.__init__.1': {
        'ja': '分離結果を試聴 - {name}',
        'en': 'Listen to separation - {name}',
    },
    'preview.SeparationPreviewDialog.__init__.2': {
        'ja': '▶ カーソルから',
        'en': '▶ From cursor',
    },
    'preview.SeparationPreviewDialog.__init__.3': {
        'ja': '波形のカーソル位置から再生します (Space)',
        'en': 'Play from the waveform cursor (Space)',
    },
    'preview.SeparationPreviewDialog.__init__.4': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.SeparationPreviewDialog.__init__.5': {
        'ja': '■ 停止',
        'en': '■ Stop',
    },
    'preview.SeparationPreviewDialog.__init__.6': {
        'ja': '分離後の声',
        'en': 'Separated voice',
    },
    'preview.SeparationPreviewDialog.__init__.7': {
        'ja': '元の音声',
        'en': 'Original audio',
    },
    'preview.SeparationPreviewDialog.__init__.8': {
        'ja': '波形を読み込めませんでした: {msg}',
        'en': 'Could not load the waveform: {msg}',
    },
    'preview.SeparationPreviewDialog.__init__.9': {
        'ja': '閉じる',
        'en': 'Close',
    },
    'preview.SeparationPreviewDialog._on_paused.1': {
        'ja': '▶ 再開',
        'en': '▶ Resume',
    },
    'preview.SeparationPreviewDialog._on_stopped.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'preview.SeparationPreviewDialog._set_wave_label.1': {
        'ja': '分離後の声',
        'en': 'separated voice',
    },
    'preview.SeparationPreviewDialog._set_wave_label.2': {
        'ja': '元の音声',
        'en': 'original audio',
    },
    'preview.SeparationPreviewDialog._set_wave_label.3': {
        'ja': '{name}の波形を読み込んでいます…',
        'en': 'Loading the {name} waveform…',
    },
    'preview.SeparationPreviewDialog._set_wave_label.4': {
        'ja': '波形をクリックするとカーソルを置き、その位置から再生できます。表示しているのは{name}の波形です。',
        'en': 'Click the waveform to place the cursor and play from there. Showing the {name} waveform.',
    },
    'preview.warn_needs_redo.1': {
        'ja': '処理対象の範囲を変えると、音声分離と話者抽出をやり直す必要があります。',
        'en': 'Changing the processing ranges means separation and speaker extraction must be redone. ',
    },
    'preview.warn_needs_redo.2': {
        'ja': '確認画面で編集した区間も、話者抽出のやり直しで失われます。',
        'en': 'Segments edited in the review screen will also be lost when extraction is redone. ',
    },
    'preview.warn_needs_redo.3': {
        'ja': '処理対象範囲の変更',
        'en': 'Change processing ranges',
    },
    'preview.warn_needs_redo.4': {
        'ja': '続けますか?',
        'en': 'Continue?',
    },
    # ---- project
    'project.Project.new_character_name.1': {
        'ja': 'キャラクター {k}',
        'en': 'Character {k}',
    },
    # ---- review
    'review.ReviewTab.1': {
        'ja': '5. 確認・修正',
        'en': '5. Review',
    },
    'review.ReviewTab.2': {
        'ja': '波形の橙色の枠が選択中の区間です。枠の端をドラッグすると境界を動かせます。クリックで赤線のカーソルを置きダブルクリックでその区間を選択します。',
        'en': 'The orange box on the waveform is the selected segment. Drag its edges to move the boundaries. Click to place the red cursor; double-click to select the segment there.',
    },
    'review.ReviewTab.__init__.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'review.ReviewTab._build.1': {
        'ja': 'キャラクター',
        'en': 'Character',
    },
    'review.ReviewTab._build.10': {
        'ja': '結合 (M / E)',
        'en': 'Merge (M / E)',
    },
    'review.ReviewTab._build.11': {
        'ja': '分割 (C)',
        'en': 'Split (C)',
    },
    'review.ReviewTab._build.12': {
        'ja': '追加 (N)',
        'en': 'Add (N)',
    },
    'review.ReviewTab._build.13': {
        'ja': '削除 (Del)',
        'en': 'Delete (Del)',
    },
    'review.ReviewTab._build.14': {
        'ja': '再文字起こし (T)',
        'en': 'Re-transcribe (T)',
    },
    'review.ReviewTab._build.15': {
        'ja': '参照音声に追加',
        'en': 'Add to reference',
    },
    'review.ReviewTab._build.16': {
        'ja': '元に戻す',
        'en': 'Undo',
    },
    'review.ReviewTab._build.17': {
        'ja': 'やり直す',
        'en': 'Redo',
    },
    'review.ReviewTab._build.18': {
        'ja': 'ショートカット一覧',
        'en': 'Shortcuts',
    },
    'review.ReviewTab._build.19': {
        'ja': '▶ 区間',
        'en': '▶ Segment',
    },
    'review.ReviewTab._build.2': {
        'ja': '表示して編集するキャラクターの区間を切り替えます',
        'en': "Switch which character's segments to show and edit",
    },
    'review.ReviewTab._build.20': {
        'ja': '▶ 前後込み',
        'en': '▶ With context',
    },
    'review.ReviewTab._build.21': {
        'ja': '▶ カーソルから',
        'en': '▶ From cursor',
    },
    'review.ReviewTab._build.22': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'review.ReviewTab._build.23': {
        'ja': '再生を一時停止し、もう一度押すと同じ位置から再開します (K)',
        'en': 'Pause playback; press again to resume from the same position (K)',
    },
    'review.ReviewTab._build.24': {
        'ja': '■ 停止',
        'en': '■ Stop',
    },
    'review.ReviewTab._build.25': {
        'ja': '分離後の声',
        'en': 'Separated voice',
    },
    'review.ReviewTab._build.26': {
        'ja': '元の音声',
        'en': 'Original audio',
    },
    'review.ReviewTab._build.27': {
        'ja': 'ループ',
        'en': 'Loop',
    },
    'review.ReviewTab._build.28': {
        'ja': '映像のずれ',
        'en': 'Video offset',
    },
    'review.ReviewTab._build.29': {
        'ja': '映像と音声がずれて見えるときに調整します。正の値で映像を後ろにずらします。',
        'en': 'Adjust when video and audio look out of sync. A positive value delays the video.',
    },
    'review.ReviewTab._build.3': {
        'ja': '動画',
        'en': 'Video',
    },
    'review.ReviewTab._build.30': {
        'ja': '開始と終了を動かす刻み幅を切り替えます',
        'en': 'Switch the step size for moving the start and end',
    },
    'review.ReviewTab._build.31': {
        'ja': '開始',
        'en': 'Start',
    },
    'review.ReviewTab._build.32': {
        'ja': '← カーソル [',
        'en': '← Cursor [',
    },
    'review.ReviewTab._build.33': {
        'ja': '終了',
        'en': 'End',
    },
    'review.ReviewTab._build.34': {
        'ja': 'カーソル ] →',
        'en': 'Cursor ] →',
    },
    'review.ReviewTab._build.35': {
        'ja': '下端の帯は話者分離の発話で、緑は選んだキャラクターの参照音声に似ている発話、赤は似ていない発話です。',
        'en': "The bars at the bottom are diarized utterances: green ones sound like the selected character's reference audio, red ones don't.",
    },
    'review.ReviewTab._build.36': {
        'ja': '波形の操作方法',
        'en': 'How to use the waveform',
    },
    'review.ReviewTab._build.37': {
        'ja': '文字起こし。ここで修正した内容が書き出しの text になります。',
        'en': 'Transcript. What you edit here becomes the exported text.',
    },
    'review.ReviewTab._build.38': {
        'ja': 'キャプション',
        'en': 'Caption',
    },
    'review.ReviewTab._build.39': {
        'ja': '空欄なら書き出しタブの既定キャプションを使います',
        'en': 'If empty, the default caption from the Export tab is used',
    },
    'review.ReviewTab._build.40': {
        'ja': 'Voice キャプション',
        'en': 'Voice caption',
    },
    'review.ReviewTab._build.41': {
        'ja': 'Style キャプション',
        'en': 'Style caption',
    },
    'review.ReviewTab._build.42': {
        'ja': '話し方の説明。空欄なら書き出しタブの既定値を使います',
        'en': 'How it is spoken. If empty, the default from the Export tab is used',
    },
    'review.ReviewTab._build.43': {
        'ja': '声の主の説明。空欄なら書き出しタブの既定値を使います',
        'en': 'Who is speaking. If empty, the default from the Export tab is used',
    },
    'review.ReviewTab._build.4': {
        'ja': '表示',
        'en': 'Show',
    },
    'review.ReviewTab._build.5': {
        'ja': '類似度',
        'en': 'Similarity',
    },
    'review.ReviewTab._build.6': {
        'ja': '文字起こしを検索',
        'en': 'Search transcripts',
    },
    'review.ReviewTab._build.7': {
        'ja': '文字起こしにこの文字列を含む区間だけを表示します。空白で区切ると、すべての語を含む区間を表示します。全角と半角、大文字と小文字は区別しません。Ctrl+F でここに移ります。',
        'en': 'Show only segments whose transcript contains this text. Separate words with spaces to show segments containing all of them. Full-width/half-width and case are ignored. Ctrl+F jumps here.',
    },
    'review.ReviewTab._build.8': {
        'ja': '採用/除外 (Q)',
        'en': 'Include/exclude (Q)',
    },
    'review.ReviewTab._build.9': {
        'ja': '確認して次へ (R)',
        'en': 'Reviewed, next (R)',
    },
    'review.ReviewTab._commit_text.1': {
        'ja': '文字起こしの修正',
        'en': 'Edit transcript',
    },
    'review.ReviewTab._on_bounds_edited.1': {
        'ja': '境界の変更',
        'en': 'Change boundaries',
    },
    'review.ReviewTab._on_cell_edit.1': {
        'ja': '{field} の変更',
        'en': 'Change {field}',
    },
    'review.ReviewTab._on_play_paused.1': {
        'ja': '▶ 再開',
        'en': '▶ Resume',
    },
    'review.ReviewTab._on_play_stopped.1': {
        'ja': '⏸ 一時停止',
        'en': '⏸ Pause',
    },
    'review.ReviewTab._on_source_toggled.1': {
        'ja': '波形を読み込んでいます…',
        'en': 'Loading the waveform…',
    },
    'review.ReviewTab._on_wave_failed.1': {
        'ja': '波形を読み込めませんでした: {msg}',
        'en': 'Could not load the waveform: {msg}',
    },
    'review.ReviewTab._retranscribe.1': {
        'ja': '再文字起こし',
        'en': 'Re-transcribe',
    },
    'review.ReviewTab._retranscribe.done.1': {
        'ja': '再文字起こし',
        'en': 'Re-transcribe',
    },
    'review.ReviewTab._retranscribe.task.1': {
        'ja': '文字起こしモデルを読み込んでいます: {asr_model}',
        'en': 'Loading transcription model: {asr_model}',
    },
    'review.ReviewTab._show_shortcuts.1': {
        'ja': 'ショートカット',
        'en': 'Shortcuts',
    },
    'review.ReviewTab._show_wave_help.1': {
        'ja': '波形の操作方法',
        'en': 'How to use the waveform',
    },
    'review.ReviewTab._update_count.1': {
        'ja': '採用 {n}/{n2} 件  {v:.1f} 分  確認済み {rev}',
        'en': 'Included {n}/{n2}  {v:.1f} min  Reviewed {rev}',
    },
    'review.ReviewTab._update_count.2': {
        'ja': '  表示 {shown} 件',
        'en': '  Showing {shown}',
    },
    'review.ReviewTab._update_editor.1': {
        'ja': '区間が選択されていません',
        'en': 'No segment selected',
    },
    'review.ReviewTab._update_editor.2': {
        'ja': '{time} 〜 {time2}  ({duration:.2f} 秒)   類似度 {similarity:.3f}  [区間 {seg_similarity:.3f} / クラスタ {cluster_similarity:.3f}]   {note}',
        'en': '{time} – {time2}  ({duration:.2f} s)   similarity {similarity:.3f}  [segment {seg_similarity:.3f} / cluster {cluster_similarity:.3f}]   {note}',
    },
    'review.ReviewTab._warn_long.1': {
        'ja': '区間が最大長 {max_duration:.0f} 秒を超えています。書き出しでは除外されます。',
        'en': 'The segment is longer than the maximum of {max_duration:.0f} seconds and will be excluded from export.',
    },
    'review.ReviewTab.add_at_cursor.1': {
        'ja': 'その位置にはすでにこのキャラクターかほかのキャラクターの区間があります',
        'en': 'There is already a segment of this or another character at that position',
    },
    'review.ReviewTab.add_at_cursor.2': {
        'ja': '手動追加',
        'en': 'Added manually',
    },
    'review.ReviewTab.add_at_cursor.3': {
        'ja': '区間の追加',
        'en': 'Add segment',
    },
    'review.ReviewTab.add_to_reference.1': {
        'ja': '参照音声に追加',
        'en': 'Add to reference',
    },
    'review.ReviewTab.add_to_reference.2': {
        'ja': '{n} 件の区間を {name} の参照音声に追加しました。\n1. 参照音声タブで特徴量を計算し直し、3. 話者抽出をやり直すと反映されます。',
        'en': 'Added {n} segments to the reference audio of {name}.\nRecompute the features in the 1. Reference audio tab and redo 3. Speaker extraction to apply them.',
    },
    'review.ReviewTab.delete_selected.1': {
        'ja': '削除',
        'en': 'Delete',
    },
    'review.ReviewTab.merge.1': {
        'ja': '別々の動画の区間は結合できません',
        'en': "Segments from different videos can't be merged",
    },
    'review.ReviewTab.merge.2': {
        'ja': '結合',
        'en': 'Merge',
    },
    'review.ReviewTab.merge.fn.1': {
        'ja': '結合',
        'en': 'Merged',
    },
    'review.ReviewTab.nudge.1': {
        'ja': '境界の微調整',
        'en': 'Nudge boundaries',
    },
    'review.ReviewTab.review_next.1': {
        'ja': '確認済み',
        'en': 'Mark reviewed',
    },
    'review.ReviewTab.set_end_to_cursor.1': {
        'ja': '終了位置の設定',
        'en': 'Set end',
    },
    'review.ReviewTab.set_start_to_cursor.1': {
        'ja': '開始位置の設定',
        'en': 'Set start',
    },
    'review.ReviewTab.split_at_cursor.1': {
        'ja': 'カーソルを区間 {time}〜{time2} の内側に置いてください',
        'en': 'Place the cursor inside the segment {time}–{time2}',
    },
    'review.ReviewTab.split_at_cursor.2': {
        'ja': '分割',
        'en': 'Split',
    },
    'review.ReviewTab.split_at_cursor.fn.1': {
        'ja': '分割',
        'en': 'Split',
    },
    'review.ReviewTab.toggle_included.1': {
        'ja': '採用の切り替え',
        'en': 'Toggle include',
    },
    'review.module.1': {
        'ja': '全動画',
        'en': 'All videos',
    },
    'review.module.10': {
        'ja': 'カーソル位置で分割',
        'en': 'Split at the cursor',
    },
    'review.module.11': {
        'ja': '結合。1 行だけなら次の区間と結合',
        'en': 'Merge. With one row selected, merge with the next segment',
    },
    'review.module.12': {
        'ja': 'カーソル位置に区間を追加',
        'en': 'Add a segment at the cursor',
    },
    'review.module.13': {
        'ja': '選択区間を再文字起こし',
        'en': 'Re-transcribe the selected segments',
    },
    'review.module.14': {
        'ja': '選択区間を削除',
        'en': 'Delete the selected segments',
    },
    'review.module.15': {
        'ja': '文字起こしを検索',
        'en': 'Search transcripts',
    },
    'review.module.16': {
        'ja': '元に戻す / やり直す',
        'en': 'Undo / redo',
    },
    'review.module.2': {
        'ja': '区間を再生 / 停止',
        'en': 'Play / stop the segment',
    },
    'review.module.3': {
        'ja': '前後 1 秒を含めて再生',
        'en': 'Play with 1 second before and after',
    },
    'review.module.4': {
        'ja': 'カーソル位置から再生',
        'en': 'Play from the cursor',
    },
    'review.module.5': {
        'ja': '一時停止 / 再開',
        'en': 'Pause / resume',
    },
    'review.module.6': {
        'ja': '一覧で上 / 下の区間へ。Shift を押しながらで範囲を選択',
        'en': 'Move up / down in the list. Hold Shift to select a range',
    },
    'review.module.7': {
        'ja': '採用 / 除外の切り替え',
        'en': 'Toggle include / exclude',
    },
    'review.module.8': {
        'ja': '確認済みにして次の区間へ',
        'en': 'Mark reviewed and go to the next segment',
    },
    'review.module.9': {
        'ja': '開始 / 終了をカーソル位置へ',
        'en': 'Set start / end to the cursor',
    },
    # ---- segmenter
    'segmenter.module.1': {
        'ja': '境界が音の途中',
        'en': 'Boundary mid-sound',
    },
    'segmenter.module.2': {
        'ja': '声の重なり',
        'en': 'Overlapping voices',
    },
    'segmenter.module.3': {
        'ja': '短い',
        'en': 'Short',
    },
    # ---- segments
    'segments._tooltip.1': {
        'ja': '区間単位 {seg_similarity:.3f} / 話者クラスタ {cluster_similarity:.3f}\n話者ラベル {speaker}',
        'en': 'Segment {seg_similarity:.3f} / speaker cluster {cluster_similarity:.3f}\nSpeaker label {speaker}',
    },
    'segments.module.1': {
        'ja': '採用',
        'en': 'Incl.',
    },
    'segments.module.10': {
        'ja': '結合',
        'en': 'Merged',
    },
    'segments.module.11': {
        'ja': '文字起こし',
        'en': 'Transcript',
    },
    'segments.module.12': {
        'ja': 'すべて',
        'en': 'All',
    },
    'segments.module.13': {
        'ja': '採用のみ',
        'en': 'Included only',
    },
    'segments.module.14': {
        'ja': '除外のみ',
        'en': 'Excluded only',
    },
    'segments.module.15': {
        'ja': '未確認のみ',
        'en': 'Unreviewed only',
    },
    'segments.module.16': {
        'ja': '長さが範囲外',
        'en': 'Length out of range',
    },
    'segments.module.2': {
        'ja': '確認',
        'en': 'Done',
    },
    'segments.module.3': {
        'ja': '動画',
        'en': 'Video',
    },
    'segments.module.4': {
        'ja': '#00 動画の名前',
        'en': '#00 Video name',
    },
    'segments.module.5': {
        'ja': '開始',
        'en': 'Start',
    },
    'segments.module.6': {
        'ja': '終了',
        'en': 'End',
    },
    'segments.module.7': {
        'ja': '長さ',
        'en': 'Length',
    },
    'segments.module.8': {
        'ja': '類似度',
        'en': 'Similarity',
    },
    'segments.module.9': {
        'ja': 'メモ',
        'en': 'Note',
    },
    # ---- separate
    'separate._pick_stem.1': {
        'ja': '分離結果から {kind} のステムが見つかりません: {v}',
        'en': 'The {kind} stem was not found in the separation output: {v}',
    },
    'separate.module.1': {
        'ja': 'BS-RoFormer viperx 1297。高精度で定番',
        'en': 'BS-RoFormer viperx 1297. Accurate, a standard choice',
    },
    'separate.module.10': {
        'ja': '声の分離モデルのあとに BandIt v2 で効果音を除く',
        'en': 'Vocal separation model, then BandIt v2 to remove sound effects',
    },
    'separate.module.11': {
        'ja': 'BandIt v2 だけ。台詞、音楽、効果音に分けて台詞を使う',
        'en': 'BandIt v2 only. Splits into dialogue, music and effects, and uses the dialogue',
    },
    'separate.module.2': {
        'ja': 'Mel-Band RoFormer Kim。声が自然に残りやすい',
        'en': 'Mel-Band RoFormer Kim. Keeps voices natural',
    },
    'separate.module.3': {
        'ja': 'Mel-Band RoFormer Kim FT2 bleedless。BGM の漏れが少ない',
        'en': 'Mel-Band RoFormer Kim FT2 bleedless. Little music bleed',
    },
    'separate.module.4': {
        'ja': '使わない',
        'en': 'None',
    },
    'separate.module.5': {
        'ja': 'De-Reverb 弱め',
        'en': 'De-Reverb (light)',
    },
    'separate.module.6': {
        'ja': 'De-Reverb 標準',
        'en': 'De-Reverb (standard)',
    },
    'separate.module.7': {
        'ja': 'Denoise 標準',
        'en': 'Denoise (standard)',
    },
    'separate.module.8': {
        'ja': 'Denoise 強め',
        'en': 'Denoise (strong)',
    },
    'separate.module.9': {
        'ja': '声の分離モデルだけ。音楽の多い場面に強い',
        'en': 'Vocal separation model only. Good for music-heavy scenes',
    },
    # ---- speaker
    'speaker._PyannoteDiarizer.__init__.1': {
        'ja': '話者分離モデルを読み込めませんでした。Hugging Face のトークンと利用規約への同意を確認してください。',
        'en': "Could not load the diarization model. Check your Hugging Face token and that you accepted the model's terms.",
    },
    'speaker._diarize.hook.1': {
        'ja': '話者分離 {step_name}',
        'en': 'Diarization {step_name}',
    },
    'speaker.compute_reference.1': {
        'ja': '{name}: 参照音声が登録されていません',
        'en': '{name}: no reference audio registered',
    },
    'speaker.compute_reference.2': {
        'ja': '参照音声の準備 {name}',
        'en': 'Preparing reference audio {name}',
    },
    'speaker.compute_reference.3': {
        'ja': '埋め込みの計算',
        'en': 'Computing embeddings',
    },
    'speaker.compute_reference.4': {
        'ja': '{name}: 参照音声が短すぎます。0.5 秒以上の音声を使ってください。',
        'en': '{name}: the reference audio is too short. Use audio of at least 0.5 seconds.',
    },
    'speaker.extract_videos.1': {
        'ja': '特徴量を計算したキャラクターがいません。工程 1 を先に実行してください。',
        'en': 'No character has computed features. Run step 1 first.',
    },
    'speaker.extract_videos.2': {
        'ja': '{name}: 音声分離が済んでいません',
        'en': '{name}: separation is not done',
    },
    'speaker.extract_videos.3': {
        'ja': '[{name}] 特徴量がないので抽出しないキャラクター: {join}',
        'en': '[{name}] Characters skipped because they have no features: {join}',
    },
    'speaker.extract_videos.4': {
        'ja': '話者分離モデルを読み込んでいます: {diarization_model}',
        'en': 'Loading diarization model: {diarization_model}',
    },
    'speaker.extract_videos.5': {
        'ja': '[{name}] 話者分離をしています',
        'en': '[{name}] Running diarization',
    },
    'speaker.extract_videos.6': {
        'ja': '類似度の計算 {name}',
        'en': 'Computing similarity {name}',
    },
    'speaker.extract_videos.7': {
        'ja': '話者埋め込みモデルを読み込んでいます: {embedding_model}',
        'en': 'Loading speaker embedding model: {embedding_model}',
    },
    'speaker.extract_videos.8': {
        'ja': '[{name}] {name2}: 発話 {n} 件から {n2} 区間を切り出しました',
        'en': '[{name}] {name2}: cut {n2} segments from {n} utterances',
    },
    'speaker.extract_videos.9': {
        'ja': '。話者分離のモデルが出した文章を {n_text} 区間に入れました',
        'en': '. Filled {n_text} segments with text from the diarization model',
    },
    'speaker.load_reference.1': {
        'ja': '{name} の参照音声の特徴量がありません。工程 1 を先に実行してください。',
        'en': 'No reference features for {name}. Run step 1 first.',
    },
    'speaker.load_reference.2': {
        'ja': '{name} の参照音声の特徴量と現在の埋め込みモデルが一致しません。工程 1 をやり直してください。',
        'en': "The reference features for {name} don't match the current embedding model. Run step 1 again.",
    },
    'speaker.module.1': {
        'ja': 'Community-1 内蔵の WeSpeaker ResNet34。話者分離と同じ特徴量',
        'en': 'WeSpeaker ResNet34 built into Community-1. Same features as diarization',
    },
    'speaker.module.2': {
        'ja': 'WeSpeaker ResNet34 LM。トークン不要',
        'en': 'WeSpeaker ResNet34 LM. No token needed',
    },
    'speaker.module.3': {
        'ja': 'ECAPA-TDNN。speechbrain の追加インストールが必要',
        'en': 'ECAPA-TDNN. Requires installing speechbrain',
    },
    'speaker.module.4': {
        'ja': 'ほかのキャラクターと重なる部分を除外',
        'en': 'Removed part overlapping another character',
    },
    'speaker.module.5': {
        'ja': 'pyannote community-1 速く、発話の境界が細かい',
        'en': 'pyannote community-1. Fast, with fine-grained utterance boundaries',
    },
    'speaker.module.6': {
        'ja': 'MOSS-Transcribe-Diarize 台詞ごとにまとまる。話者分離と文字起こしを同時に行うので、短い発話の取りこぼしが少ない',
        'en': 'MOSS-Transcribe-Diarize. Groups by line, and diarizes and transcribes together, so short utterances are rarely missed',
    },
    # ---- tabs
    'tabs.ExportTab.1': {
        'ja': '6. 書き出し',
        'en': '6. Export',
    },
    'tabs.ExportTab.2': {
        'ja': 'キャラクター',
        'en': 'Character',
    },
    'tabs.ExportTab.3': {
        'ja': '既定のキャプション',
        'en': 'Default caption',
    },
    'tabs.ExportTab.5': {
        'ja': '既定の Voice キャプション',
        'en': 'Default voice caption',
    },
    'tabs.ExportTab.6': {
        'ja': '既定の Style キャプション',
        'en': 'Default style caption',
    },
    'tabs.ExportTab.4': {
        'ja': '書き出し対象',
        'en': 'To export',
    },
    'tabs.ExportTab.__init__.1': {
        'ja': '出力フォルダ',
        'en': 'Output folder',
    },
    'tabs.ExportTab.__init__.10': {
        'ja': 'フェード',
        'en': 'Fade',
    },
    'tabs.ExportTab.__init__.11': {
        'ja': 'クリップの両端にかける短いフェードです。プチノイズを防ぎます。',
        'en': 'A short fade at both ends of each clip to prevent clicks.',
    },
    'tabs.ExportTab.__init__.12': {
        'ja': '最短の長さ',
        'en': 'Minimum length',
    },
    'tabs.ExportTab.__init__.13': {
        'ja': '最大の長さ',
        'en': 'Maximum length',
    },
    'tabs.ExportTab.__init__.14': {
        'ja': 'メタデータ',
        'en': 'Metadata',
    },
    'tabs.ExportTab.__init__.15': {
        'ja': '書き出し形式',
        'en': 'Export format',
    },
    'tabs.ExportTab.__init__.16': {
        'ja': 'ファイル名の接頭辞',
        'en': 'File name prefix',
    },
    'tabs.ExportTab.__init__.17': {
        'ja': 'キャラクターごとにフォルダを分ける',
        'en': 'Separate folder per character',
    },
    'tabs.ExportTab.__init__.18': {
        'ja': '出力フォルダの中に speaker の名前のフォルダを作り、キャラクターごとに書き出します。書き出すのが 1 人でもフォルダを作ります。分けなければ 1 つのデータセットにまとめ、speaker の列でキャラクターを区別します。',
        'en': 'Creates a folder named after each speaker in the output folder and exports each character there, even when exporting only one. If unchecked, everything goes into one dataset and the speaker column tells characters apart.',
    },
    'tabs.ExportTab.__init__.19': {
        'ja': '書き出す',
        'en': 'Export',
    },
    'tabs.ExportTab.__init__.2': {
        'ja': '変更...',
        'en': 'Change...',
    },
    'tabs.ExportTab.__init__.3': {
        'ja': 'キャラクター',
        'en': 'Characters',
    },
    'tabs.ExportTab.__init__.4': {
        'ja': '音声',
        'en': 'Audio',
    },
    'tabs.ExportTab.__init__.5': {
        'ja': 'サンプルレート',
        'en': 'Sample rate',
    },
    'tabs.ExportTab.__init__.6': {
        'ja': '音源',
        'en': 'Source',
    },
    'tabs.ExportTab.__init__.7': {
        'ja': '分離後の声',
        'en': 'Separated voice',
    },
    'tabs.ExportTab.__init__.8': {
        'ja': '元の音声',
        'en': 'Original audio',
    },
    'tabs.ExportTab.__init__.9': {
        'ja': 'ラウドネス',
        'en': 'Loudness',
    },
    'tabs.ExportTab._confirm_unextracted.1': {
        'ja': '{name}  {name2}  ({n} 件)',
        'en': '{name}  {name2}  ({n} clips)',
    },
    'tabs.ExportTab._confirm_unextracted.2': {
        'ja': '次の動画とキャラクターの組は話者抽出が済んでいません。',
        'en': 'Speaker extraction is not done for these video and character pairs.',
    },
    'tabs.ExportTab._confirm_unextracted.3': {
        'ja': '前回の話者抽出の結果の区間が、そのまま書き出されます:',
        'en': 'Segments from the previous extraction will be exported as they are:',
    },
    'tabs.ExportTab._confirm_unextracted.4': {
        'ja': '区間がないので書き出されません:',
        'en': 'Not exported because they have no segments:',
    },
    'tabs.ExportTab._confirm_unextracted.5': {
        'ja': 'このまま書き出しますか?',
        'en': 'Export anyway?',
    },
    'tabs.ExportTab._confirm_unextracted.6': {
        'ja': '話者抽出が済んでいない組',
        'en': 'Pairs without speaker extraction',
    },
    'tabs.ExportTab._fill_characters.1': {
        'ja': 'speaker が空欄ならキャラクター名を使います。',
        'en': 'If speaker is empty, the character name is used. ',
    },
    'tabs.ExportTab._fill_characters.2': {
        'ja': '既定のキャプションは、確認画面で区間ごとのキャプションが空のときに使います。',
        'en': "The default caption is used when a segment's caption in the review screen is empty.",
    },
    'tabs.ExportTab._fill_characters.4': {
        'ja': '既定の Voice キャプションは声の主の説明、既定の Style キャプションは話し方の説明です。どちらも、確認画面で区間ごとのキャプションが空のときに使います。',
        'en': "The default voice caption describes who is speaking, and the default style caption describes how it is spoken. Each is used when the segment's caption in the review screen is empty.",
    },
    'tabs.ExportTab._fill_characters.3': {
        'ja': '{n} 件 / {v:.1f} 分',
        'en': '{n} / {v:.1f} min',
    },
    'tabs.ExportTab._update_target_info.1': {
        'ja': '{description}\n書き出すファイル: {files}',
        'en': '{description}\nFiles: {files}',
    },
    'tabs.ExportTab._update_target_info.2': {
        'ja': '{label}では {rec} Hz を推奨します。',
        'en': '{rec} Hz is recommended for {label}.',
    },
    'tabs.ExportTab.choose_dir.1': {
        'ja': '出力フォルダ',
        'en': 'Output folder',
    },
    'tabs.ExportTab.on_shown.1': {
        'ja': ' / キャラクターごとのフォルダに分けます',
        'en': ' / one folder per character',
    },
    'tabs.ExportTab.on_shown.2': {
        'ja': ' / 1 つにまとめます',
        'en': ' / combined into one',
    },
    'tabs.ExportTab.on_shown.3': {
        'ja': '書き出し対象 {n} 人 {n2} 件 / 合計 {v:.1f} 分',
        'en': 'To export: {n} characters, {n2} clips / {v:.1f} min in total',
    },
    'tabs.ExportTab.on_shown.4': {
        'ja': '書き出すキャラクターが選ばれていません',
        'en': 'No characters are selected for export',
    },
    'tabs.ExportTab.on_shown.5': {
        'ja': ' / 文字起こしが空 {empty} 件',
        'en': ' / {empty} with empty transcripts',
    },
    'tabs.ExportTab.on_shown.6': {
        'ja': ' / 話者抽出が済んでいない動画とキャラクターの組 {n} 件',
        'en': ' / {n} video and character pairs without speaker extraction',
    },
    'tabs.ExportTab.run.1': {
        'ja': '書き出し',
        'en': 'Export',
    },
    'tabs.ExportTab.run.2': {
        'ja': '書き出すキャラクターを表でチェックしてください。',
        'en': 'Check the characters to export in the table.',
    },
    'tabs.ExportTab.run.done.1': {
        'ja': '書き出し完了',
        'en': 'Export finished',
    },
    'tabs.ExportTab.run.done.2': {
        'ja': '{res} 件 / {v:.1f} 分を書き出しました。\n{res2}\nメタデータ: {v2}',
        'en': 'Exported {res} clips / {v:.1f} min.\n{res2}\nMetadata: {v2}',
    },
    'tabs.ExportTab.run.done.3': {
        'ja': '\n\n文字起こしが空のクリップが {res} 件あります。',
        'en': '\n\n{res} clips have empty transcripts.',
    },
    'tabs.ExportTab.run.none': {
        'ja': 'なし',
        'en': 'none',
    },
    'tabs.ExtractTab.1': {
        'ja': '3. 話者抽出',
        'en': '3. Speaker extraction',
    },
    'tabs.ExtractTab.__init__.1': {
        'ja': '抽出するキャラクター',
        'en': 'Characters to extract',
    },
    'tabs.ExtractTab.__init__.10': {
        'ja': '判定',
        'en': 'Detection',
    },
    'tabs.ExtractTab.__init__.11': {
        'ja': 'キャラクター',
        'en': 'Character',
    },
    'tabs.ExtractTab.__init__.12': {
        'ja': 'しきい値を設定するキャラクターを選びます。右のヒストグラムも、このキャラクターの類似度の分布になります。',
        'en': "Choose the character whose threshold to set. The histogram on the right also shows this character's similarity distribution.",
    },
    'tabs.ExtractTab.__init__.13': {
        'ja': '類似度のしきい値',
        'en': 'Similarity threshold',
    },
    'tabs.ExtractTab.__init__.14': {
        'ja': '選んだキャラクターの類似度がこれ以上の発話を、そのキャラクターの声として扱います。キャラクターごとに設定でき、右のヒストグラムの赤線と連動します。',
        'en': "Utterances whose similarity to the selected character is at least this are treated as that character's voice. Set per character; linked to the red line on the histogram.",
    },
    'tabs.ExtractTab.__init__.15': {
        'ja': '隣接発話の延長幅',
        'en': 'Neighbor margin',
    },
    'tabs.ExtractTab.__init__.16': {
        'ja': '対象と判定した発話のすぐ隣にある発話は、しきい値からこの値を引いた類似度でも対象に含めます。話者分離が同じ人の発話の途中で話者を切り替えてしまったときの取りこぼしを防ぎます。ほかのキャラクターの類似度がこの水準を超えて、しかも高い発話は、そのキャラクターのものとみなして選びません。',
        'en': "Utterances right next to a detected utterance are included even if their similarity is lower than the threshold by up to this value. This prevents misses when diarization switches speakers mid-speech. Utterances whose similarity to another character is above this level and higher are treated as that character's and not selected.",
    },
    'tabs.ExtractTab.__init__.17': {
        'ja': '区間単位の重み',
        'en': 'Segment weight',
    },
    'tabs.ExtractTab.__init__.18': {
        'ja': '1 なら発話そのものの類似度だけで判定します。下げるほど、話者分離が同じ人とした発話全体の類似度を加味します。話者分離が同じ人を複数の話者に分けると、加味した分だけ類似度が下がるので、通常は 1 を勧めます。',
        'en': "At 1, only the utterance's own similarity is used. Lower values mix in the similarity of all utterances diarization assigned to the same speaker. If diarization splits one person into several speakers, that mixing lowers the similarity, so 1 is usually recommended.",
    },
    'tabs.ExtractTab.__init__.19': {
        'ja': '判定する最短の発話',
        'en': 'Minimum utterance to judge',
    },
    'tabs.ExtractTab.__init__.2': {
        'ja': 'チェックしたキャラクターの区間を作ります。外したキャラクターの抽出済みの区間はそのまま残し、重ならないように避けます。',
        'en': 'Creates segments for the checked characters. Existing segments of unchecked characters are kept, and new segments avoid them.',
    },
    'tabs.ExtractTab.__init__.20': {
        'ja': '話者分離モデル',
        'en': 'Diarization model',
    },
    'tabs.ExtractTab.__init__.21': {
        'ja': 'pyannote は発話の切れ目ごとに細かく分けます。MOSS-Transcribe-Diarize は台詞の単位で分け、話者分離のついでに文字起こしもするので時間がかかります。変えると、次の抽出で話者分離からやり直します。',
        'en': 'pyannote splits finely at every pause. MOSS-Transcribe-Diarize splits by line and also transcribes, so it takes longer. Changing this redoes diarization at the next extraction.',
    },
    'tabs.ExtractTab.__init__.22': {
        'ja': '区間の組み立て',
        'en': 'Segment building',
    },
    'tabs.ExtractTab.__init__.23': {
        'ja': '結合する無音の長さ',
        'en': 'Merge gap',
    },
    'tabs.ExtractTab.__init__.24': {
        'ja': '同じ声の発話の間がこれ以下なら 1 つの区間にまとめます。',
        'en': 'Utterances of the same voice separated by at most this much are merged into one segment.',
    },
    'tabs.ExtractTab.__init__.25': {
        'ja': '最短の長さ',
        'en': 'Minimum length',
    },
    'tabs.ExtractTab.__init__.26': {
        'ja': '最大の長さ',
        'en': 'Maximum length',
    },
    'tabs.ExtractTab.__init__.27': {
        'ja': '超える区間は、息継ぎの位置で分割します。',
        'en': 'Longer segments are split at breaths.',
    },
    'tabs.ExtractTab.__init__.28': {
        'ja': '開始の余白',
        'en': 'Start padding',
    },
    'tabs.ExtractTab.__init__.29': {
        'ja': '終了の余白',
        'en': 'End padding',
    },
    'tabs.ExtractTab.__init__.3': {
        'ja': '類似度',
        'en': 'Similarity',
    },
    'tabs.ExtractTab.__init__.30': {
        'ja': '分割に使う無音の長さ',
        'en': 'Silence used for splitting',
    },
    'tabs.ExtractTab.__init__.4': {
        'ja': '発話の秒数',
        'en': 'Seconds of speech',
    },
    'tabs.ExtractTab.__init__.5': {
        'ja': '区間だけ作り直す',
        'en': 'Rebuild segments only',
    },
    'tabs.ExtractTab.__init__.6': {
        'ja': '保存済みの話者分離の結果と発話の埋め込みから、現在のしきい値と結合の設定で、チェックしたキャラクターの区間を組み直します。',
        'en': "Rebuilds the checked characters' segments from the saved diarization and utterance embeddings, using the current threshold and merge settings.",
    },
    'tabs.ExtractTab.__init__.7': {
        'ja': 'チェックがなければ、チェックしたキャラクターのうち、話者抽出が完了していない動画とキャラクターの組だけを抽出します。チェックすると、完了した組も抽出し直します。確認画面での編集は失われます。',
        'en': "If unchecked, only extracts video and character pairs among the checked characters whose extraction isn't done. If checked, done pairs are extracted again. Edits in the review screen will be lost.",
    },
    'tabs.ExtractTab.__init__.8': {
        'ja': '選択した動画で抽出',
        'en': 'Extract selected videos',
    },
    'tabs.ExtractTab.__init__.9': {
        'ja': 'すべて抽出',
        'en': 'Extract all',
    },
    'tabs.ExtractTab._checked_characters.1': {
        'ja': '話者抽出',
        'en': 'Speaker extraction',
    },
    'tabs.ExtractTab._checked_characters.2': {
        'ja': '抽出するキャラクターを選んでください。特徴量を計算していないキャラクターは選べないので、先に 1. 参照音声で計算してください。',
        'en': "Choose the characters to extract. Characters without computed features can't be chosen, so compute them first in 1. Reference audio.",
    },
    'tabs.ExtractTab._confirm_overwrite.1': {
        'ja': '上書きの確認',
        'en': 'Confirm overwrite',
    },
    'tabs.ExtractTab._confirm_overwrite.2': {
        'ja': '次の動画とキャラクターの区間は確認画面で編集済みです。作り直すと編集内容が失われます。続けますか?\n',
        'en': 'The segments of these videos and characters were edited in the review screen. Rebuilding will lose those edits. Continue?\n',
    },
    'tabs.ExtractTab._start_extract.done.2': {
        'ja': '区間を作り直し、{n} 区間になりました。範囲が変わった区間の文字起こしは空になっています。',
        'en': 'Rebuilt the segments: {n} segments now. Transcripts of segments whose range changed are empty.',
    },
    'tabs.ExtractTab._update_hist.1': {
        'ja': '{currentText} の類似度の分布',
        'en': 'Similarity distribution of {currentText}',
    },
    'tabs.ExtractTab.on_project_changed.1': {
        'ja': '特徴量が未計算',
        'en': 'features not computed',
    },
    'tabs.ExtractTab.rebuild.1': {
        'ja': '区間の作り直し',
        'en': 'Rebuild segments',
    },
    'tabs.ExtractTab.rebuild.2': {
        'ja': '次の動画は話者分離のモデルを変える前の結果なので作り直せません。「抽出」で話者分離からやり直してください。\n',
        'en': "These videos were diarized before the diarization model was changed, so they can't be rebuilt. Use Extract to redo them from diarization.\n",
    },
    'tabs.ExtractTab.run.1': {
        'ja': '話者抽出',
        'en': 'Speaker extraction',
    },
    'tabs.ExtractTab.run.2': {
        'ja': '音声分離が済んだ動画がありません。',
        'en': 'No videos have finished separation.',
    },
    'tabs.PrepareTab.1': {
        'ja': '2. 入力・音声分離',
        'en': '2. Input & separation',
    },
    'tabs.PrepareTab.2': {
        'ja': '動画',
        'en': 'Video',
    },
    'tabs.PrepareTab.3': {
        'ja': '長さ',
        'en': 'Length',
    },
    'tabs.PrepareTab.4': {
        'ja': '音声ストリーム',
        'en': 'Audio stream',
    },
    'tabs.PrepareTab.5': {
        'ja': 'チャンネル',
        'en': 'Channel',
    },
    'tabs.PrepareTab.6': {
        'ja': '処理範囲',
        'en': 'Ranges',
    },
    'tabs.PrepareTab.__init__.1': {
        'ja': '動画を追加...',
        'en': 'Add videos...',
    },
    'tabs.PrepareTab.__init__.10': {
        'ja': '分離モデルに渡す前に音量をそろえます。EBU R128 の積分ラウドネスで測ります。',
        'en': 'Evens out the volume before the separation model. Measured as EBU R128 integrated loudness.',
    },
    'tabs.PrepareTab.__init__.11': {
        'ja': 'プレビュー用の動画',
        'en': 'Preview video',
    },
    'tabs.PrepareTab.__init__.12': {
        'ja': '確認画面で表示する動画です。元の動画をそのまま使えばエンコードの時間はかかりません。放送の TS のような MPEG-2 やインターレースの動画は、元のままだと再生の開始が遅れ、音とずれやすく、縞模様も出るので、軽い mp4 を作ってそちらを使うことをおすすめします。作るときは NVENC が使えれば GPU でエンコードします。',
        'en': 'The video shown in the review screen. Using the original video needs no encoding time. MPEG-2 or interlaced videos such as broadcast TS start playing late, drift from the audio and show combing, so creating a lightweight mp4 is recommended. When creating it, the GPU is used for encoding if NVENC is available.',
    },
    'tabs.PrepareTab.__init__.13': {
        'ja': 'プレビューの高さ',
        'en': 'Preview height',
    },
    'tabs.PrepareTab.__init__.14': {
        'ja': '同時に wav 化する数',
        'en': 'Parallel wav conversions',
    },
    'tabs.PrepareTab.__init__.15': {
        'ja': ' 本',
        'en': ' videos',
    },
    'tabs.PrepareTab.__init__.16': {
        'ja': 'wav 化とプレビュー動画の作成を、この本数まで同時に進めます。音声分離は GPU を使い切るので 1 本ずつ行います。',
        'en': 'wav conversion and preview creation run for up to this many videos at once. Separation uses the whole GPU, so it runs one video at a time.',
    },
    'tabs.PrepareTab.__init__.17': {
        'ja': '音声分離',
        'en': 'Separation',
    },
    'tabs.PrepareTab.__init__.18': {
        'ja': '分離の方式',
        'en': 'Separation method',
    },
    'tabs.PrepareTab.__init__.19': {
        'ja': '声の分離モデルは音楽の中の歌声を分けるために学習していて、効果音が声に残ることがあります。BandIt v2 は映画やドラマの音声を台詞、音楽、効果音に分けるモデルで、効果音を除けます。初回は BandIt v2 の重み約 450MB を取得します。重みのライセンスは CC BY-SA 4.0 です。',
        'en': 'Vocal separation models are trained to isolate singing from music, so sound effects can remain in the voice. BandIt v2 splits film and TV audio into dialogue, music and effects, so it can remove effects. The first run downloads about 450 MB of BandIt v2 weights, licensed under CC BY-SA 4.0.',
    },
    'tabs.PrepareTab.__init__.2': {
        'ja': '削除',
        'en': 'Delete',
    },
    'tabs.PrepareTab.__init__.20': {
        'ja': '声の分離モデル',
        'en': 'Vocal separation model',
    },
    'tabs.PrepareTab.__init__.21': {
        'ja': 'audio-separator --list_models で表示される Roformer 系のファイル名も入力できます。',
        'en': 'You can also enter a Roformer file name listed by audio-separator --list_models.',
    },
    'tabs.PrepareTab.__init__.22': {
        'ja': '残響除去',
        'en': 'De-reverb',
    },
    'tabs.PrepareTab.__init__.23': {
        'ja': 'ノイズ除去',
        'en': 'Denoise',
    },
    'tabs.PrepareTab.__init__.24': {
        'ja': 'バッチサイズ',
        'en': 'Batch size',
    },
    'tabs.PrepareTab.__init__.25': {
        'ja': '大きいほど VRAM を多く使います。16GB なら 4〜8 が目安です。',
        'en': 'Larger values use more VRAM. With 16 GB, 4-8 is a good guide.',
    },
    'tabs.PrepareTab.__init__.26': {
        'ja': 'オーバーラップ',
        'en': 'Overlap',
    },
    'tabs.PrepareTab.__init__.27': {
        'ja': '大きいほど継ぎ目の品質が上がりますが、処理時間がほぼ比例して増えます。',
        'en': 'Larger values improve the quality at the seams, but processing time grows almost proportionally.',
    },
    'tabs.PrepareTab.__init__.28': {
        'ja': 'autocast の半精度で高速化する',
        'en': 'Speed up with autocast half precision',
    },
    'tabs.PrepareTab.__init__.29': {
        'ja': '初回はモデルのダウンロードに時間がかかります。残響やノイズが多い素材では、残響除去やノイズ除去を追加すると声がきれいになりますが、そのぶん時間がかかります。',
        'en': 'The first run takes time to download the models. For material with a lot of reverb or noise, adding de-reverb or denoise gives cleaner voices but takes longer.',
    },
    'tabs.PrepareTab.__init__.3': {
        'ja': '分離結果を試聴',
        'en': 'Listen to separation',
    },
    'tabs.PrepareTab.__init__.4': {
        'ja': '処理対象範囲を手動指定',
        'en': 'Set processing ranges',
    },
    'tabs.PrepareTab.__init__.5': {
        'ja': 'チェックがなければ、wav 化や音声分離が完了していない動画と工程だけを処理します。',
        'en': "If unchecked, only videos and steps whose wav conversion or separation isn't done are processed.",
    },
    'tabs.PrepareTab.__init__.6': {
        'ja': '選択した動画を処理',
        'en': 'Process selected videos',
    },
    'tabs.PrepareTab.__init__.7': {
        'ja': 'すべて処理',
        'en': 'Process all',
    },
    'tabs.PrepareTab.__init__.8': {
        'ja': 'wav 化',
        'en': 'wav conversion',
    },
    'tabs.PrepareTab.__init__.9': {
        'ja': 'ラウドネス',
        'en': 'Loudness',
    },
    'tabs.PrepareTab._fill.1': {
        'ja': 'パス',
        'en': 'Path',
    },
    'tabs.PrepareTab._fill.2': {
        'ja': 'ステレオ',
        'en': 'Stereo',
    },
    'tabs.PrepareTab._fill.3': {
        'ja': '左 / 主音声',
        'en': 'Left / main audio',
    },
    'tabs.PrepareTab._fill.4': {
        'ja': '右 / 副音声',
        'en': 'Right / secondary audio',
    },
    'tabs.PrepareTab._fill.5': {
        'ja': '{n} 個 / {v:.1f} 分',
        'en': '{n} / {v:.1f} min',
    },
    'tabs.PrepareTab._fill.6': {
        'ja': '全体',
        'en': 'Whole',
    },
    'tabs.PrepareTab._show_menu.1': {
        'ja': '分離結果を試聴',
        'en': 'Listen to separation',
    },
    'tabs.PrepareTab._show_menu.2': {
        'ja': '処理対象範囲を手動指定',
        'en': 'Set processing ranges',
    },
    'tabs.PrepareTab._update_buttons.1': {
        'ja': '動画を 1 本だけ選んでください',
        'en': 'Select exactly one video',
    },
    'tabs.PrepareTab._update_buttons.2': {
        'ja': '音声分離が済んでいません',
        'en': 'Separation is not done',
    },
    'tabs.PrepareTab._update_buttons.3': {
        'ja': '音声分離と話者抽出の対象にする時間の範囲を、動画を見ながら指定します',
        'en': 'Set the time ranges for separation and speaker extraction while watching the video',
    },
    'tabs.PrepareTab.add.1': {
        'ja': '動画を選択',
        'en': 'Choose videos',
    },
    'tabs.PrepareTab.add_files.1': {
        'ja': '{name}: 音声がありません',
        'en': '{name}: no audio',
    },
    'tabs.PrepareTab.add_files.2': {
        'ja': '{name}: すでに追加されています',
        'en': '{name}: already added',
    },
    'tabs.PrepareTab.add_files.3': {
        'ja': '追加できないファイル',
        'en': 'Files that could not be added',
    },
    'tabs.PrepareTab.edit_ranges.1': {
        'ja': '動画を 1 本だけ選んでください',
        'en': 'Select exactly one video',
    },
    'tabs.PrepareTab.edit_ranges.2': {
        'ja': '処理対象の範囲を変えました。「選択した動画を処理」で音声分離からやり直してください。',
        'en': 'Changed the processing ranges. Use "Process selected videos" to redo it from separation.',
    },
    'tabs.PrepareTab.edit_ranges.3': {
        'ja': '新しい範囲の外にある {excluded} 個の区間を採用から外しました。',
        'en': ' Excluded {excluded} segments outside the new ranges.',
    },
    'tabs.PrepareTab.preview.1': {
        'ja': '音声分離が済んだ動画を 1 本だけ選んでください',
        'en': 'Select exactly one video whose separation is done',
    },
    'tabs.PrepareTab.remove.1': {
        'ja': '削除',
        'en': 'Delete',
    },
    'tabs.PrepareTab.remove.2': {
        'ja': '{n} 本の動画をプロジェクトから外します。切り抜き結果も消えます。',
        'en': 'This removes {n} videos from the project. Their segments are deleted too.',
    },
    'tabs.PrepareTab.run.1': {
        'ja': 'やり直しの確認',
        'en': 'Confirm redo',
    },
    'tabs.PrepareTab.run.2': {
        'ja': '音声分離をやり直すと、話者抽出と文字起こしもやり直しが必要になります。次の動画は確認画面で編集済みです。続けますか?\n',
        'en': 'Redoing separation means speaker extraction and transcription must be redone too. These videos were edited in the review screen. Continue?\n',
    },
    'tabs.ReferenceTab.1': {
        'ja': '1. 参照音声',
        'en': '1. Reference audio',
    },
    'tabs.ReferenceTab.2': {
        'ja': 'キャラクター',
        'en': 'Character',
    },
    'tabs.ReferenceTab.3': {
        'ja': '参照音声',
        'en': 'References',
    },
    'tabs.ReferenceTab.4': {
        'ja': '特徴量',
        'en': 'Features',
    },
    'tabs.ReferenceTab.__init__.1': {
        'ja': 'キャラクター',
        'en': 'Characters',
    },
    'tabs.ReferenceTab.__init__.10': {
        'ja': '試聴',
        'en': 'Listen',
    },
    'tabs.ReferenceTab.__init__.11': {
        'ja': '選んだ参照音声を、波形を見ながら再生します',
        'en': 'Play the selected reference audio while viewing its waveform',
    },
    'tabs.ReferenceTab.__init__.12': {
        'ja': '選んだキャラクターの特徴量を計算',
        'en': 'Compute features for the selected character',
    },
    'tabs.ReferenceTab.__init__.13': {
        'ja': 'すべてのキャラクターで計算',
        'en': 'Compute for all characters',
    },
    'tabs.ReferenceTab.__init__.14': {
        'ja': '埋め込みモデル',
        'en': 'Embedding model',
    },
    'tabs.ReferenceTab.__init__.15': {
        'ja': 'モデル',
        'en': 'Model',
    },
    'tabs.ReferenceTab.__init__.16': {
        'ja': '変更したら、すべてのキャラクターの特徴量の計算と 3. 話者抽出をやり直してください。',
        'en': 'After changing this, recompute the features of every character and redo 3. Speaker extraction.',
    },
    'tabs.ReferenceTab.__init__.2': {
        'ja': '追加',
        'en': 'Add',
    },
    'tabs.ReferenceTab.__init__.3': {
        'ja': '削除',
        'en': 'Delete',
    },
    'tabs.ReferenceTab.__init__.4': {
        'ja': '参照音声',
        'en': 'Reference audio',
    },
    'tabs.ReferenceTab.__init__.5': {
        'ja': '名前',
        'en': 'Name',
    },
    'tabs.ReferenceTab.__init__.6': {
        'ja': 'ファイル',
        'en': 'File',
    },
    'tabs.ReferenceTab.__init__.7': {
        'ja': '分離してから使う',
        'en': 'Separate first',
    },
    'tabs.ReferenceTab.__init__.8': {
        'ja': '代表との類似度',
        'en': 'Similarity to centroid',
    },
    'tabs.ReferenceTab.__init__.9': {
        'ja': '追加...',
        'en': 'Add...',
    },
    'tabs.ReferenceTab._fill.1': {
        'ja': '{n} 件',
        'en': '{n}',
    },
    'tabs.ReferenceTab._fill.2': {
        'ja': '計算済み',
        'en': 'Computed',
    },
    'tabs.ReferenceTab._fill.3': {
        'ja': '未計算',
        'en': 'Not computed',
    },
    'tabs.ReferenceTab._fill_refs.1': {
        'ja': '{name} の参照音声',
        'en': 'Reference audio of {name}',
    },
    'tabs.ReferenceTab._fill_refs.2': {
        'ja': '参照音声',
        'en': 'Reference audio',
    },
    'tabs.ReferenceTab._fill_refs.3': {
        'ja': '{name} の特徴量は計算済みです。',
        'en': 'The features of {name} are computed.',
    },
    'tabs.ReferenceTab._fill_refs.4': {
        'ja': '{name} の特徴量はまだ計算されていません。',
        'en': 'The features of {name} are not computed yet.',
    },
    'tabs.ReferenceTab._fill_refs.5': {
        'ja': 'キャラクターを追加してください。',
        'en': 'Add a character.',
    },
    'tabs.ReferenceTab._on_char_changed.1': {
        'ja': '{name} の参照音声',
        'en': 'Reference audio of {name}',
    },
    'tabs.ReferenceTab.add.1': {
        'ja': '{name} の参照音声を選択',
        'en': 'Choose reference audio for {name}',
    },
    'tabs.ReferenceTab.preview.1': {
        'ja': '参照音声を 1 つだけ選んでください',
        'en': 'Select exactly one reference audio',
    },
    'tabs.ReferenceTab.preview.2': {
        'ja': '試聴',
        'en': 'Listen',
    },
    'tabs.ReferenceTab.preview.3': {
        'ja': 'ファイルが見つかりません:\n{path}',
        'en': 'File not found:\n{path}',
    },
    'tabs.ReferenceTab.preview.4': {
        'ja': '参照音声を読み込めませんでした:\n{e}',
        'en': 'Could not load the reference audio:\n{e}',
    },
    'tabs.ReferenceTab.remove_character.1': {
        'ja': 'キャラクターの削除',
        'en': 'Delete character',
    },
    'tabs.ReferenceTab.remove_character.2': {
        'ja': '{name} と、その参照音声 {n} 件の登録を外します。',
        'en': 'This removes {name} and its {n} reference audio files from the project. ',
    },
    'tabs.ReferenceTab.remove_character.3': {
        'ja': '{n} 本の動画にある {name} の区間も消えます。',
        'en': 'The segments of {name} in {n} videos will also be deleted. ',
    },
    'tabs.ReferenceTab.remove_character.4': {
        'ja': '音声ファイルそのものは消しません。',
        'en': 'The audio files themselves are not deleted.',
    },
    'tabs.ReferenceTab.run.1': {
        'ja': '特徴量の計算',
        'en': 'Compute features',
    },
    'tabs.ReferenceTab.run.2': {
        'ja': '参照音声が登録されていないキャラクターがあります:\n',
        'en': 'Some characters have no reference audio:\n',
    },
    'tabs.ReferenceTab.run.3': {
        'ja': '参照音声の特徴量',
        'en': 'Reference features',
    },
    'tabs.ReferenceTab.run.done.1': {
        'ja': '{name} の特徴量を計算しました。',
        'en': 'Computed the features of {name}.',
    },
    'tabs.ReferenceTab.run.done.2': {
        'ja': ' 代表との類似度が低い参照があります: {join}。別人の声や雑音が混ざっていないか確認してください。',
        'en': " Some references have low similarity to the centroid: {join}. Check that they don't contain another person's voice or noise.",
    },
    'tabs.TranscribeTab.1': {
        'ja': '4. 文字起こし',
        'en': '4. Transcription',
    },
    'tabs.TranscribeTab.__init__.1': {
        'ja': '文字起こしするキャラクター',
        'en': 'Characters to transcribe',
    },
    'tabs.TranscribeTab.__init__.10': {
        'ja': 'モデル',
        'en': 'Model',
    },
    'tabs.TranscribeTab.__init__.11': {
        'ja': 'Hugging Face の Whisper 系モデル名かフォルダを指定します。CTranslate2 形式でなければ初回に変換します。MOSS-Transcribe-Diarize は Transformers で動かし、出力の話者ラベルは取り除きます。',
        'en': 'A Whisper model name on Hugging Face or a folder. Models not in CTranslate2 format are converted on first use. MOSS-Transcribe-Diarize runs with Transformers, and its speaker labels are removed from the output.',
    },
    'tabs.TranscribeTab.__init__.12': {
        'ja': '句読点',
        'en': 'Punctuation',
    },
    'tabs.TranscribeTab.__init__.13': {
        'ja': '文字起こしの後に、kotoba-whisper v2.2 と同じ句読点モデルで句読点を付けます。',
        'en': 'After transcription, adds punctuation with the same punctuation model as kotoba-whisper v2.2.',
    },
    'tabs.TranscribeTab.__init__.14': {
        'ja': 'ビームサイズ',
        'en': 'Beam size',
    },
    'tabs.TranscribeTab.__init__.15': {
        'ja': 'Whisper 系のモデルだけで使います。',
        'en': 'Used only with Whisper models.',
    },
    'tabs.TranscribeTab.__init__.16': {
        'ja': '初期プロンプト',
        'en': 'Initial prompt',
    },
    'tabs.TranscribeTab.__init__.17': {
        'ja': '例: こんにちは。今日はいい天気ですね。',
        'en': 'e.g. こんにちは。今日はいい天気ですね。',
    },
    'tabs.TranscribeTab.__init__.18': {
        'ja': '句読点付きの例文を入れると、句読点が付きやすくなります。キャラクター名などの固有名詞を入れるのも効果があります。Whisper 系のモデルだけで使います。',
        'en': 'A punctuated example sentence makes punctuation more likely. Proper nouns such as character names also help. Used only with Whisper models.',
    },
    'tabs.TranscribeTab.__init__.2': {
        'ja': 'チェックしたキャラクターの区間を文字起こしします。',
        'en': 'Transcribes the segments of the checked characters.',
    },
    'tabs.TranscribeTab.__init__.3': {
        'ja': '文字起こしが空の区間だけ',
        'en': 'Only segments with empty transcripts',
    },
    'tabs.TranscribeTab.__init__.4': {
        'ja': 'すべての区間をやり直す',
        'en': 'Redo all segments',
    },
    'tabs.TranscribeTab.__init__.5': {
        'ja': '除外した区間も含める',
        'en': 'Include excluded segments',
    },
    'tabs.TranscribeTab.__init__.6': {
        'ja': 'チェックがなければ、文字起こしが完了していない動画とキャラクターの組だけを処理します。チェックすると、完了した組も対象にします。どの区間を文字起こしするかは左の選択に従います。',
        'en': "If unchecked, only video and character pairs whose transcription isn't done are processed. If checked, done pairs are included. Which segments are transcribed follows the choice on the left.",
    },
    'tabs.TranscribeTab.__init__.7': {
        'ja': '選択した動画で実行',
        'en': 'Run on selected videos',
    },
    'tabs.TranscribeTab.__init__.8': {
        'ja': 'すべて実行',
        'en': 'Run all',
    },
    'tabs.TranscribeTab.__init__.9': {
        'ja': '設定',
        'en': 'Settings',
    },
    'tabs.TranscribeTab._start_transcribe.1': {
        'ja': '文字起こし',
        'en': 'Transcription',
    },
    'tabs.TranscribeTab.on_project_changed.1': {
        'ja': '話者抽出が未完了',
        'en': 'extraction not done',
    },
    'tabs.TranscribeTab.run.1': {
        'ja': '文字起こし',
        'en': 'Transcription',
    },
    'tabs.TranscribeTab.run.2': {
        'ja': '文字起こしするキャラクターを選んでください。話者抽出が済んでいないキャラクターは選べません。',
        'en': "Choose the characters to transcribe. Characters whose speaker extraction isn't done can't be chosen.",
    },
    'tabs.TranscribeTab.run.3': {
        'ja': '対象の区間がありません。',
        'en': 'There are no segments to transcribe.',
    },
    'tabs.VideoListMixin._fill_video_table.1': {
        'ja': '動画',
        'en': 'Video',
    },
    'tabs.VideoListMixin._fill_video_table.2': {
        'ja': '長さ',
        'en': 'Length',
    },
    'tabs._character_cell.1': {
        'ja': '{label}が済んだキャラクター: ',
        'en': 'Characters done ({label}): ',
    },
    'tabs._not_done_message.1': {
        'ja': '{step}が完了していない動画がありません。やり直すときは「{REDO_LABEL}」にチェックを入れてください。',
        'en': 'There are no videos with {step} left to do. To redo them, check "{REDO_LABEL}".',
    },
    'tabs._probe_labels.1': {
        'ja': '読み込めません: {e}',
        'en': 'Cannot read: {e}',
    },
    'tabs.module.1': {
        'ja': '動画・音声 (*.ts *.m2ts *.mts *.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv *.wav *.flac *.mp3 *.m4a *.aac);;すべて (*)',
        'en': 'Video and audio (*.ts *.m2ts *.mts *.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv *.wav *.flac *.mp3 *.m4a *.aac);;All files (*)',
    },
    'tabs.module.10': {
        'ja': '音声ストリームを調べています…',
        'en': 'Checking audio streams…',
    },
    'tabs.module.11': {
        'ja': '範囲外',
        'en': 'Out of range',
    },
    'tabs.module.2': {
        'ja': '音声・動画 (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.ts *.mp4 *.mkv);;すべて (*)',
        'en': 'Audio and video (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.ts *.mp4 *.mkv);;All files (*)',
    },
    'tabs.module.3': {
        'ja': 'wav化',
        'en': 'wav',
    },
    'tabs.module.4': {
        'ja': '分離',
        'en': 'Separated',
    },
    'tabs.module.5': {
        'ja': '話者分離',
        'en': 'Diarized',
    },
    'tabs.module.6': {
        'ja': '抽出',
        'en': 'Extracted',
    },
    'tabs.module.7': {
        'ja': '話者抽出',
        'en': 'Speaker extraction',
    },
    'tabs.module.8': {
        'ja': '文字起こし',
        'en': 'Transcribed',
    },
    'tabs.module.9': {
        'ja': '処理が完了した動画もやり直す',
        'en': 'Redo videos already processed',
    },
    'tabs.run_prepare.1': {
        'ja': 'wav 化と音声分離',
        'en': 'wav conversion and separation',
    },
    'tabs.run_prepare.apply.1': {
        'ja': '処理できなかった動画',
        'en': 'Videos that could not be processed',
    },
    # ---- transcribe
    'transcribe.module.1': {
        'ja': 'kotoba-whisper v2.2。日本語向けで高速。初回だけ変換に数分かかる',
        'en': 'kotoba-whisper v2.2. Fast, for Japanese. Converting takes a few minutes the first time',
    },
    'transcribe.module.2': {
        'ja': 'kotoba-whisper v2.0 の変換済み版。認識モデルは v2.2 と同じ',
        'en': 'Converted kotoba-whisper v2.0. Same recognition model as v2.2',
    },
    'transcribe.module.3': {
        'ja': 'Whisper large-v3 turbo。多言語の汎用モデル',
        'en': 'Whisper large-v3 turbo. General multilingual model',
    },
    'transcribe.module.4': {
        'ja': 'Whisper large-v3。最も重いが汎用的',
        'en': 'Whisper large-v3. Heaviest, general purpose',
    },
    'transcribe.module.5': {
        'ja': 'MOSS-Transcribe-Diarize。句読点も付く多言語モデル。kotoba より遅い',
        'en': 'MOSS-Transcribe-Diarize. Multilingual model that also adds punctuation. Slower than kotoba',
    },
    'transcribe.module.6': {
        'ja': '句読点がない部分に補う',
        'en': 'Add where punctuation is missing',
    },
    'transcribe.module.7': {
        'ja': '句読点が 1 つもない文だけに付ける。kotoba-whisper v2.2 と同じ',
        'en': 'Add only to sentences with no punctuation at all. Same as kotoba-whisper v2.2',
    },
    'transcribe.module.8': {
        'ja': '付けない',
        'en': "Don't add",
    },
    'transcribe.resolve_model.1': {
        'ja': '{name} を CTranslate2 形式に変換しています。初回だけ数分かかります。',
        'en': 'Converting {name} to CTranslate2 format. This takes a few minutes the first time.',
    },
    'transcribe.resolve_model.2': {
        'ja': '変換が終わりました: {cached}',
        'en': 'Conversion finished: {cached}',
    },
    'transcribe.transcribe_segments.1': {
        'ja': '文字起こしモデルを読み込んでいます: {asr_model}',
        'en': 'Loading transcription model: {asr_model}',
    },
    # ---- waveform
    'waveform.WaveformView.set_turns.1': {
        'ja': '{speaker}  類似度 {sim}',
        'en': '{speaker}  similarity {sim}',
    },
    # ---- waves
    'waves.WaveStore._start.task.1': {
        'ja': '波形の元になる音声がありません',
        'en': 'No audio to draw the waveform from',
    },
}

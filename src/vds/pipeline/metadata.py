"""書き出したクリップのメタデータを、学習ツールに合わせた形式で保存する。

2 段の構成になっている。

- MetadataFormat: 1 種類のメタデータファイルを書くクラス。@register で FORMATS に登録する。
- ExportTarget: 学習ツールなどの出力先。どの MetadataFormat を書くかをまとめたもの。
  register_target で TARGETS に登録する。書き出しタブのプルダウンには、登録した順に並ぶ。

どの出力先でも、既定の metadata.csv を合わせて書き出す。キャプションを使わない出力先では、caption の列を
除いた metadata.csv にする。出力先の形式が同じ名前のファイルを書くときは、出力先の形式を優先して既定の
metadata.csv は書かない。書く形式は target_formats で決める。

新しい学習ツールに対応するときは、必要なら MetadataFormat を足し、ExportTarget を登録する。

    @register
    class MyFormat(MetadataFormat):
        key = "my_format"              # 識別子。変えないこと
        label = "my_format.txt"
        description = "..."
        filenames = ["my_format.txt"]  # 書き出すファイル。使わないときに古いものを消すのに使う

        def write(self, out_dir, records):
            path = out_dir / "my_format.txt"
            ...
            return [path]

    register_target(ExportTarget(
        key="my_tool",                 # project.json に保存する識別子。変えないこと
        label="MyTool 向け",           # プルダウンに出す名前
        description="...",             # プルダウンの下に出す説明
        formats=["my_format"],
        uses_caption=False,            # キャプションを使うか。使わなければ入力欄を出さず、既定の metadata.csv にも書かない
        uses_style_caption=False,      # Style キャプションを使うか。使うなら確認画面に入力欄を出す
    ))
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from .. import i18n


@dataclass
class ClipRecord:
    """書き出した 1 クリップの情報。形式に依らない共通の中身。"""

    file_name: str  # 出力先フォルダからの相対パス。区切りは / 。例: wavs/clip_00001.wav
    text: str
    speaker: str
    caption: str
    duration: float
    sample_rate: int
    source: str  # 切り出し元の動画名
    start: float  # 切り出し元での開始時刻。単位は秒
    end: float
    similarity: float
    # 話し方の説明。Irodori-TTS v5 の Style キャプションに使う。caption は声の主の説明にあたる
    style_caption: str = ""

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem


class MetadataFormat:
    key = ""
    label = ""
    description = ""
    filenames: list[str] = []

    def write(self, out_dir: Path, records: list[ClipRecord]) -> list[Path]:
        """メタデータを書き出し、作ったファイルのパスを返す。"""
        raise NotImplementedError


@dataclass(frozen=True)
class ExportTarget:
    key: str
    label: str
    description: str
    formats: list[str]
    uses_caption: bool = True
    uses_style_caption: bool = False
    recommended_sample_rate: int | None = None


FORMATS: dict[str, MetadataFormat] = {}
TARGETS: dict[str, ExportTarget] = {}


def register(cls: type[MetadataFormat]) -> type[MetadataFormat]:
    inst = cls()
    if not inst.key or inst.key in FORMATS:
        raise ValueError(i18n.t("metadata.register.1", key=inst.key))
    FORMATS[inst.key] = inst
    return cls


def register_target(target: ExportTarget) -> ExportTarget:
    if not target.key or target.key in TARGETS:
        raise ValueError(i18n.t("metadata.register_target.1", key=target.key))
    TARGETS[target.key] = target
    return target


# どの出力先でも書き出す形式。キャプションを使う出力先と使わない出力先で分ける
DEFAULT_FORMAT = "dataset_csv"
DEFAULT_FORMAT_NO_CAPTION = "dataset_csv_no_caption"
DEFAULT_FORMATS = (DEFAULT_FORMAT, DEFAULT_FORMAT_NO_CAPTION)


def target_formats(target: ExportTarget) -> list[str]:
    """出力先で書き出す形式。既定の形式を先頭に加える。キャプションを使わない出力先では caption の列のないものにする。

    出力先の形式が既定の形式と同じ名前のファイルを書くときは、出力先の形式を優先して既定の形式は加えない。
    Hugging Face datasets の audiofolder 形式は、metadata.csv という名前と file_name の列が必要なため。
    """
    default = DEFAULT_FORMAT if target.uses_caption else DEFAULT_FORMAT_NO_CAPTION
    formats = list(target.formats)
    taken = {name for key in formats for name in FORMATS[key].filenames}
    if not set(DEFAULT_FORMATS) & set(formats) and not taken & set(FORMATS[default].filenames):
        formats.insert(0, default)
    return formats


def write_metadata(out_dir: Path, records: list[ClipRecord], keys: list[str]) -> list[Path]:
    """選んだ形式のメタデータを書き出す。

    wav は書き出すたびに入れ替わるので、選ばなかった形式の古いメタデータが残っていると中身が食い違う。
    そのため、選ばなかった形式のファイルは消す。
    """
    for key, fmt in FORMATS.items():
        if key not in keys:
            for name in fmt.filenames:
                (out_dir / name).unlink(missing_ok=True)
    paths = []
    for key in keys:
        fmt = FORMATS.get(key)
        if fmt is None:
            raise ValueError(i18n.t("metadata.write_metadata.1", key=key))
        paths += fmt.write(out_dir, records)
    return paths


# ---------------------------------------------------------------- 形式

@register
class DatasetCsv(MetadataFormat):
    key = DEFAULT_FORMAT
    label = "metadata.csv"
    filenames = ["metadata.csv"]
    description = ("metadata.DatasetCsv.1")
    with_caption = True

    def write(self, out_dir, records):
        path = out_dir / "metadata.csv"
        caption = ["caption"] if self.with_caption else []
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["audio_path", "text", "speaker_id"] + caption)
            for r in records:
                w.writerow([r.file_name, r.text, r.speaker] + ([r.caption] if caption else []))
        return [path]


@register
class DatasetCsvNoCaption(DatasetCsv):
    key = DEFAULT_FORMAT_NO_CAPTION
    description = "metadata.DatasetCsvNoCaption.1"
    with_caption = False


@register
class DatasetCsvV5(MetadataFormat):
    """Irodori-TTS v5 向けの metadata.csv。キャプションを Voice と Style の 2 列に分ける。

    v5 の prepare_manifest.py はキャプションに文字列のリストを求めるので、CSV でもリストとして
    読めるよう、どちらの列も JSON の配列で書く。例: ["落ち着いた女性の声"]。空なら [] にする。
    CSV は値を文字列として読むので、prepare_manifest.py に直接渡すときは json.loads で戻す必要がある。
    """

    key = "dataset_csv_v5"
    label = "metadata.csv"
    filenames = ["metadata.csv"]
    description = "metadata.DatasetCsvV5.1"

    def write(self, out_dir, records):
        path = out_dir / "metadata.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["audio_path", "text", "speaker_id", "voice_caption", "style_caption"])
            for r in records:
                w.writerow([r.file_name, r.text, r.speaker, _caption_list_json(r.caption),
                            _caption_list_json(r.style_caption)])
        return [path]


def _caption_list_json(caption: str) -> str:
    return json.dumps([caption] if caption else [], ensure_ascii=False)


@register
class AudioFolderCsv(MetadataFormat):
    key = "audiofolder_csv"
    label = "metadata.csv"
    filenames = ["metadata.csv"]
    description = ("metadata.AudioFolderCsv.1")

    def write(self, out_dir, records):
        path = out_dir / "metadata.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "text", "speaker", "caption"])
            for r in records:
                w.writerow([r.file_name, r.text, r.speaker, r.caption])
        return [path]


@register
class JsonLines(MetadataFormat):
    key = "jsonl"
    label = "metadata.jsonl"
    filenames = ["metadata.jsonl"]
    description = "metadata.JsonLines.1"

    def write(self, out_dir, records):
        path = out_dir / "metadata.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        return [path]


def _write_audio_parquet(out_dir: Path, records: list[ClipRecord], columns: dict, features: dict) -> Path:
    """音声を埋め込んだ Hugging Face datasets の train.parquet を書く。

    columns と features には text 以降の列を渡す。audio の列は先頭に加える。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    audio = [{"bytes": (out_dir / r.file_name).read_bytes(), "path": Path(r.file_name).name} for r in records]
    table = pa.table({
        "audio": pa.array(audio, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        **columns,
    })
    features = {"audio": {"_type": "Audio"}, **features}
    table = table.replace_schema_metadata({b"huggingface": json.dumps({"info": {"features": features}}).encode()})
    path = out_dir / "train.parquet"
    pq.write_table(table, path)
    return path


_STRING = {"dtype": "string", "_type": "Value"}
_FLOAT = {"dtype": "float64", "_type": "Value"}


@register
class HfParquet(MetadataFormat):
    """Irodori-TTS v4.1 までと同じ、caption を文字列 1 列で持つ形式。"""

    key = "hf_parquet"
    label = "train.parquet"
    filenames = ["train.parquet"]
    description = ("metadata.HfParquet.1")

    def write(self, out_dir, records):
        import pyarrow as pa

        columns = {
            "text": pa.array([r.text for r in records], type=pa.string()),
            "speaker": pa.array([r.speaker for r in records], type=pa.string()),
            "caption": pa.array([r.caption for r in records], type=pa.string()),
            "duration": pa.array([r.duration for r in records], type=pa.float64()),
        }
        features = {"text": _STRING, "speaker": _STRING, "caption": _STRING, "duration": _FLOAT}
        return [_write_audio_parquet(out_dir, records, columns, features)]


@register
class IrodoriV5Parquet(MetadataFormat):
    """Irodori-TTS v5 向け。キャプションを Voice と Style に分け、どちらも文字列のリストで持つ。

    v5 の prepare_manifest.py は、キャプションの列に文字列のリストか null を求める。
    文字列をそのまま入れると前処理が止まるので、空でなければ 1 要素のリストにし、空なら null にする。
    """

    key = "irodori_v5_parquet"
    label = "train.parquet"
    filenames = ["train.parquet"]
    description = "metadata.IrodoriV5Parquet.1"

    def write(self, out_dir, records):
        import pyarrow as pa

        def captions(values):
            return pa.array([[v] if v else None for v in values], type=pa.list_(pa.string()))

        columns = {
            "text": pa.array([r.text for r in records], type=pa.string()),
            "speaker": pa.array([r.speaker for r in records], type=pa.string()),
            "voice_caption": captions(r.caption for r in records),
            "style_caption": captions(r.style_caption for r in records),
            "duration": pa.array([r.duration for r in records], type=pa.float64()),
        }
        # datasets 4 では List と書くが、それより前の版でも読めるよう Sequence にする
        string_list = {"feature": _STRING, "_type": "Sequence"}
        features = {"text": _STRING, "speaker": _STRING, "voice_caption": string_list,
                    "style_caption": string_list, "duration": _FLOAT}
        return [_write_audio_parquet(out_dir, records, columns, features)]


@register
class LJSpeech(MetadataFormat):
    key = "ljspeech"
    label = "metadata_ljspeech.csv"
    filenames = ["metadata_ljspeech.csv"]
    description = "metadata.LJSpeech.1"

    def write(self, out_dir, records):
        path = out_dir / "metadata_ljspeech.csv"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in records:
                text = r.text.replace("|", " ")
                f.write(f"{r.stem}|{text}|{text}\n")
        return [path]


@register
class StyleBertVits2(MetadataFormat):
    key = "esd_list"
    label = "esd.list"
    filenames = ["esd.list"]
    description = "metadata.StyleBertVits2.1"

    def write(self, out_dir, records):
        path = out_dir / "esd.list"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(f"{Path(r.file_name).name}|{r.speaker.replace('|', ' ')}|JP|{r.text.replace('|', ' ')}\n")
        return [path]


# ---------------------------------------------------------------- 出力先

register_target(ExportTarget(
    key="irodori_v5_lora",
    label="metadata.module.9",
    description="metadata.module.10",
    formats=["dataset_csv_v5", "irodori_v5_parquet", "jsonl"],
    uses_style_caption=True,
    recommended_sample_rate=48000,
))
register_target(ExportTarget(
    key="irodori_lora",
    label="metadata.module.1",
    description=("metadata.module.2"),
    formats=["hf_parquet", "jsonl"],
    recommended_sample_rate=48000,
))
register_target(ExportTarget(
    key="hf_audiofolder",
    label="Hugging Face datasets",
    description=("metadata.module.3"),
    formats=["audiofolder_csv", "jsonl"],
))
register_target(ExportTarget(
    key="ljspeech",
    label="metadata.module.4",
    description="metadata.module.5",
    formats=["ljspeech"],
    uses_caption=False,
))
register_target(ExportTarget(
    key="style_bert_vits2",
    label="Style-Bert-VITS2",
    description="metadata.module.6",
    formats=["esd_list"],
    uses_caption=False,
))
register_target(ExportTarget(
    key="all",
    label="metadata.module.7",
    description=("metadata.module.8"),
    # Irodori-TTS v5 向けの形式は、v4.1 向けや audiofolder 形式と同じ名前のファイルに書くので含めない
    formats=[k for k in FORMATS if k not in DEFAULT_FORMATS and k not in ("dataset_csv_v5", "irodori_v5_parquet")],
))


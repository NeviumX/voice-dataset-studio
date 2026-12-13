import json

import numpy as np
import soundfile as sf

from vds.pipeline.metadata import (
    DEFAULT_FORMAT,
    FORMATS,
    TARGETS,
    ClipRecord,
    MetadataFormat,
    register,
    DEFAULT_FORMAT_NO_CAPTION,
    target_formats,
    write_metadata,
)
from vds.project import Project


def _records(out):
    (out / "wavs").mkdir(parents=True)
    recs = []
    for k, text in enumerate(["こんにちは。", "元気|ですか"], 1):
        name = f"wavs/clip_{k:05d}.wav"
        sf.write(out / name, np.zeros(4800, np.float32), 48000, subtype="PCM_16")
        recs.append(ClipRecord(file_name=name, text=text, speaker="fern", caption="", duration=0.1,
                               sample_rate=48000, source="a.ts", start=1.0, end=1.1, similarity=0.7))
    return recs


def test_all_formats_write(tmp_path):
    recs = _records(tmp_path)
    paths = write_metadata(tmp_path, recs, target_formats(TARGETS["all"]))
    names = {p.name for p in paths}
    assert names == {"metadata.csv", "metadata.jsonl", "train.parquet", "metadata_ljspeech.csv", "esd.list"}

    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8").splitlines()[0] == "file_name,text,speaker,caption"
    row = json.loads((tmp_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["file_name"] == "wavs/clip_00001.wav" and row["source"] == "a.ts"
    # | 区切りの形式では本文の | を空白に置き換える
    assert (tmp_path / "metadata_ljspeech.csv").read_text(encoding="utf-8").splitlines()[1] == "clip_00002|元気 ですか|元気 ですか"
    assert (tmp_path / "esd.list").read_text(encoding="utf-8").splitlines()[0] == "clip_00001.wav|fern|JP|こんにちは。"

    import pyarrow.parquet as pq

    t = pq.read_table(tmp_path / "train.parquet")
    assert t.column_names == ["audio", "text", "speaker", "caption", "duration"]
    meta = json.loads(t.schema.metadata[b"huggingface"])
    assert meta["info"]["features"]["audio"]["_type"] == "Audio"
    assert t.column("audio")[0].as_py()["bytes"][:4] == b"RIFF"


def test_default_csv_columns(tmp_path):
    import csv

    recs = _records(tmp_path)
    recs[0].caption = "落ち着いた声"
    write_metadata(tmp_path, recs, [DEFAULT_FORMAT])
    with open(tmp_path / "metadata.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["audio_path", "text", "speaker_id", "caption"]
    assert rows[1] == ["wavs/clip_00001.wav", "こんにちは。", "fern", "落ち着いた声"]
    assert rows[2] == ["wavs/clip_00002.wav", "元気|ですか", "fern", ""]
    assert (tmp_path / rows[1][0]).exists()  # metadata.csv から見た相対パス


def test_default_csv_without_caption(tmp_path):
    import csv

    recs = _records(tmp_path)
    recs[0].caption = "使わない"
    write_metadata(tmp_path, recs, [DEFAULT_FORMAT_NO_CAPTION])
    with open(tmp_path / "metadata.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["audio_path", "text", "speaker_id"]
    assert rows[1] == ["wavs/clip_00001.wav", "こんにちは。", "fern"]


def test_default_csv_is_added_to_every_target_without_its_own_csv():
    assert target_formats(TARGETS["irodori_lora"]) == [DEFAULT_FORMAT] + TARGETS["irodori_lora"].formats
    # キャプションを使わない出力先では、caption の列のない CSV にする
    for key in ("ljspeech", "style_bert_vits2"):
        t = TARGETS[key]
        assert not t.uses_caption
        assert target_formats(t) == [DEFAULT_FORMAT_NO_CAPTION] + t.formats
    # audiofolder 形式は metadata.csv の名前と file_name の列が必要なので、そちらを優先する
    for key in ("hf_audiofolder", "all"):
        formats = target_formats(TARGETS[key])
        assert not {DEFAULT_FORMAT, DEFAULT_FORMAT_NO_CAPTION} & set(formats) and "audiofolder_csv" in formats


def test_register_new_format(tmp_path):
    @register
    class Tsv(MetadataFormat):
        key = "test_tsv"
        label = "list.tsv"
        filenames = ["list.tsv"]

        def write(self, out_dir, records):
            path = out_dir / "list.tsv"
            path.write_text("".join(f"{r.file_name}\t{r.text}\n" for r in records), encoding="utf-8")
            return [path]

    try:
        recs = _records(tmp_path)
        assert [p.name for p in write_metadata(tmp_path, recs, ["test_tsv"])] == ["list.tsv"]
    finally:
        FORMATS.pop("test_tsv")


def test_old_format_settings_are_migrated_to_target(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    cases = [
        ({"export_parquet": True}, "irodori_lora"),
        ({"export_parquet": False}, "hf_audiofolder"),
        ({"export_formats": ["audiofolder_csv", "hf_parquet"]}, "irodori_lora"),
        ({"export_formats": ["esd_list"]}, "hf_audiofolder"),
        ({"export_target": "ljspeech"}, "ljspeech"),
        ({}, "irodori_lora"),
    ]
    for raw, want in cases:
        (root / "project.json").write_text(json.dumps({"settings": raw}), encoding="utf-8")
        assert Project.load(root).settings.export_target == want, raw


def test_targets_reference_registered_formats():
    from vds.pipeline.metadata import TARGETS

    assert list(TARGETS)[:2] == ["irodori_v5_lora", "irodori_lora"]
    assert TARGETS["irodori_lora"].formats == ["hf_parquet", "jsonl"]
    assert TARGETS["irodori_v5_lora"].formats == ["dataset_csv_v5", "irodori_v5_parquet", "jsonl"]
    # Style キャプションを使うのは v5 向けだけ
    assert [k for k, t in TARGETS.items() if t.uses_style_caption] == ["irodori_v5_lora"]
    # すべての形式では、train.parquet を v4.1 向けの形式で書く
    assert not {"dataset_csv_v5", "irodori_v5_parquet"} & set(TARGETS["all"].formats)
    for t in TARGETS.values():
        assert t.formats and all(k in FORMATS for k in t.formats), t.key


def test_unselected_formats_are_removed(tmp_path):
    recs = _records(tmp_path)
    write_metadata(tmp_path, recs, ["jsonl", "esd_list"])
    write_metadata(tmp_path, recs, ["esd_list"])
    assert not (tmp_path / "metadata.jsonl").exists()
    assert (tmp_path / "esd.list").exists()


def test_separation_mode_default_and_migration(tmp_path):
    root = tmp_path / "sep"
    assert Project.create(root).settings.separation_mode == "vocals_dialogue"
    # 分離の方式を選べるようになる前のプロジェクトは、声の分離モデルだけのまま
    (root / "project.json").write_text(json.dumps({"settings": {"separation_model": "x.ckpt"}}), encoding="utf-8")
    assert Project.load(root).settings.separation_mode == "vocals"
    (root / "project.json").write_text(json.dumps({"settings": {"separation_mode": "dialogue"}}), encoding="utf-8")
    assert Project.load(root).settings.separation_mode == "dialogue"


def test_irodori_v5_parquet_splits_captions_into_lists(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    recs = _records(tmp_path)
    recs[0].caption, recs[0].style_caption = "落ち着いた女性の声", "ささやくように"
    names = [p.name for p in write_metadata(tmp_path, recs, target_formats(TARGETS["irodori_v5_lora"]))]
    assert names == ["metadata.csv", "train.parquet", "metadata.jsonl"]
    t = pq.read_table(tmp_path / "train.parquet")
    assert t.column_names == ["audio", "text", "speaker", "voice_caption", "style_caption", "duration"]
    # v5 の prepare_manifest.py は文字列のリストか null を求める。空のキャプションは null にする
    assert t.schema.field("voice_caption").type == pa.list_(pa.string())
    assert t.column("voice_caption").to_pylist() == [["落ち着いた女性の声"], None]
    assert t.column("style_caption").to_pylist() == [["ささやくように"], None]
    meta = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
    assert meta["voice_caption"] == {"feature": {"dtype": "string", "_type": "Value"}, "_type": "Sequence"}
    row = json.loads((tmp_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["style_caption"] == "ささやくように"
    # metadata.csv もキャプションを 2 列に分け、文字列のリストを JSON の配列で書く
    import csv

    with open(tmp_path / "metadata.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["audio_path", "text", "speaker_id", "voice_caption", "style_caption"]
    assert json.loads(rows[0]["voice_caption"]) == ["落ち着いた女性の声"]
    assert json.loads(rows[0]["style_caption"]) == ["ささやくように"]
    assert json.loads(rows[1]["voice_caption"]) == [] and json.loads(rows[1]["style_caption"]) == []


def test_new_project_defaults_to_irodori_v5(tmp_path):
    assert Project.create(tmp_path / "new").settings.export_target == "irodori_v5_lora"

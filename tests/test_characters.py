import numpy as np
import pytest

from vds.pipeline import speaker
from vds.pipeline.base import TaskContext
from vds.pipeline.segmenter import FRAME_HOP, SegmenterParams
from vds.project import Character, Project, Segment, Turn, Video


def rms_from_speech(total: float, speech: list[tuple[float, float]]) -> np.ndarray:
    n = int(total / FRAME_HOP) + 1
    r = np.full(n, -80.0, np.float32)
    for s, e in speech:
        r[int(s / FRAME_HOP):int(e / FRAME_HOP)] = -20.0
    return r


def overlaps(a: list[Segment], b: list[Segment]) -> bool:
    return any(x.start < y.end and y.start < x.end for x in a for y in b)


def test_rival_turns_blocks_turns_closer_to_other_character():
    thr = {"A": 0.5, "B": 0.5}
    scores = {
        "A": {0: (0.8, 0.8, 0.8), 1: (0.45, 0.45, 0.45), 2: (0.2, 0.2, 0.2), 3: (0.42, 0.42, 0.42)},
        "B": {0: (0.3, 0.3, 0.3), 1: (0.7, 0.7, 0.7), 2: (0.25, 0.25, 0.25), 3: (0.41, 0.41, 0.41)},
    }
    # 1 は B のほうが似ていて、B が選びうる水準。2 は B のほうが高いが、どちらにも似ていない
    assert speaker.rival_turns(scores, "A", thr, 0.1) == {1}
    assert speaker.rival_turns(scores, "B", thr, 0.1) == {0, 3}


def test_rival_turns_compares_by_distance_from_each_threshold():
    # B の参照音声は類似度が高めに出るので、しきい値を 0.7 にしてある
    scores = {"A": {0: (0.6, 0.6, 0.6)}, "B": {0: (0.7, 0.7, 0.7)}}
    thr = {"A": 0.5, "B": 0.7}
    # 類似度そのものは B が高いが、しきい値からの差は A が 0.1、B が 0 なので A のもの
    assert speaker.rival_turns(scores, "A", thr, 0.1) == set()
    assert speaker.rival_turns(scores, "B", thr, 0.1) == {0}


def test_cut_overlaps_keeps_longest_piece_and_marks_it():
    p = SegmenterParams(min_duration=2.0)
    segs = [Segment(0.0, 10.0), Segment(20.0, 21.0), Segment(30.0, 33.0)]
    out = speaker.cut_overlaps(segs, [(2.0, 4.0), (20.0, 21.0), (32.0, 40.0)], p)
    assert [(s.start, s.end) for s in out] == [(4.0, 10.0), (30.0, 32.0)]
    assert out[0].note == speaker.i18n.t(speaker.OTHER_CHARACTER_NOTE) and out[0].included
    assert out[1].included  # 2 秒ちょうど残る


def test_split_shared_cuts_at_middle():
    a, b = Segment(0.0, 5.0), Segment(4.0, 8.0)
    by_char = {"A": [a], "B": [b]}
    speaker.split_shared(by_char)
    assert a.end == b.start == 4.5


def make_project(tmp_path, names=("A", "B")):
    p = Project.create(tmp_path / "p")
    p.characters = [Character(name=n, id=n) for n in names]
    v = Video(path="a.ts", name="a", duration=10.0)
    v.status = {"convert": True, "separate": True}
    p.videos = [v]
    return p, v


def test_build_character_segments_does_not_give_rival_turn_to_extension(tmp_path):
    p, v = make_project(tmp_path)
    turns = [Turn(1.0, 3.0, "S0", sims={"A": [0.8, 0.8], "B": [0.2, 0.2]}),
             Turn(3.4, 6.0, "S1", sims={"A": [0.45, 0.45], "B": [0.85, 0.85]})]
    rms = rms_from_speech(10, [(1.0, 3.0), (3.4, 6.0)])
    alone = speaker.build_character_segments(p, v, turns, rms, 10, ["A"])
    # B の類似度があるので、A だけを作るときも、B のほうが似ている発話は A の延長に含めない
    assert len(alone["A"]) == 1 and alone["A"][0].end < 3.4
    both = speaker.build_character_segments(p, v, turns, rms, 10, ["A", "B"])
    assert both["A"][0].end < 3.4 and both["B"][0].start >= 3.0
    assert not overlaps(both["A"], both["B"])


def test_each_character_uses_its_own_threshold(tmp_path):
    p, v = make_project(tmp_path)
    turns = [Turn(1.0, 4.0, "S0", sims={"A": [0.55, 0.55], "B": [0.1, 0.1]}),
             Turn(6.0, 9.0, "S1", sims={"A": [0.1, 0.1], "B": [0.55, 0.55]})]
    rms = rms_from_speech(10, [(1.0, 4.0), (6.0, 9.0)])
    p.find_character("B").threshold = 0.6
    out = speaker.build_character_segments(p, v, turns, rms, 10, ["A", "B"])
    assert len(out["A"]) == 1 and out["B"] == []
    assert p.threshold_of("A") == p.settings.similarity_threshold and p.threshold_of("B") == 0.6


def test_later_character_avoids_extracted_segments(tmp_path):
    p, v = make_project(tmp_path)
    # A は抽出済みで、確認画面で 3.0〜7.0 まで広げてある
    tr = v.track("A")
    tr.segments = [Segment(0.9, 7.0)]
    tr.status = {"extract": True}
    turns = [Turn(1.0, 3.0, "S0", sims={"A": [0.8, 0.8], "B": [0.2, 0.2]}),
             Turn(3.4, 6.0, "S1", sims={"A": [0.3, 0.3], "B": [0.85, 0.85]}),
             Turn(6.5, 9.0, "S1", sims={"A": [0.3, 0.3], "B": [0.85, 0.85]})]
    rms = rms_from_speech(10, [(1.0, 3.0), (3.4, 6.0), (6.5, 9.0)])
    out = speaker.build_character_segments(p, v, turns, rms, 10, ["B"])
    assert len(out["B"]) == 1
    assert out["B"][0].start >= 7.0  # A の区間に入っている発話は選ばず、境界も A の区間に重ねない
    assert "A" not in out and v.segments_of("A")[0].end == 7.0


def test_turn_embeddings_roundtrip_and_invalidation(tmp_path):
    p, v = make_project(tmp_path)
    turns = [Turn(1.0, 2.0, "S0"), Turn(2.0, 2.1, "S0")]
    embs = [np.array([0.6, 0.8], np.float32), None]
    speaker.save_turn_embeddings(p, v, turns, embs)
    got = speaker.load_turn_embeddings(p, v, turns)
    assert np.allclose(got[0], embs[0]) and got[1] is None
    assert speaker.load_turn_embeddings(p, v, turns[:1]) is None  # 発話が変わった
    p.settings.embedding_model = "other"
    assert speaker.load_turn_embeddings(p, v, turns) is None  # 埋め込みモデルが変わった


@pytest.fixture
def fake_models(monkeypatch):
    """話者分離と埋め込みのモデルを、決まった発話と埋め込みを返す偽物に差し替える。"""
    vec = {1.0: [1.0, 0.0], 3.4: [0.45, 0.893], 6.5: [0.0, 1.0]}
    calls = {"diarize": 0, "embed": 0}
    refs = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
    available = {"A"}

    class FakeDiarizer:
        def turns(self, wav, rms, ctx, base, span):
            calls["diarize"] += 1
            return [Turn(1.0, 3.0, "S0"), Turn(3.4, 6.0, "S1"), Turn(6.5, 9.0, "S1")]

        def close(self):
            pass

    class FakeEmbedder:
        def __init__(self, *a):
            pass

        def embed_regions(self, wav, regions):
            calls["embed"] += 1
            return [np.array(vec[s], np.float32) for s, _ in regions]

    monkeypatch.setattr(speaker, "_make_diarizer", lambda *a: FakeDiarizer())
    monkeypatch.setattr(speaker, "Embedder", FakeEmbedder)
    monkeypatch.setattr(speaker, "_hf_token", lambda: None)
    monkeypatch.setattr(speaker, "load_audio", lambda *a, **k: (np.zeros(10 * speaker.SR, np.float32), speaker.SR))
    monkeypatch.setattr(speaker, "frame_rms_db",
                        lambda *a, **k: rms_from_speech(10, [(1.0, 3.0), (3.4, 6.0), (6.5, 9.0)]))
    monkeypatch.setattr(speaker, "has_reference", lambda p, c: c.id in available)
    monkeypatch.setattr(speaker, "load_reference", lambda p, c: refs[c.id])
    return calls, available


def test_adding_character_later_reuses_diarization(tmp_path, fake_models):
    from vds.ui.tabs_pipeline import apply_extract

    calls, available = fake_models
    p, v = make_project(tmp_path, names=("A",))
    p.vocals16k_path(v).parent.mkdir(parents=True, exist_ok=True)
    p.vocals16k_path(v).write_bytes(b"x")
    ctx = TaskContext(log=lambda m: None)

    # A だけのとき。B がいないので、B に近い発話も A の延長として拾う
    res = speaker.extract_videos(p, [(v, ["A"])], ctx)
    apply_extract(p, res)
    assert calls == {"diarize": 1, "embed": 1}
    assert v.status["diarize"] and v.get_status("extract:A")
    a_first = [(s.start, s.end) for s in v.segments_of("A")]
    assert a_first[0][0] < 3.0 and a_first[0][1] > 6.0

    # B を足して B だけを抽出する。話者分離も埋め込みもやり直さず、抽出済みの A の区間は避ける
    p.characters.append(Character(name="B", id="B"))
    available.add("B")
    res = speaker.extract_videos(p, [(v, ["B"])], ctx)
    apply_extract(p, res)
    assert calls == {"diarize": 1, "embed": 1}
    assert [(s.start, s.end) for s in v.segments_of("A")] == a_first
    assert not overlaps(v.segments_of("A"), v.segments_of("B"))
    assert all(t.sims.keys() == {"A", "B"} for t in v.turns)

    # A と B を同時に抽出し直すと、B のほうが似ている発話は B に移る
    res = speaker.extract_videos(p, [(v, ["A", "B"])], ctx)
    apply_extract(p, res)
    assert calls == {"diarize": 1, "embed": 1}
    a, b = v.segments_of("A"), v.segments_of("B")
    assert a[0].end < 3.4 and any(s.start < 4.0 for s in b)
    assert not overlaps(a, b)


def test_changed_diarization_model_rediarizes(tmp_path, fake_models):
    from vds.ui.tabs_pipeline import apply_extract

    calls, _ = fake_models
    p, v = make_project(tmp_path, names=("A",))
    p.vocals16k_path(v).parent.mkdir(parents=True, exist_ok=True)
    p.vocals16k_path(v).write_bytes(b"x")
    ctx = TaskContext(log=lambda m: None)
    apply_extract(p, speaker.extract_videos(p, [(v, ["A"])], ctx))
    assert v.diarization == p.settings.diarization_model
    assert not speaker.needs_diarization(p, v)
    p.settings.diarization_model = "other/model"
    assert speaker.needs_diarization(p, v)
    apply_extract(p, speaker.extract_videos(p, [(v, ["A"])], ctx))
    assert calls["diarize"] == 2 and v.diarization == "other/model"


def test_export_targets_and_folder_names(tmp_path):
    from vds.pipeline.export import _folder_names, export_targets

    p, v = make_project(tmp_path)
    a, b = p.characters
    b.speaker_id = "A"  # 同じ speaker でもフォルダは分ける
    v.track("A").segments = [Segment(5.0, 8.0), Segment(1.0, 4.0), Segment(9.0, 9.5)]
    v.track("B").segments = [Segment(10.0, 13.0, included=False), Segment(14.0, 17.0)]
    t = export_targets(p, [a, b])
    assert [(c.id, s.start) for _, c, s in t] == [("A", 1.0), ("A", 5.0), ("B", 14.0)]
    assert _folder_names([a, b]) == {"A": "A", "B": "A_2"}


def test_export_writes_default_csv_per_character_folder(tmp_path):
    import csv

    from vds.audio_utils import save_audio
    from vds.pipeline.export import export_dataset

    p, v = make_project(tmp_path)
    p.settings.export_sample_rate = 24000
    p.vocals_path(v).parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(10 * 24000) / 24000
    save_audio(p.vocals_path(v), (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[:, None], 24000)
    a, b = p.characters
    b.speaker_id, b.caption = "bob", "低い声"
    v.track("A").segments = [Segment(0.5, 3.0, text="こんにちは"), Segment(3.5, 6.0, text="元気?")]
    v.track("B").segments = [Segment(6.5, 9.0, text="やあ", caption="叫ぶ")]
    p.settings.export_target = "irodori_lora"
    res = export_dataset(p, tmp_path / "out", [a, b], TaskContext(log=lambda m: None))
    assert res["count"] == 3 and set(res["files"]) == {"metadata.csv", "train.parquet", "metadata.jsonl"}

    def rows(d):
        with open(tmp_path / "out" / d / "metadata.csv", encoding="utf-8", newline="") as f:
            return list(csv.reader(f))

    ra, rb = rows("A"), rows("bob")
    assert ra[0] == ["audio_path", "text", "speaker_id", "caption"]
    assert ra[1:] == [["wavs/clip_00001.wav", "こんにちは", "A", ""], ["wavs/clip_00002.wav", "元気?", "A", ""]]
    assert rb[1:] == [["wavs/clip_00001.wav", "やあ", "bob", "叫ぶ"]]
    assert (tmp_path / "out" / "bob" / rb[1][0]).exists()

    # まとめて書き出すと、1 つの metadata.csv に speaker_id で区別して入る
    p.settings.export_split = False
    export_dataset(p, tmp_path / "one", [a, b], TaskContext(log=lambda m: None))
    with open(tmp_path / "one" / "metadata.csv", encoding="utf-8", newline="") as f:
        one = list(csv.reader(f))
    assert [r[2] for r in one[1:]] == ["A", "A", "bob"] and one[3][3] == "叫ぶ"
    assert one[1][3] == "" and b.caption == "低い声"

    # v5 向けでは、区間の Style キャプションを style_caption に、既定のキャプションを voice_caption に入れる
    import pyarrow.parquet as pq

    v.track("B").segments[0].style_caption = "叫ぶように"
    v.track("B").segments[0].caption = ""
    p.settings.export_target = "irodori_v5_lora"
    export_dataset(p, tmp_path / "v5", [a, b], TaskContext(log=lambda m: None))
    t = pq.read_table(tmp_path / "v5" / "train.parquet")
    assert t.column("voice_caption").to_pylist() == [None, None, ["低い声"]]
    assert t.column("style_caption").to_pylist() == [None, None, ["叫ぶように"]]
    # 区間の Style キャプションが空なら、キャラクターの既定値を使う
    a.style_caption = "明るく元気に"
    export_dataset(p, tmp_path / "v5", [a, b], TaskContext(log=lambda m: None))
    t = pq.read_table(tmp_path / "v5" / "train.parquet")
    assert t.column("style_caption").to_pylist() == [["明るく元気に"], ["明るく元気に"], ["叫ぶように"]]

    # キャプションを使わない書き出し形式では、caption の列を書かない
    p.settings.export_target = "ljspeech"
    res = export_dataset(p, tmp_path / "lj", [a, b], TaskContext(log=lambda m: None))
    assert set(res["files"]) == {"metadata.csv", "metadata_ljspeech.csv"}
    with open(tmp_path / "lj" / "metadata.csv", encoding="utf-8", newline="") as f:
        lj = list(csv.reader(f))
    assert lj[0] == ["audio_path", "text", "speaker_id"] and lj[1] == ["wavs/clip_00001.wav", "こんにちは", "A"]


def test_export_single_character_uses_its_folder_when_split(tmp_path):
    from vds.audio_utils import save_audio
    from vds.pipeline.export import export_dataset

    p, v = make_project(tmp_path, names=("A",))
    p.settings.export_sample_rate = 24000
    p.vocals_path(v).parent.mkdir(parents=True, exist_ok=True)
    save_audio(p.vocals_path(v), np.full((5 * 24000, 1), 0.05, np.float32), 24000)
    a = p.characters[0]
    a.speaker_id = "alice"
    v.track("A").segments = [Segment(0.5, 3.0, text="こんにちは")]
    ctx = TaskContext(log=lambda m: None)
    # 1 人でも、分ける設定なら speaker のフォルダに書き出す
    res = export_dataset(p, tmp_path / "split", [a], ctx)
    assert res["dir"] == str(tmp_path / "split" / "alice")
    assert (tmp_path / "split" / "alice" / "metadata.csv").exists()
    assert (tmp_path / "split" / "alice" / "wavs" / "clip_00001.wav").exists()
    assert not (tmp_path / "split" / "metadata.csv").exists()
    # 分けない設定なら、出力フォルダにそのまま書き出す
    p.settings.export_split = False
    res = export_dataset(p, tmp_path / "flat", [a], ctx)
    assert res["dir"] == str(tmp_path / "flat") and (tmp_path / "flat" / "metadata.csv").exists()

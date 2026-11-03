import json

from vds.pipeline.transcribe import Punctuator, resolve_model
from vds.project import Project


class FakeModel:
    def __init__(self):
        self.calls = []

    def infer(self, texts):
        self.calls.append(texts[0])
        return [[texts[0] + "。"]]


def _punctuator(mode):
    p = Punctuator.__new__(Punctuator)
    p.mode, p.model = mode, FakeModel()
    return p


def test_fill_mode_only_punctuates_parts_without_punctuation():
    p = _punctuator("fill")
    assert p.punctuate("あれ?これって宿の方向だ") == "あれ?これって宿の方向だ。"
    assert p.model.calls == ["これって宿の方向だ"]
    assert p.punctuate("いいですね、公園まで歩いてみましょう。") == "いいですね、公園まで歩いてみましょう。"
    assert p.punctuate("") == ""


def test_missing_mode_matches_kotoba_whisper_v22():
    p = _punctuator("missing")
    assert p.punctuate("あれ?これって宿の方向だ") == "あれ?これって宿の方向だ"
    assert p.punctuate("すごい悩んでる") == "すごい悩んでる。"


def test_unk_output_falls_back_to_original():
    p = _punctuator("missing")
    p.model.infer = lambda texts: [["<unk>"]]
    assert p.punctuate("すごい悩んでる") == "すごい悩んでる"


def test_resolve_model_keeps_aliases_and_local_dirs(tmp_path):
    assert resolve_model("large-v3") == "large-v3"
    assert resolve_model(str(tmp_path)) == str(tmp_path)


def test_old_default_asr_model_is_migrated(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "project.json").write_text(json.dumps({"settings": {"asr_model": "kotoba-tech/kotoba-whisper-v2.0-faster"}}),
                                       encoding="utf-8")
    s = Project.load(root).settings
    assert s.asr_model == "kotoba-tech/kotoba-whisper-v2.2" and s.asr_punctuation == "fill"


def test_moss_tags_are_removed():
    from vds.pipeline.moss import strip_tags as strip_moss_tags

    assert strip_moss_tags("[S01]手分けって、ほぼ私ですよね。 [S01]食料、水。") == "手分けって、ほぼ私ですよね。食料、水。"
    assert strip_moss_tags("[0.14][S01]これ、私の顔だ。[3.74][4.35][S02]いいえ。[5.0]") == "これ、私の顔だ。いいえ。"


def test_is_moss_by_repo_or_folder_name():
    from vds.pipeline.moss import MOSS_MODEL, is_moss

    assert is_moss(MOSS_MODEL)
    assert is_moss("D:/models/MOSS-Transcribe-Diarize/")
    assert not is_moss("kotoba-tech/kotoba-whisper-v2.2")


def test_moss_segments_are_parsed():
    from vds.pipeline.moss import parse_segments

    segs = parse_segments("[0.14][S01]手分けって。[3.64][4.35][S02]食料、水。[6.46][7.0][S01]壊れ")
    assert [(s.start, s.end, s.speaker, s.text) for s in segs] == [
        (0.14, 3.64, "S01", "手分けって。"), (4.35, 6.46, "S02", "食料、水。")]


def test_moss_windows_cut_at_quiet_points():
    import numpy as np

    from vds.pipeline.moss import WINDOW, split_windows

    hop = 0.01
    rms = np.full(int(400 / hop), -20.0)
    rms[int(110 / hop)] = -90.0  # 1 つ目の窓の区切りの候補
    rms[int(225 / hop)] = -90.0
    wins = split_windows(rms, 400.0, hop)
    assert wins[0] == (0.0, 110.0) and wins[1][0] == 110.0 and wins[-1][1] == 400.0
    assert all(b - a <= WINDOW + 10 for a, b in wins)


def test_moss_overlap_marks():
    from vds.pipeline.moss import mark_overlaps
    from vds.project import Turn

    turns = [Turn(0.0, 2.0, "S01"), Turn(1.0, 3.0, "S02"), Turn(5.0, 6.0, "S01")]
    mark_overlaps(turns)
    assert [t.overlap for t in turns] == [True, True, False]


def test_segment_text_comes_from_whole_turns_only():
    from vds.pipeline.speaker import texts_from_turns, transcribed
    from vds.project import Segment, Turn

    turns = [Turn(1.0, 3.0, "S01", text="これ、私の顔だ。"), Turn(3.2, 4.0, "S01", text="決まってる。"),
             Turn(10.0, 30.0, "S01", text="とても長い台詞。"), Turn(40.0, 42.0, "S02", text="")]
    segs = [Segment(start=0.9, end=4.2),  # 2 つの発話がどちらも丸ごと入る
            Segment(start=10.0, end=20.0),  # 長い区間を分けたので、発話の途中で切れている
            Segment(start=39.9, end=42.1),  # 発話に文章がない
            Segment(start=50.0, end=52.0, text="手直し済み")]  # 文章のある区間はそのまま
    assert texts_from_turns(segs, turns) == 1
    assert [s.text for s in segs] == ["これ、私の顔だ。決まってる。", "", "", "手直し済み"]
    assert not transcribed(segs)
    for s in segs[1:3]:
        s.included = False
    assert transcribed(segs)

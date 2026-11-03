import numpy as np
import soundfile as sf

from vds.pipeline.separate import EXCERPT_GAP, EXCERPT_MARGIN, finalize_vocals, make_excerpt
from vds.project import Project, Video


def test_merged_ranges_and_in_ranges():
    v = Video(path="a.ts", ranges=[[30.0, 40.0], [5.0, 10.0], [9.0, 12.0], [50.0, 48.0]])
    assert v.merged_ranges() == [(5.0, 12.0), (30.0, 40.0), (48.0, 50.0)]
    assert v.merged_ranges(duration=45.0) == [(5.0, 12.0), (30.0, 40.0)]
    assert v.in_ranges(6.0, 8.0)
    assert not v.in_ranges(20.0, 25.0)
    assert v.in_ranges(11.0, 13.0)  # 半分以上が範囲内
    assert Video(path="b.ts").in_ranges(0.0, 1.0)  # 範囲の指定がなければ全体が対象


def test_excerpt_roundtrip_keeps_timeline(tmp_path):
    sr = 1000
    p = Project.create(tmp_path / "p")
    v = Video(path="a.ts", ranges=[[2.0, 3.0], [6.0, 7.5]])
    t = np.arange(10 * sr) / sr
    audio = np.stack([t / 10, -t / 10], 1).astype(np.float32)  # 値が時刻の 10 分の 1 になる音声
    p.audio_path(v).parent.mkdir(parents=True)
    sf.write(p.audio_path(v), audio, sr, subtype="FLOAT")

    path, mapping, total = make_excerpt(p, v)
    ex, _ = sf.read(path, dtype="float32")
    expect_len = (1.0 + 2 * EXCERPT_MARGIN) + EXCERPT_GAP + (1.5 + 2 * EXCERPT_MARGIN)
    assert abs(len(ex) / sr - expect_len) < 0.01
    assert total == len(audio)

    # 分離の代わりにそのまま返し、元の時間軸に戻せるか確かめる
    finalize_vocals(p, v, path, [], mapping, total)
    out, _ = sf.read(p.vocals_path(v), dtype="float32")
    assert len(out) == len(audio)
    k = int(2.5 * sr)
    assert abs(out[k, 0] - 0.25) < 1e-3  # 範囲内は元の時刻の音
    assert np.all(out[int(4.5 * sr):int(5.5 * sr)] == 0)  # 範囲外は無音
    assert p.vocals16k_path(v).exists()


def test_exclude_outside_ranges():
    from vds.project import Segment
    from vds.i18n import t
    from vds.ui.tabs_pipeline import OUT_OF_RANGE_NOTE, exclude_outside_ranges

    v = Video(path="a.ts", ranges=[[20.0, 40.0]])
    v.track("a").segments = [Segment(1.0, 5.0), Segment(22.0, 26.0), Segment(38.0, 44.0, note="結合"),
                             Segment(50.0, 55.0, included=False)]
    v.track("b").segments = [Segment(30.0, 32.0), Segment(60.0, 62.0)]
    assert exclude_outside_ranges(v) == 3
    segs = v.segments_of("a")
    assert [s.included for s in segs] == [False, True, False, False]
    assert segs[0].note == t(OUT_OF_RANGE_NOTE)
    assert segs[2].note == "結合、" + t(OUT_OF_RANGE_NOTE)  # 半分以上が範囲の外
    assert segs[3].note == ""  # もともと除外の区間はそのまま
    assert [s.included for s in v.segments_of("b")] == [True, False]  # ほかのキャラクターの区間も外す

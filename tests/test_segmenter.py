import numpy as np

from vds import i18n
from vds.pipeline.segmenter import FRAME_HOP, MID_SOUND_NOTE, SegmenterParams, build_segments, fit_span
from vds.pipeline.speaker import Embedder, score_turns
from vds.project import Turn


def rms_from_speech(total: float, speech: list[tuple[float, float]]) -> np.ndarray:
    n = int(total / FRAME_HOP) + 1
    r = np.full(n, -80.0, np.float32)
    for s, e in speech:
        r[int(s / FRAME_HOP):int(e / FRAME_HOP)] = -20.0
    return r


def test_merges_short_gaps_of_same_speaker():
    turns = [Turn(1.0, 3.0, "A"), Turn(3.4, 6.0, "A")]
    rms = rms_from_speech(10, [(1.0, 3.0), (3.4, 6.0)])
    segs = build_segments(turns, {0: (0.8, 0.8, 0.8), 1: (0.8, 0.8, 0.8)}, rms, 10, SegmenterParams())
    assert len(segs) == 1
    assert segs[0].start < 1.0 and segs[0].end > 6.0


def test_does_not_merge_across_other_speaker():
    # 別人が割り込むときは、前後にわずかでも無音がある
    turns = [Turn(1.0, 3.0, "A"), Turn(3.1, 3.4, "B"), Turn(3.5, 6.0, "A")]
    rms = rms_from_speech(10, [(1.0, 3.0), (3.1, 3.4), (3.5, 6.0)])
    segs = build_segments(turns, {0: (0.8,) * 3, 1: (0.1,) * 3, 2: (0.8,) * 3}, rms, 10, SegmenterParams())
    assert len(segs) == 2
    # 余白が別話者の発話に食い込まない
    assert segs[0].end <= 3.1
    assert segs[1].start >= 3.4


def test_splits_long_span_at_pause():
    speech = [(0.5, 9.0), (9.6, 18.0), (18.5, 27.0)]
    turns = [Turn(s, e, "A") for s, e in speech]
    rms = rms_from_speech(30, speech)
    p = SegmenterParams(max_duration=20.0)
    segs = build_segments(turns, {i: (0.9,) * 3 for i in range(3)}, rms, 30, p)
    assert all(s.duration <= p.max_duration + p.pad_start + p.pad_end for s in segs)
    assert len(segs) >= 2
    # 分割点は無音の中にある
    for a, b in zip(segs, segs[1:]):
        assert a.end <= b.start
        mid = (a.end + b.start) / 2
        assert any(e <= mid <= s for (_, e), (s, _) in zip(speech, speech[1:]))


def test_short_segment_is_marked_and_excluded():
    turns = [Turn(1.0, 1.8, "A")]
    rms = rms_from_speech(5, [(1.0, 1.8)])
    segs = build_segments(turns, {0: (0.9,) * 3}, rms, 5, SegmenterParams(min_duration=2.0))
    assert len(segs) == 1 and not segs[0].included and "短い" in segs[0].note


def test_below_threshold_not_selected():
    turns = [Turn(1.0, 4.0, "A")]
    rms = rms_from_speech(5, [(1.0, 4.0)])
    assert build_segments(turns, {0: (0.2,) * 3}, rms, 5, SegmenterParams(threshold=0.5)) == []


def test_score_turns_uses_own_embedding_only():
    turns = [Turn(0.0, 1.0, "A"), Turn(1.5, 2.5, "A"), Turn(3.2, 4.0, "A")]
    ref = np.array([1.0, 0.0])
    embs = [np.array([0.0, 1.0]), np.array([0.6, 0.8]), None]
    scores = score_turns(turns, embs, ref, 1.0)
    # 同じラベルの前後が似ていても、短い発話の類似度は引き上げない
    assert scores[0][1] == 0.0
    assert abs(scores[1][1] - 0.6) < 1e-6
    assert 2 not in scores and turns[2].similarity is None


def test_embedder_does_not_zero_pad():
    import torch

    seen = []

    class FakeModel:
        def __call__(self, wav):
            seen.append(tuple(wav.shape))
            x = wav[:, 0, :]
            return np.stack([x.abs().mean(1).numpy(), np.full(len(x), float(x.shape[1]))], 1)

    e = Embedder.__new__(Embedder)
    e.model, e.torch, e.min_samples = FakeModel(), torch, 100
    out = e.embed_chunks([np.ones(300), np.ones(500), np.ones(300), np.ones(10)])
    # 同じ長さだけをまとめ、ゼロ埋めはしない。最小長未満は繰り返しで伸ばす
    assert sorted(seen) == [(1, 1, 100), (1, 1, 500), (2, 1, 300)]
    assert np.allclose(out[:, 0], 1.0)
    assert list(out[:, 1]) == [300, 500, 300, 100]


def test_adjacent_turn_with_other_label_is_extended():
    # 話者分離が同じ人の発話の途中でラベルを切り替えたケース
    turns = [Turn(1.0, 3.0, "A"), Turn(3.0, 5.5, "B"), Turn(5.6, 7.0, "C")]
    rms = rms_from_speech(10, [(1.0, 5.5), (5.6, 7.0)])
    scores = {0: (0.65,) * 3, 1: (0.52,) * 3, 2: (0.2,) * 3}
    segs = build_segments(turns, scores, rms, 10, SegmenterParams(threshold=0.55, extend_margin=0.1))
    assert len(segs) == 1
    assert segs[0].start < 1.0 and 5.5 <= segs[0].end <= 5.6
    # 延長幅 0 なら従来どおり途中で切れる
    segs = build_segments(turns, scores, rms, 10, SegmenterParams(threshold=0.55, extend_margin=0.0))
    assert len(segs) == 1 and segs[0].end <= 3.0


def test_extension_does_not_pick_isolated_turns():
    turns = [Turn(1.0, 3.0, "A"), Turn(6.0, 8.0, "B")]
    rms = rms_from_speech(10, [(1.0, 3.0), (6.0, 8.0)])
    segs = build_segments(turns, {0: (0.65,) * 3, 1: (0.5,) * 3}, rms, 10,
                          SegmenterParams(threshold=0.55, extend_margin=0.1))
    assert len(segs) == 1 and segs[0].end < 4.0


def test_tiny_unscored_turn_of_same_label_is_absorbed():
    turns = [Turn(1.0, 1.2, "A"), Turn(1.6, 4.0, "A"), Turn(4.3, 4.45, "B")]
    rms = rms_from_speech(10, [(1.0, 1.2), (1.6, 4.0), (4.3, 4.45)])
    segs = build_segments(turns, {1: (0.7,) * 3}, rms, 10, SegmenterParams(threshold=0.55))
    assert len(segs) == 1
    # 同じラベルの短い「え?」は含め、別ラベルの短い発話は含めない
    assert segs[0].start < 1.0 and segs[0].end < 4.3
    assert abs(segs[0].similarity - 0.7) < 1e-6


def test_short_turn_extends_across_longer_gap():
    # 0.75 秒の発話と次の対象との間隔が 0.79 秒。結合と同じく 1.2 秒までは隣接とみなす
    turns = [Turn(108.8, 111.9, "B"), Turn(112.7, 113.45, "B"), Turn(114.24, 119.0, "A")]
    rms = rms_from_speech(125, [(108.8, 111.9), (112.7, 113.45), (114.24, 119.0)])
    scores = {0: (0.25,) * 3, 1: (0.43,) * 3, 2: (0.67,) * 3}
    segs = build_segments(turns, scores, rms, 125, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and 111.9 < segs[0].start < 112.7


def test_unscored_turn_needs_normal_gap():
    turns = [Turn(1.0, 4.0, "A"), Turn(4.78, 5.03, "A")]
    rms = rms_from_speech(8, [(1.0, 4.0), (4.78, 5.03)])
    segs = build_segments(turns, {0: (0.7,) * 3}, rms, 8, SegmenterParams(threshold=0.55, merge_gap=0.6))
    assert len(segs) == 1 and segs[0].end < 4.9


def test_start_inside_sound_extends_over_onset_fragment():
    # 話し始めの 0.2 秒を、話者分離が別ラベルの断片として切り出したケース
    turns = [Turn(476.8, 477.14, "B"), Turn(479.28, 479.5, "A"), Turn(479.5, 480.56, "B")]
    rms = rms_from_speech(485, [(476.8, 477.14), (479.3, 480.56)])
    segs = build_segments(turns, {2: (0.65,) * 3}, rms, 485, SegmenterParams(threshold=0.55, min_duration=1.0))
    assert len(segs) == 1
    assert 477.14 < segs[0].start <= 479.3 - 0.05


def test_extension_stops_at_scored_other_speaker():
    # 別話者の発話と間を空けずに始まる場合は、別話者の側へは広げない
    turns = [Turn(1.0, 3.0, "B"), Turn(3.0, 6.0, "A")]
    rms = rms_from_speech(8, [(1.0, 6.0)])
    segs = build_segments(turns, {0: (0.1,) * 3, 1: (0.7,) * 3}, rms, 8, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].start >= 3.0


def test_end_inside_sound_extends_to_silence():
    turns = [Turn(1.0, 4.0, "A"), Turn(4.0, 4.2, "C")]
    rms = rms_from_speech(8, [(1.0, 4.35)])
    segs = build_segments(turns, {0: (0.7,) * 3}, rms, 8, SegmenterParams(threshold=0.55))
    assert segs[0].end >= 4.35


def test_unscored_fragment_allows_small_tolerance():
    # 「え?」と次の台詞の間隔が 0.61 秒。境界のずれとして 0.1 秒までは許す
    turns = [Turn(207.64, 207.85, "A"), Turn(208.46, 211.0, "A")]
    rms = rms_from_speech(215, [(207.66, 207.84), (208.5, 211.0)])
    segs = build_segments(turns, {1: (0.6,) * 3}, rms, 215, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].start < 207.66


def test_min_duration_does_not_change_adjacency():
    # 1.28 秒の発話と対象の発話の間隔が 0.9 秒。書き出しの最短の長さを変えても選び方は変わらない
    turns = [Turn(740.0, 747.8, "A"), Turn(748.7, 749.98, "A")]
    rms = rms_from_speech(760, [(740.0, 747.8), (748.7, 749.98)])
    scores = {0: (0.7,) * 3, 1: (0.51,) * 3}
    for md in (1.0, 2.0):
        segs = build_segments(turns, scores, rms, 760, SegmenterParams(threshold=0.55, min_duration=md))
        assert len(segs) == 1 and segs[0].end > 749.98, md


def test_neighbor_voice_check_blocks_different_speaker():
    # 参照音声との類似度は隣接時の基準を超えるが、隣の対象の発話とは声が違う短い発話
    turns = [Turn(1.0, 4.0, "A"), Turn(4.7, 6.0, "A", prev_sim=0.25)]
    rms = rms_from_speech(10, [(1.0, 4.0), (4.7, 6.0)])
    scores = {0: (0.7,) * 3, 1: (0.44,) * 3}
    segs = build_segments(turns, scores, rms, 10, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].end < 4.7
    # 声が近ければ、これまでどおり加える
    turns[1].prev_sim = 0.45
    segs = build_segments(turns, scores, rms, 10, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].end > 6.0
    # 声の近さがわからない古いデータでも、これまでどおり加える
    turns[1].prev_sim = None
    segs = build_segments(turns, scores, rms, 10, SegmenterParams(threshold=0.55))
    assert segs[0].end > 6.0


def test_set_neighbor_similarities():
    import numpy as np

    from vds.pipeline.speaker import set_neighbor_similarities

    turns = [Turn(0, 1, "A"), Turn(1, 2, "A"), Turn(2, 3, "B")]
    embs = [np.array([1.0, 0.0]), np.array([0.6, 0.8]), None]
    set_neighbor_similarities(turns, embs)
    assert turns[0].prev_sim is None and turns[0].next_sim == 0.6
    assert turns[1].prev_sim == 0.6 and turns[1].next_sim is None
    assert turns[2].prev_sim is None and turns[2].next_sim is None


def test_fragment_between_turns_is_skipped():
    # 917 秒付近の例: 対象の発話のあとに別ラベルの 0.07 秒の断片が挟まり、
    # その向こうにしきい値をわずかに下回る発話が続く
    turns = [Turn(917.90, 919.97, "A", next_sim=0.5), Turn(919.97, 920.04, "B"),
             Turn(920.06, 920.88, "B", prev_sim=0.5), Turn(922.6, 924.0, "C")]
    rms = rms_from_speech(930, [(917.9, 920.88), (922.6, 924.0)])
    scores = {0: (0.69,) * 3, 2: (0.5499,) * 3, 3: (0.1,) * 3}
    segs = build_segments(turns, scores, rms, 930, SegmenterParams(threshold=0.55, min_duration=1.0))
    assert len(segs) == 1
    assert segs[0].start < 917.9 and 920.88 <= segs[0].end < 922.6


def test_neighbor_similarity_skips_fragments():
    import numpy as np

    from vds.pipeline.speaker import set_neighbor_similarities

    turns = [Turn(0, 1, "A"), Turn(1, 1.1, "B"), Turn(1.2, 2, "A")]
    embs = [np.array([1.0, 0.0]), None, np.array([0.8, 0.6])]
    set_neighbor_similarities(turns, embs)
    assert turns[0].next_sim == 0.8 and turns[2].prev_sim == 0.8
    assert turns[1].prev_sim is None and turns[1].next_sim is None


def test_continuous_short_turn_is_included():
    # 「強力すぎて | 不思議です」: 1 つの台詞の後半を、話者分離が別の話者として切り出した
    turns = [Turn(744.59, 748.15, "A"), Turn(749.15, 749.97, "A"), Turn(749.97, 750.45, "B")]
    rms = rms_from_speech(760, [(744.59, 748.15), (749.15, 750.45)])
    scores = {0: (0.71,) * 3, 1: (0.60,) * 3, 2: (0.26,) * 3}
    segs = build_segments(turns, scores, rms, 760, SegmenterParams(threshold=0.55, min_duration=1.0))
    assert len(segs) == 1 and segs[0].end >= 750.45


def test_short_reply_after_silence_is_not_included():
    # 間に無音がある別人の短い返事は含めない
    turns = [Turn(715.31, 720.10, "A"), Turn(720.59, 721.24, "B")]
    rms = rms_from_speech(730, [(715.31, 720.10), (720.59, 721.24)])
    segs = build_segments(turns, {0: (0.7,) * 3, 1: (0.24,) * 3}, rms, 730, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].end < 720.59


def test_extended_boundary_has_no_mid_sound_note():
    # 無音まで広げられた境界は音の途中ではなくなるので、メモに書かない
    turns = [Turn(1.0, 4.0, "A"), Turn(4.0, 4.2, "C")]
    rms = rms_from_speech(8, [(1.0, 4.35)])
    segs = build_segments(turns, {0: (0.7,) * 3}, rms, 8, SegmenterParams(threshold=0.55))
    assert i18n.t(MID_SOUND_NOTE) not in segs[0].note


def test_blocked_start_shrinks_to_silence():
    # 「これって | 宿の方向だ」: 別人と判定された「これって」の語尾から区間が始まっていたケース。
    # 「これって」の側には広げられないので、内側の無音まで縮めて語尾の切れ端を落とす
    turns = [Turn(348.43, 349.02, "A"), Turn(349.02, 349.24, "B"), Turn(349.9, 351.03, "B"),
             Turn(351.74, 352.77, "B")]
    rms = rms_from_speech(360, [(348.45, 348.75), (348.95, 349.25), (349.95, 351.0), (351.74, 352.77)])
    scores = {0: (0.24,) * 3, 2: (0.57,) * 3, 3: (0.56,) * 3}
    segs = build_segments(turns, scores, rms, 360, SegmenterParams(threshold=0.55, min_duration=1.0))
    assert len(segs) == 1
    assert 349.25 <= segs[0].start <= 349.95
    assert i18n.t(MID_SOUND_NOTE) in segs[0].note


def test_blocked_end_shrinks_to_silence():
    # 終わりのすぐ後に別人が間を空けずに話し始める。語の途中で切らず、内側の無音まで縮める
    turns = [Turn(1.0, 4.0, "A"), Turn(4.0, 6.0, "B")]
    rms = rms_from_speech(8, [(1.0, 3.2), (3.5, 6.0)])
    segs = build_segments(turns, {0: (0.7,) * 3, 1: (0.1,) * 3}, rms, 8, SegmenterParams(threshold=0.55))
    assert len(segs) == 1
    assert 3.2 <= segs[0].end <= 3.5
    assert i18n.t(MID_SOUND_NOTE) in segs[0].note


def test_mid_sound_without_silence_is_noted():
    # 縮める先の無音もなければ境界はそのままにして、メモで知らせる
    turns = [Turn(1.0, 3.0, "B"), Turn(3.0, 6.0, "A")]
    rms = rms_from_speech(8, [(1.0, 6.0)])
    segs = build_segments(turns, {0: (0.1,) * 3, 1: (0.7,) * 3}, rms, 8, SegmenterParams(threshold=0.55))
    assert len(segs) == 1 and segs[0].start >= 3.0 - 0.07
    assert i18n.t(MID_SOUND_NOTE) in segs[0].note


def test_fit_span_adds_padding_like_built_segments():
    # 手動で足す区間も、自動で作る区間と同じく余白を付ける
    rms = rms_from_speech(10, [(2.0, 4.0)])
    p = SegmenterParams()
    s, e, mid = fit_span(2.0, 4.0, [], rms, 10, p)
    seg = build_segments([Turn(2.0, 4.0, "A")], {0: (0.7,) * 3}, rms, 10, p)[0]
    assert (round(s, 3), round(e, 3)) == (seg.start, seg.end)
    assert s < 2.0 and e > 4.0 and not mid


def test_fit_span_keeps_away_from_other_turns_and_segments():
    rms = rms_from_speech(10, [(1.0, 1.9), (2.0, 4.0), (4.1, 5.0)])
    other = Turn(1.0, 1.95, "B")
    other.seg_similarity = 0.2
    s, e, _ = fit_span(2.0, 4.0, [other], rms, 10, SegmenterParams(), next_start=4.05)
    assert s >= 1.95 and e <= 4.05

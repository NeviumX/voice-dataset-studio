from vds.project import Character, Project, Reference, Segment, Turn, Video


def test_roundtrip(tmp_path):
    p = Project.create(tmp_path / "p")
    p.characters[0].references.append(Reference(path="ref.wav", name="ref"))
    p.characters.append(Character(name="B", references=[Reference(path="b.wav", name="b")], speaker_id="bb"))
    b = p.characters[1]
    v = Video(path="a.ts", name="a")
    v.turns.append(Turn(1.0, 2.0, "S0", similarity=0.5, sims={b.id: [0.5, 0.4]}))
    v.track(b.id).segments.append(Segment(1.0, 2.0, similarity=0.5, text="こんにちは"))
    v.track(b.id).status["extract"] = True
    p.videos.append(v)
    p.settings.similarity_threshold = 0.6
    p.save()

    q = Project.load(tmp_path / "p")
    assert q.settings.similarity_threshold == 0.6
    assert [c.name for c in q.characters] == ["キャラクター 1", "B"]
    assert q.characters[0].references[0].name == "ref"
    assert q.characters[1].speaker == "bb" and q.characters[0].speaker == "キャラクター 1"
    w = q.videos[0]
    assert w.segments_of(b.id)[0].text == "こんにちは"
    assert w.get_status(f"extract:{b.id}") and not w.get_status(f"transcribe:{b.id}")
    assert w.turns[0].speaker == "S0" and w.turns[0].sims == {b.id: [0.5, 0.4]}
    # キャラクターごとの類似度は sims にだけ保存し、表示用の値は保存しない
    assert w.turns[0].similarity is None
    assert q.videos[0].id == v.id


def test_apply_transcribe_marks_only_finished_videos():
    from vds.project import Segment, Video
    from vds.ui.tabs_pipeline import apply_transcribe

    a, b = Video(path="a.ts", name="a"), Video(path="b.ts", name="b")
    a.track("x").segments = [Segment(start=0, end=3)]
    b.track("x").segments = [Segment(start=0, end=3), Segment(start=4, end=7)]
    b.track("y").segments = [Segment(start=8, end=9)]
    sa, sb, sy = a.segments_of("x"), b.segments_of("x"), b.segments_of("y")
    targets = [(a, "x", list(sa)), (b, "x", list(sb)), (b, "y", list(sy))]
    res = {sa[0].id: ("あ", -0.1), sb[0].id: ("い", -0.2), sy[0].id: ("う", -0.3)}
    apply_transcribe(None, targets, res, finished=False)
    assert sa[0].text == "あ" and sb[0].text == "い" and sb[1].text == "" and sy[0].text == "う"
    assert a.get_status("transcribe:x") and not b.get_status("transcribe:x") and b.get_status("transcribe:y")


def test_preview_video_setting_migrates_from_make_proxy(tmp_path):
    import json

    from vds.project import Project

    for old, new in [(True, "slow_seek"), (False, "original"), (None, None)]:
        p = Project.create(tmp_path / f"p{old}")
        data = json.loads((p.root / "project.json").read_text(encoding="utf-8"))
        data["settings"].pop("preview_video")
        if old is not None:
            data["settings"]["make_proxy"] = old
        else:
            data["settings"]["preview_video"] = "always"
        (p.root / "project.json").write_text(json.dumps(data), encoding="utf-8")
        assert Project.load(p.root).settings.preview_video == (new or "always")


def test_new_project_uses_original_video(tmp_path):
    from vds.project import Project

    assert Project.create(tmp_path / "n").settings.preview_video == "original"


def test_wants_preview_by_video_kind():
    from vds.media import MediaInfo
    from vds.pipeline.convert import wants_preview

    ts = MediaInfo(60.0, True, [], video_codec="mpeg2video", interlaced=True, container="mpegts")
    mp4 = MediaInfo(60.0, True, [], video_codec="h264", interlaced=False, container="mov,mp4,m4a,3gp,3g2,mj2")
    audio = MediaInfo(60.0, False, [])
    assert [wants_preview(m, ts) for m in ("original", "slow_seek", "always")] == [False, True, True]
    assert [wants_preview(m, mp4) for m in ("original", "slow_seek", "always")] == [False, False, True]
    assert not wants_preview("always", audio)


def test_old_references_move_to_one_character(tmp_path):
    import json

    p = Project.create(tmp_path / "old")
    data = json.loads(p.file.read_text(encoding="utf-8"))
    data.pop("characters")
    data["references"] = [{"path": "ref.wav", "name": "ref", "id": "r1"}]
    data["settings"]["export_speaker_id"] = "spk"
    data["videos"] = [{"path": "a.ts", "name": "a", "edited": True,
                       "status": {"convert": True, "separate": True, "extract": True, "transcribe": True},
                       "turns": [{"start": 1.0, "end": 2.0, "speaker": "S0", "similarity": 0.6,
                                  "seg_similarity": 0.6, "cluster_similarity": 0.5},
                                 {"start": 2.1, "end": 2.2, "speaker": "S0"}],
                       "segments": [{"start": 0.9, "end": 2.3, "text": "やあ"}]}]
    p.file.write_text(json.dumps(data), encoding="utf-8")
    p.refs_dir.mkdir()
    (p.refs_dir / "embedding.npz").write_bytes(b"x")

    for _ in range(2):  # 保存しないまま開き直しても、同じキャラクターと特徴量になる
        q = Project.load(p.root)
        assert len(q.characters) == 1
        c = q.characters[0]
        assert c.name == "old" and [r.id for r in c.references] == ["r1"] and c.speaker == "spk"
        assert q.embedding_path(c).read_bytes() == b"x"
        v = q.videos[0]
        assert v.status == {"convert": True, "separate": True, "diarize": True}
        tr = v.tracks[c.id]
        assert tr.edited and tr.status == {"extract": True, "transcribe": True} and tr.segments[0].text == "やあ"
        assert v.turns[0].sims == {c.id: [0.6, 0.5]} and v.turns[1].sims == {}


def test_new_character_names(tmp_path):
    p = Project.create(tmp_path / "f")
    p.characters.append(Character(name=p.new_character_name()))
    assert [c.name for c in p.characters] == ["キャラクター 1", "キャラクター 2"]
    p.characters.clear()
    assert p.ensure_character().name == "キャラクター 1"

import threading
import time

import pytest

from vds.pipeline import prepare
from vds.pipeline.base import TaskContext
from vds.project import Project, Video


@pytest.fixture
def setup(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "p")
    videos = [Video(path=f"{k}.ts", name=f"v{k}") for k in range(4)]
    project.videos = videos
    events = []
    lock = threading.Lock()

    def log(e):
        with lock:
            events.append((time.perf_counter(), e))

    def fake_convert(proj, v, ctx):
        log(("conv_start", v.name))
        time.sleep(0.2)
        if v.name == "v2":
            raise RuntimeError("壊れた TS")
        path = proj.audio_path(v)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        log(("conv_end", v.name))
        return {"duration": 1.0, "has_video": True, "audio_stream": 0}

    class FakeRunner:
        def __init__(self, proj, kind, model):
            self.kind = kind

        def run(self, v, src):
            log(("sep", v.name, self.kind))
            time.sleep(0.1)
            return src

        def close(self):
            pass

    def fake_finalize(proj, v, path, stages, *args):
        proj.vocals16k_path(v).write_bytes(b"x")

    monkeypatch.setattr(prepare, "convert_video", fake_convert)
    monkeypatch.setattr(prepare, "make_runner", lambda proj, kind, model, log=None: FakeRunner(proj, kind, model))
    monkeypatch.setattr(prepare, "finalize_vocals", fake_finalize)
    return project, videos, events


def test_parallel_and_overlapping(setup):
    project, videos, events = setup
    project.settings.parallel_convert = 2
    res = prepare.prepare_videos(project, videos, TaskContext(log=lambda m: None))
    assert set(res["convert"]) == {videos[0].id, videos[1].id, videos[3].id}
    assert set(res["errors"]) == {videos[2].id}
    assert set(res["separated"]) == {videos[0].id, videos[1].id, videos[3].id}
    names = [e[1] for e in events]
    # 2 本ずつ同時に wav 化している
    assert names[:2] == [("conv_start", "v0"), ("conv_start", "v1")] or \
        sorted(names[:2]) == [("conv_start", "v0"), ("conv_start", "v1")]
    # 最初の分離は、最後の wav 化が終わる前に始まっている
    first_sep = min(t for t, e in events if e[0] == "sep")
    last_conv = max(t for t, e in events if e[0] == "conv_end")
    assert first_sep < last_conv


def test_reports_each_video_as_soon_as_done(setup):
    project, videos, events = setup
    project.settings.parallel_convert = 1
    done = []
    ctx = TaskContext(log=lambda m: None, video_done=lambda vid, step: done.append((vid, step, len(events))))
    prepare.prepare_videos(project, videos, ctx)
    assert {(vid, step) for vid, step, _ in done} == {(v.id, s) for v in (videos[0], videos[1], videos[3])
                                                      for s in ("convert", "separate")}
    # 最初の動画の分離は、ほかの動画の処理が残っているうちに済んだと知らされる
    first = next(n for vid, step, n in done if vid == videos[0].id and step == "separate")
    assert first < len(events)


def test_skips_done_videos_and_runs_extra_stages(setup):
    project, videos, events = setup
    project.settings.separation_mode = "vocals"
    project.settings.dereverb_model = "dereverb.ckpt"
    v = videos[0]
    project.audio_path(v).parent.mkdir(parents=True, exist_ok=True)
    project.audio_path(v).write_bytes(b"x")
    project.vocals16k_path(v).write_bytes(b"x")
    v.status = {"convert": True, "separate": True}
    res = prepare.prepare_videos(project, [videos[0], videos[1]], TaskContext(log=lambda m: None))
    assert res["separated"] == [videos[1].id]
    seps = [e[1] for e in events if e[1][0] == "sep"]
    assert seps == [("sep", "v1", "vocals"), ("sep", "v1", "dereverb")]


def test_apply_prepare_resets_later_steps(setup):
    project, videos, _ = setup
    v = videos[0]
    v.status = {"convert": True, "separate": True, "diarize": True}
    v.track("c1").status = {"extract": True, "transcribe": True}
    prepare.apply_prepare(project, {"convert": {}, "separated": [v.id], "errors": {}})
    assert v.status == {"convert": True, "separate": True}
    assert v.track("c1").status == {}


def test_separation_modes_build_stages(tmp_path):
    from vds.pipeline.separate import separation_stages

    p = Project.create(tmp_path / "m")
    p.settings.dereverb_model = "dereverb.ckpt"
    kinds = {}
    for mode in ("vocals", "vocals_dialogue", "dialogue"):
        p.settings.separation_mode = mode
        kinds[mode] = [k for k, _ in separation_stages(p)]
    assert kinds == {"vocals": ["vocals", "dereverb"], "vocals_dialogue": ["vocals", "dialogue", "dereverb"],
                     "dialogue": ["dialogue", "dereverb"]}


def test_interrupted_separation_resumes_from_checkpoint(setup, monkeypatch):
    from vds.pipeline.base import Cancelled

    project, videos, events = setup
    project.settings.separation_mode = "vocals"
    project.settings.dereverb_model = "dereverb.ckpt"
    targets = [videos[0], videos[1]]
    stop = {"flag": False}

    class StopAfterFirstDereverb:
        def __init__(self, proj, kind, model):
            self.kind = kind

        def run(self, v, src):
            events.append((0, ("sep", v.name, self.kind)))
            if self.kind == "dereverb":
                stop["flag"] = True  # v0 の 2 段目が終わったところで中断する
            return src

        def close(self):
            pass

    monkeypatch.setattr(prepare, "make_runner",
                        lambda proj, kind, model, log=None: StopAfterFirstDereverb(proj, kind, model))
    res = prepare.new_results()
    with pytest.raises(Cancelled):
        prepare.prepare_videos(project, targets, TaskContext(log=lambda m: None, is_cancelled=lambda: stop["flag"]),
                               results=res)
    # 中断しても、終わっていた wav 化の結果は残る
    assert set(res["convert"]) == {videos[0].id, videos[1].id}
    prepare.apply_prepare(project, res)

    events.clear()
    stop["flag"] = False
    res = prepare.prepare_videos(project, targets, TaskContext(log=lambda m: None))
    # 済んだ段は飛ばし、v1 の 2 段目だけを分離する。wav 化もやり直さない
    assert [e[1] for e in events] == [("sep", "v1", "dereverb")]
    assert sorted(res["separated"]) == sorted(v.id for v in targets)
    assert res["convert"] == {}


def test_redo_can_target_some_videos(setup):
    project, videos, events = setup
    for v in videos[:2]:
        project.audio_path(v).parent.mkdir(parents=True, exist_ok=True)
        project.audio_path(v).write_bytes(b"x")
        project.vocals16k_path(v).write_bytes(b"x")
        v.status = {"convert": True, "separate": True}
    res = prepare.prepare_videos(project, videos[:2], TaskContext(log=lambda m: None), redo={videos[1].id})
    assert set(res["convert"]) == {videos[1].id}
    assert res["separated"] == [videos[1].id]

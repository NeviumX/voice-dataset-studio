import time

from vds import config
from vds.project import Project, Video


def wait_until(app, cond, timeout=5.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    return cond()


def test_streams_are_probed_in_background_and_saved(tmp_path, monkeypatch):
    from vds import media
    from vds.app import create_app
    from vds.media import AudioStreamInfo, MediaInfo

    monkeypatch.setattr(config, "get", lambda *a, **k: None)
    monkeypatch.setattr(config, "set_value", lambda *a, **k: None)
    calls = []

    def fake_probe(path):
        calls.append(str(path))
        if "broken" in str(path):
            raise RuntimeError("壊れた動画")
        return MediaInfo(10.0, True, [AudioStreamInfo(0, "aac", 2, 48000, "jpn", ""),
                                      AudioStreamInfo(1, "aac", 2, 48000, "eng", "")])

    monkeypatch.setattr(media, "probe", fake_probe)
    app = create_app(["t"])
    from vds.ui.main_window import MainWindow

    w = MainWindow()
    p = Project.create(tmp_path / "p")
    p.videos = [Video(path="a.ts", name="a"), Video(path="broken.ts", name="b"),
                Video(path="c.ts", name="c", stream_labels=["#0 / aac"])]
    p.save()
    w.project = p
    w._after_open()
    prep = w.tab_list[1]
    # 説明を持つ動画は調べず、持たない動画は裏で調べる。開く処理は調べ終わるのを待たない
    assert prep.table.cellWidget(0, 2).isEnabled() is False
    assert wait_until(app, lambda: not prep._prober.busy)
    assert sorted(calls) == ["a.ts", "broken.ts"]
    combo = prep.table.cellWidget(0, 2)
    assert combo.isEnabled() and combo.count() == 2
    assert not prep.table.cellWidget(1, 2).isEnabled() and "壊れた動画" in prep.table.cellWidget(1, 2).currentText()
    # 未保存の編集がなかったので、調べた説明はそのまま保存される
    assert Project.load(p.root).videos[0].stream_labels == p.videos[0].stream_labels
    # 表示し直しても調べ直さない。調べられなかった動画も、同じ起動の間は調べ直さない
    calls.clear()
    w.refresh_tabs()
    app.processEvents()
    assert calls == []
    prep._prober.shutdown()

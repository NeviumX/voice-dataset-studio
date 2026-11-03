import numpy as np

from vds import config
from vds.project import Character, Project, Reference, Segment, Video
from vds.ui.tabs_pipeline import next_step


def compute_features(p, c):
    """特徴量を計算したことにする。has_reference が見るファイルだけを作る。"""
    p.refs_dir.mkdir(parents=True, exist_ok=True)
    np.savez(p.embedding_path(c), centroid=np.ones(4), model=np.array(p.settings.embedding_model))


def test_next_step_follows_progress(tmp_path):
    p = Project.create(tmp_path / "p")
    a = p.characters[0]
    assert next_step(p) == "reference"  # 初めて開いたプロジェクト
    a.references.append(Reference(path="a.wav"))
    compute_features(p, a)
    assert next_step(p) == "prepare"  # 動画がない
    v = Video(path="v.ts", name="v")
    p.videos.append(v)
    assert next_step(p) == "prepare"
    v.status = {"convert": True, "separate": True}
    assert next_step(p) == "extract"
    v.status["diarize"] = True
    v.track(a.id).segments = [Segment(0.0, 2.0), Segment(3.0, 5.0, included=False)]
    v.track(a.id).status = {"extract": True}
    assert next_step(p) == "transcribe"
    v.track(a.id).status["transcribe"] = True
    assert next_step(p) == "review"

    # キャラクターを足して参照音声を入れたら、特徴量の計算から
    b = Character(name="B", references=[Reference(path="b.wav")])
    p.characters.append(b)
    assert next_step(p) == "reference"
    compute_features(p, b)
    assert next_step(p) == "extract"
    v.track(b.id).segments = [Segment(6.0, 7.0, included=False)]
    v.track(b.id).status = {"extract": True}
    # 採用する区間がないキャラクターは、文字起こしが済まなくても残りに数えない
    assert next_step(p) == "review"
    # 参照音声のないキャラクターは、特徴量がなくても工程を止めない
    p.characters.append(Character(name="C"))
    assert next_step(p) == "review"


def test_opening_project_shows_next_step_tab(tmp_path, monkeypatch):
    from vds.app import create_app

    monkeypatch.setattr(config, "get", lambda *a, **k: None)
    monkeypatch.setattr(config, "set_value", lambda *a, **k: None)
    app = create_app(["t"])  # 参照を残さないと QApplication が消え、ウィンドウを作ったところで異常終了する
    from vds.ui.main_window import MainWindow
    from vds.ui.tab_review import ReviewTab
    from vds.ui.tabs_pipeline import PrepareTab, ReferenceTab

    w = MainWindow()
    w.project = Project.create(tmp_path / "new")
    w._after_open()
    assert isinstance(w.tabs.currentWidget(), ReferenceTab)

    p = Project.create(tmp_path / "done")
    a = p.characters[0]
    a.references.append(Reference(path="a.wav"))
    compute_features(p, a)
    w.project = p
    w._after_open()
    assert isinstance(w.tabs.currentWidget(), PrepareTab)

    v = Video(path="v.ts", name="v", stream_labels=["#0"], has_video=False)
    v.status = {"convert": True, "separate": True, "diarize": True}
    v.track(a.id).segments = [Segment(0.0, 2.0, text="こんにちは")]
    v.track(a.id).status = {"extract": True, "transcribe": True}
    p.videos.append(v)
    w._after_open()
    assert isinstance(w.tabs.currentWidget(), ReviewTab)
    # 確認・修正のタブは波形を裏で読み込み始めるので、終わるのを待ってから閉じる
    w.review.waves.wait()
    app.processEvents()

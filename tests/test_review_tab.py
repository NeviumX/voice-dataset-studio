import time

import numpy as np

from vds import config
from vds.audio_utils import save_audio
from vds.project import Character, Project, Segment, Video


def wait_until(app, cond, timeout=10.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    return cond()


def make_window(tmp_path, monkeypatch):
    from vds.app import create_app

    monkeypatch.setattr(config, "get", lambda *a, **k: None)
    monkeypatch.setattr(config, "set_value", lambda *a, **k: None)
    app = create_app(["t"])
    from vds.ui.main_window import MainWindow

    w = MainWindow()
    p = Project.create(tmp_path / "p")
    p.characters = [Character(name="A", id="A"), Character(name="B", id="B")]
    for k in range(2):
        v = Video(path=f"{k}.wav", name=f"v{k}", duration=4.0, has_video=False, stream_labels=["#0"])
        v.status = {"convert": True, "separate": True}
        v.track("A").segments = [Segment(0.5, 2.0)]
        p.videos.append(v)
        p.video_dir(v).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(k)
        save_audio(p.vocals16k_path(v), rng.uniform(-0.1, 0.1, 4 * 16000).astype(np.float32), 16000, subtype="FLOAT")
        save_audio(p.audio16k_path(v), rng.uniform(-0.5, 0.5, 4 * 16000).astype(np.float32), 16000, subtype="FLOAT")
    w.project = p
    w._after_open()
    return app, w, w.tab_list[4]


def test_original_wave_shows_after_switching_character(tmp_path, monkeypatch):
    app, w, rv = make_window(tmp_path, monkeypatch)
    assert wait_until(app, lambda: rv.wave.has_wave("original"))
    # キャラクターを切り替えると波形を載せ直す。準備済みの元の音声も、待たずに載せ直す
    rv.char_combo.setCurrentIndex(1)
    assert rv.wave.has_wave("original") and rv.wave.has_wave("vocals")
    rv.src_orig.setChecked(True)
    assert rv.wave._shown == "original"
    rv.src_vocals.setChecked(True)
    assert rv.wave._shown == "vocals"


def test_original_wave_shows_when_returning_to_video(tmp_path, monkeypatch):
    from vds.ui.wave_store import ORIGINAL, wave_path
    from vds.ui.waveform import WaveformView
    from vds.audio_utils import load_audio

    app, w, rv = make_window(tmp_path, monkeypatch)
    v0 = w.project.videos[0]
    rv.video_combo.setCurrentIndex(1)
    assert wait_until(app, lambda: not rv.waves._workers)
    # 元の音声を裏で準備している間に別の動画へ移り、移ったあとで準備が終わった状態にする
    data, sr = load_audio(wave_path(w.project, v0, ORIGINAL), mono=True)
    rv.waves._cache[(v0.id, ORIGINAL)] = WaveformView.prepare(data, sr)
    rv.video_combo.setCurrentIndex(0)
    rv.src_orig.setChecked(True)
    assert rv.wave._shown == "original"


def test_search_filters_by_transcript(tmp_path, monkeypatch):
    app, w, rv = make_window(tmp_path, monkeypatch)
    v = w.project.videos[0]
    v.track("A").segments = [Segment(0.0, 0.5, text="フリーレン様、おはようございます"),
                             Segment(0.6, 1.0, text="ＡＢＣの魔法"),
                             Segment(1.1, 1.5, text="おはよう、シュタルク")]
    w.refresh_tabs()

    def shown():
        return sorted(rv.model.segments[rv.proxy.mapToSource(rv.proxy.index(r, 0)).row()].text
                      for r in range(rv.proxy.rowCount()))

    rv.search_edit.setText("おはよう")
    assert len(shown()) == 2 and "表示 2 件" in rv.count_label.text()
    # 空白で区切った語はすべてを含む区間だけ。全角と半角、大文字と小文字は区別しない
    rv.search_edit.setText("おはよう シュタルク")
    assert shown() == ["おはよう、シュタルク"]
    rv.search_edit.setText("abc")
    assert shown() == ["ＡＢＣの魔法"]
    rv.search_edit.clear()
    assert len(shown()) == 3 and "表示" not in rv.count_label.text()


def test_edited_segment_stays_while_searching(tmp_path, monkeypatch):
    app, w, rv = make_window(tmp_path, monkeypatch)
    v = w.project.videos[0]
    v.track("A").segments = [Segment(0.0, 0.5, text="おはよう"), Segment(0.6, 1.0, text="おはようございます")]
    w.refresh_tabs()
    rv.search_edit.setText("おはよう")
    rv.table.selectRow(0)
    sid = rv.current_id
    # 選んでいる区間の文字起こしを直して検索に合わなくなっても、表示から消さない
    rv.text_edit.setPlainText("こんにちは")
    rv._commit_text()
    assert rv.current_id == sid and rv.proxy.rowCount() == 2
    assert next(s for s in v.segments_of("A") if s.id == sid).text == "こんにちは"
    # 条件を変えれば絞り込み直す
    rv.table.selectRow(1)
    rv.search_edit.setText("おはよう ")
    assert rv.proxy.rowCount() == 1


def _rows(rv):
    return sorted({i.row() for i in rv.table.selectionModel().selectedRows()})


def test_w_and_s_move_rows_and_shift_extends_selection(tmp_path, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    app, w, rv = make_window(tmp_path, monkeypatch)
    v = w.project.videos[0]
    v.track("A").segments = [Segment(k * 0.5, k * 0.5 + 0.4, text=str(k)) for k in range(5)]
    w.refresh_tabs()
    rv.table.selectRow(0)
    QTest.keyClick(rv.table, Qt.Key.Key_S)
    QTest.keyClick(rv.table, Qt.Key.Key_S)
    assert _rows(rv) == [2] and rv.table.currentIndex().row() == 2
    QTest.keyClick(rv.table, Qt.Key.Key_W)
    assert _rows(rv) == [1]
    QTest.keyClick(rv.table, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClick(rv.table, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier)
    assert _rows(rv) == [1, 2, 3]
    QTest.keyClick(rv.table, Qt.Key.Key_W, Qt.KeyboardModifier.ShiftModifier)
    assert _rows(rv) == [1, 2]
    # QTest で Shift を付けて押すと、アプリは Shift を押したままだと覚えている。QApplication は次のテストでも
    # 使うので、離しておかないと、次のテストでの行の選択が範囲の選択になる
    QTest.keyRelease(rv.table, Qt.Key.Key_Shift)


def test_shortcut_keys(tmp_path, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QShortcut

    app, w, rv = make_window(tmp_path, monkeypatch)
    keys = {s.key().toString(): s for s in rv.findChildren(QShortcut)}
    assert {"Q", "C", "M", "E"} <= keys.keys()
    assert "A" not in keys and "S" not in keys  # S は一覧での行の移動に使う
    v = w.project.videos[0]
    v.track("A").segments = [Segment(0.0, 1.0, text="あ"), Segment(1.2, 2.0, text="い")]
    w.refresh_tabs()
    rv.table.selectRow(0)
    keys["Q"].activated.emit()
    assert not v.segments_of("A")[0].included
    keys["E"].activated.emit()
    assert len(v.segments_of("A")) == 1 and v.segments_of("A")[0].text == "あい"
    # 一覧と波形では日本語入力を止め、文字の入力欄では使えるようにしておく
    for widget in (rv.table, rv.wave):
        assert not widget.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
    for widget in (rv.text_edit, rv.caption_edit, rv.search_edit):
        assert widget.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)


def test_ime_stays_off_after_clicking_editable_cell(tmp_path, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractItemDelegate

    app, w, rv = make_window(tmp_path, monkeypatch)
    v = w.project.videos[0]
    v.track("A").segments = [Segment(0.0, 1.0, text="あ"), Segment(1.2, 2.0, text="い")]
    w.refresh_tabs()
    w.resize(1200, 800)
    w.show()
    w.tabs.setCurrentIndex(4)
    app.processEvents()
    # 文字起こしの列は編集できるセルで、Qt はそこを現在のセルにすると日本語入力を受け付ける設定に戻す
    text_col = rv.proxy.columnCount() - 1
    index = rv.proxy.index(1, text_col)
    assert index.flags() & Qt.ItemFlag.ItemIsEditable
    QTest.mouseClick(rv.table.viewport(), Qt.MouseButton.LeftButton, pos=rv.table.visualRect(index).center())
    assert rv.table.currentIndex().column() == text_col
    assert not rv.table.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
    # セルを直す入力欄では日本語を使え、閉じたあとの一覧ではまた止める
    rv.table.edit(index)
    app.processEvents()
    editor = rv.table.indexWidget(index) or app.focusWidget()
    assert editor is not rv.table and editor.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
    rv.table.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)
    app.processEvents()
    assert not rv.table.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
    QTest.keyClick(rv.table, Qt.Key.Key_W)
    assert not rv.table.testAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)


def _setup_all(tmp_path, monkeypatch):
    app, w, rv = make_window(tmp_path, monkeypatch)
    v0, v1 = w.project.videos
    v0.track("A").segments = [Segment(0.0, 1.0, text="おはよう"), Segment(1.5, 2.5, text="こんにちは")]
    v1.track("A").segments = [Segment(0.5, 1.5, text="おはようございます")]
    w.refresh_tabs()
    return app, w, rv, v0, v1


def _row_of(rv, seg_id):
    return rv.proxy.mapFromSource(rv.model.index(rv.model.row_of(seg_id), 0)).row()


def test_all_videos_lists_and_searches_every_segment(tmp_path, monkeypatch):
    from vds.ui.segment_model import C_VIDEO
    from vds.ui.tab_review import ALL_VIDEOS

    app, w, rv, v0, v1 = _setup_all(tmp_path, monkeypatch)
    assert rv.video_combo.itemData(0) == ALL_VIDEOS and "全動画  (3/3)" == rv.video_combo.itemText(0)
    assert rv.table.isColumnHidden(C_VIDEO) and rv.proxy.rowCount() == 2
    # 先頭の動画を見ていた状態で全動画にすると、その動画の区間を選んだまま全区間を並べる
    rv.video_combo.setCurrentIndex(0)
    assert not rv.table.isColumnHidden(C_VIDEO) and rv.proxy.rowCount() == 3
    assert [rv.model.video_names[s.id] for s in rv.model.segments] == ["v0", "v0", "v1"]
    assert rv.video is v0 and rv.video_of(rv.current_id) is v0
    # 検索は全動画の区間にかかる
    rv.search_edit.setText("おはよう")
    assert rv.proxy.rowCount() == 2
    # 別の動画の区間を選ぶと、その動画の波形に切り替わる
    rv.table.selectRow(_row_of(rv, v1.segments_of("A")[0].id))
    assert rv.video is v1 and rv.current_segment().text == "おはようございます"
    # 波形は少し遅れて切り替わる
    assert wait_until(app, lambda: not rv._view_timer.isActive())
    assert sorted(rv.wave._regions) == [v1.segments_of("A")[0].id]
    assert rv.wave._active_id == v1.segments_of("A")[0].id
    assert "[v1]" in rv.info_label.text()
    # 1 本ずつの表示に戻すと、その動画だけを並べる
    rv.search_edit.clear()
    rv.video_combo.setCurrentIndex(rv.video_combo.findData(v0.id))
    assert rv.table.isColumnHidden(C_VIDEO) and rv.proxy.rowCount() == 2 and rv.video is v0


def test_all_videos_edits_apply_to_each_video(tmp_path, monkeypatch):
    from PyQt6.QtCore import QItemSelectionModel

    app, w, rv, v0, v1 = _setup_all(tmp_path, monkeypatch)
    rv.video_combo.setCurrentIndex(0)
    # 複数の動画にまたがって選び、採用を外す。元に戻すのは 1 回で済む
    rv.table.selectAll()
    rv.toggle_included()
    assert not any(s.included for v in (v0, v1) for s in v.segments_of("A"))
    assert v0.track("A").edited and v1.track("A").edited
    rv.undo.undo()
    assert all(s.included for v in (v0, v1) for s in v.segments_of("A"))
    # 別々の動画の区間は結合しない
    rv.table.selectAll()
    rv.merge()
    assert len(v0.segments_of("A")) == 2 and len(v1.segments_of("A")) == 1
    # 同じ動画の区間なら、全動画の表示のままでも結合できる
    a, b = v0.segments_of("A")
    rv.table.selectRow(_row_of(rv, a.id))
    rv.table.selectionModel().select(rv.proxy.index(_row_of(rv, b.id), 0),
                                     QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    rv.merge()
    assert [s.text for s in v0.segments_of("A")] == ["おはようこんにちは"] and rv.proxy.rowCount() == 2
    # 文字起こしの修正は、選んだ区間の動画に入る
    rv.table.selectRow(_row_of(rv, v1.segments_of("A")[0].id))
    rv.text_edit.setPlainText("こんばんは")
    rv._commit_text()
    assert v1.segments_of("A")[0].text == "こんばんは" and v0.segments_of("A")[0].text == "おはようこんにちは"
    rv.waves.wait()


def test_style_caption_row_follows_export_target(tmp_path, monkeypatch):
    from vds import i18n

    app, w, rv = make_window(tmp_path, monkeypatch)
    v = w.project.videos[0]
    v.track("A").segments = [Segment(0.0, 1.0, text="あ")]
    w.project.settings.export_target = "irodori_lora"
    w.refresh_tabs()
    rv.on_shown()
    assert rv.caption_edit.isVisibleTo(rv) and not rv.style_edit.isVisibleTo(rv)
    assert rv.caption_label.text() == i18n.t("review.ReviewTab._build.38")
    # v5 向けでは、キャプションを Voice と Style に分けて入力する
    w.project.settings.export_target = "irodori_v5_lora"
    rv.on_shown()
    assert rv.style_edit.isVisibleTo(rv)
    assert rv.caption_label.text() == i18n.t("review.ReviewTab._build.40")
    rv.table.selectRow(0)
    rv.caption_edit.setText("落ち着いた声")
    rv.style_edit.setText("ささやくように")
    rv._commit_text()
    seg = v.segments_of("A")[0]
    assert (seg.caption, seg.style_caption) == ("落ち着いた声", "ささやくように")
    # 書き出しタブの表では、v5 向けのときだけ既定の Style キャプションの列を出して入力できる。
    # ウィンドウを作るテストを増やすと Qt が落ちることがあるので、同じウィンドウで確かめる
    ex = w.tab_list[5]
    ex.on_project_changed()
    assert not ex.char_table.isColumnHidden(3)
    ex.char_table.item(0, 3).setText("明るく元気に")
    assert w.project.characters[0].style_caption == "明るく元気に"
    # キャプションを使わない形式では、どちらも隠す
    w.project.settings.export_target = "ljspeech"
    rv.on_shown()
    assert not rv.caption_edit.isVisibleTo(rv) and not rv.style_edit.isVisibleTo(rv)
    ex.on_project_changed()
    assert ex.char_table.isColumnHidden(3)


"""工程 2: wav 化と音声分離を続けて行う。

複数の動画は並行して処理する。wav 化とプレビュー動画の作成は ffmpeg と NVENC が受け持ち、
音声分離は GPU の演算が受け持つので、両者は同時に進められる。そこで wav 化は別スレッドで
最大 parallel_convert 本ずつ進め、終わった動画から順に音声分離へ回す。音声分離は GPU を
使い切るので 1 本ずつ行う。

分離モデルの読み込みには時間がかかるので、各段のモデルは 1 回だけ読み込んで全動画に使う。
最初の段である声の分離は wav 化と並行して進め、残響除去とノイズ除去の段は、声の分離が
全動画で終わってから続けて行う。最後の段が終わった動画は、ほかの動画を待たずに仕上げて
済んだことを知らせる。

中断したときは、それまでに済んだ wav 化と分離の結果を返す。分離の段が終わるたびに動画ごとの
作業フォルダに記録を残すので、もう一度実行すると、済んだ段を飛ばして続きから分離する。
"""

from __future__ import annotations

import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

from ..project import CONVERT, SEPARATE, Project, Video
from .base import Cancelled, TaskContext
from .convert import convert_video
from .separate import (
    finalize_vocals,
    load_checkpoint,
    make_excerpt,
    make_runner,
    save_checkpoint,
    separation_stages,
)
from .. import i18n

CONVERT_WEIGHT = 1.0
SEPARATE_WEIGHT = 2.0  # 1 段の分離は wav 化のおよそ 2 倍の時間がかかる


def needs_convert(project: Project, v: Video, redo: bool) -> bool:
    return redo or not v.status.get("convert") or not project.audio_path(v).exists()


def needs_separate(project: Project, v: Video, redo: bool) -> bool:
    return (redo or needs_convert(project, v, False) or not v.status.get("separate")
            or not project.vocals16k_path(v).exists())


def redo_for(redo: bool | set[str], v: Video) -> bool:
    return v.id in redo if isinstance(redo, set) else bool(redo)


class _Progress:
    """複数のスレッドから届く進捗をまとめて 1 本の進捗にする。"""

    def __init__(self, ctx: TaskContext, conv: list[Video], sep: list[Video], n_stages: int):
        self.ctx = ctx
        self.lock = threading.Lock()
        self.conv = {v.id: 0.0 for v in conv}
        self.sep = {v.id: 0.0 for v in sep}
        self.n_stages = n_stages
        self.total = len(conv) * CONVERT_WEIGHT + len(sep) * SEPARATE_WEIGHT * n_stages or 1.0

    def set_conv(self, vid: str, frac: float) -> None:
        with self.lock:
            self.conv[vid] = frac
        self._emit()

    def add_sep(self, vid: str) -> None:
        with self.lock:
            self.sep[vid] += 1
        self._emit()

    def _emit(self) -> None:
        with self.lock:
            done = sum(self.conv.values()) * CONVERT_WEIGHT + sum(self.sep.values()) * SEPARATE_WEIGHT
            n_conv = sum(1 for f in self.conv.values() if f >= 1.0)
            n_sep = sum(1 for f in self.sep.values() if f >= self.n_stages)
            msg = i18n.t("prepare._Progress._emit.1", n_conv=n_conv, n=len(self.conv), n_sep=n_sep, n2=len(self.sep))
        self.ctx.progress(done / self.total, msg)


def new_results() -> dict:
    return {"convert": {}, "separated": [], "errors": {}}


def prepare_videos(project: Project, videos: list[Video], ctx: TaskContext, redo: bool | set[str] = False,
                   results: dict | None = None) -> dict:
    """wav 化と音声分離をして、結果をまとめて返す。

    戻り値は {"convert": {動画 id: convert_video の結果}, "separated": [動画 id], "errors": {動画 id: メッセージ}}。
    1 本で失敗しても、ほかの動画の処理は続ける。
    redo は、済んでいてもやり直すかどうか。動画 id の集合を渡すと、その動画だけやり直す。
    results に new_results() の辞書を渡すと、そこに結果を書き込んでいく。中断したときに、
    それまでの結果を呼び出し側で受け取るために使う。
    """
    s = project.settings
    conv = [v for v in videos if needs_convert(project, v, redo_for(redo, v))]
    sep = [v for v in videos if needs_separate(project, v, redo_for(redo, v))]
    stages = separation_stages(project)
    prog = _Progress(ctx, conv, sep, len(stages))
    if results is None:
        results = new_results()
    if not conv and not sep:
        ctx.log(i18n.t("prepare.prepare_videos.1"))
        return results

    def convert_one(v: Video) -> dict:
        sub = TaskContext(progress=lambda f, m: prog.set_conv(v.id, f), log=ctx.log,
                          is_cancelled=lambda: ctx.cancelled)
        return convert_video(project, v, sub)

    workers = max(1, min(s.parallel_convert, len(conv)))
    if conv:
        ctx.log(i18n.t("prepare.prepare_videos.2", n=len(conv), workers=workers))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="convert")
    futures: dict[Future, Video] = {pool.submit(convert_one, v): v for v in conv}
    current: dict[str, Path] = {}
    excerpts: dict[str, tuple[list, int]] = {}  # 処理対象の範囲を指定した動画の、切り出しの対応表
    start: dict[str, int] = {}  # 動画ごとの、次に行う分離の段の番号
    conv_ids = {v.id for v in conv}
    for v in sep:
        # wav 化をやり直す動画は wav が変わるので、前回の分離の記録を使わない
        cp = None if v.id in conv_ids else load_checkpoint(project, v, stages)
        start[v.id] = 0
        if cp is not None:
            start[v.id], current[v.id], mapping, total = cp
            if mapping is not None:
                excerpts[v.id] = (mapping, total)
            for _ in range(start[v.id]):
                prog.add_sep(v.id)
            ctx.log(i18n.t("prepare.prepare_videos.3", name=v.name, v=start[v.id] + 1))
    first_ids = {v.id for v in sep if start[v.id] == 0}
    runner = None

    def finish(v: Video) -> None:
        # 最後の段の結果を仕上げる。ほかの動画を待たないので、済んだ動画から順に UI へ知らせられる
        ctx.check()
        mapping, total = excerpts.get(v.id, (None, None))
        finalize_vocals(project, v, current[v.id], stages, mapping, total)
        results["separated"].append(v.id)
        ctx.video_done(v.id, "separate")

    try:
        # 声の分離のモデルは、wav 化が進んでいる間に読み込んでおく
        if first_ids:
            kind, model = stages[0]
            ctx.log(i18n.t("prepare.prepare_videos.4", model=model))
            runner = make_runner(project, kind, model, ctx.log)
            runner.is_cancelled = lambda: ctx.cancelled

        def separate_first(v: Video) -> None:
            ctx.check()
            try:
                src = project.audio_path(v)
                mapping = total = None
                if v.ranges:
                    src, mapping, total = make_excerpt(project, v)
                    excerpts[v.id] = (mapping, total)
                    ctx.log(i18n.t("prepare.prepare_videos.separate_first.1", name=v.name, n=len(mapping)))
                current[v.id] = runner.run(v, src)
                save_checkpoint(project, v, stages, 1, current[v.id], mapping, total)
                prog.add_sep(v.id)
                ctx.log(i18n.t("prepare.prepare_videos.separate_first.2", name=v.name, stages=stages[0][0]))
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001  1 本の失敗でほかの動画を止めない
                results["errors"][v.id] = i18n.t("prepare.prepare_videos.separate_first.3", e=e)
                ctx.log(i18n.t("prepare.prepare_videos.separate_first.4", name=v.name, e=e))
                return
            if len(stages) == 1:
                finish(v)

        # wav 化が済んでいる動画から先に分離する
        for v in sep:
            if v.id not in conv_ids and v.id in first_ids:
                separate_first(v)
        for fut in as_completed(futures):
            v = futures[fut]
            try:
                results["convert"][v.id] = fut.result()
                prog.set_conv(v.id, 1.0)
                ctx.video_done(v.id, "convert")
            except (Cancelled, InterruptedError):
                raise Cancelled()
            except Exception as e:  # noqa: BLE001
                results["errors"][v.id] = i18n.t("prepare.prepare_videos.5", e=e)
                ctx.log(i18n.t("prepare.prepare_videos.6", name=v.name, e=e))
                continue
            if v.id in first_ids:
                separate_first(v)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        # 中断したときも、終わっていた wav 化の結果は残す
        for fut, v in futures.items():
            if v.id not in results["convert"] and fut.done() and not fut.cancelled() and fut.exception() is None:
                results["convert"][v.id] = fut.result()
        if runner is not None:
            runner.close()

    # 残りの段は、声の分離が終わった動画をまとめて処理する
    done = [v for v in sep if v.id in current]
    for i in range(1, len(stages)):
        todo = [v for v in done if start[v.id] <= i]
        if not todo:
            continue
        kind, model = stages[i]
        ctx.log(i18n.t("prepare.prepare_videos.4", model=model))
        runner = make_runner(project, kind, model, ctx.log)
        runner.is_cancelled = lambda: ctx.cancelled
        try:
            for v in todo:
                ctx.check()
                current[v.id] = runner.run(v, current[v.id])
                mapping, total = excerpts.get(v.id, (None, None))
                save_checkpoint(project, v, stages, i + 1, current[v.id], mapping, total)
                prog.add_sep(v.id)
                ctx.log(i18n.t("prepare.prepare_videos.7", name=v.name, kind=kind))
                if i == len(stages) - 1:
                    finish(v)
        finally:
            runner.close()

    # 前回の中断で、すべての段が済んで仕上げだけが残っていた動画
    for v in done:
        if v.id not in results["separated"]:
            finish(v)
    shutil.rmtree(project.root / "videos" / "_sep_work", ignore_errors=True)
    ctx.progress(1.0)
    return results


def apply_prepare(project: Project, res: dict) -> None:
    """prepare_videos の結果をプロジェクトに反映する。UI スレッドで呼ぶ。"""
    for vid, r in res["convert"].items():
        v = project.find_video(vid)
        if v is None:
            continue
        v.duration, v.has_video, v.audio_stream = r["duration"], r["has_video"], r["audio_stream"]
        v.status = {CONVERT: True}
        v.clear_character_status()
    for vid in res["separated"]:
        v = project.find_video(vid)
        if v is not None:
            # 声が変わったので、話者分離から全キャラクターの話者抽出をやり直す必要がある
            v.status = {CONVERT: True, SEPARATE: True}
            v.clear_character_status()

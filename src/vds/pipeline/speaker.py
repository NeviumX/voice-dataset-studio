"""工程 1 と 3: 話者埋め込みの計算と、キャラクターごとの参照音声に似た声の抽出。"""

from __future__ import annotations

import copy
import functools
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..audio_utils import frame_rms_db, load_audio, save_audio
from ..project import DIARIZE, EXTRACT, Character, Project, Reference, Segment, Turn, Video
from .base import TaskContext, device, free_gpu
from . import moss
from .moss import MOSS_MODEL, MossModel, is_moss
from .segmenter import FRAME_HOP, SegmenterParams, build_segments, fit_span
from .. import i18n

SR = 16000
MAX_CHUNK = 10.0  # これより長い区間は分割して埋め込む
EMBED_BATCH = 32

EMBEDDING_MODELS = [
    ("pyannote/speaker-diarization-community-1", "speaker.module.1"),
    ("pyannote/wespeaker-voxceleb-resnet34-LM", "speaker.module.2"),
    ("speechbrain/spkrec-ecapa-voxceleb", "speaker.module.3"),
]


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


class Embedder:
    def __init__(self, model_name: str, token: str | None):
        import torch
        from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding

        spec: object = model_name
        if model_name.endswith("speaker-diarization-community-1"):
            spec = {"checkpoint": model_name, "subfolder": "embedding", "token": token or None}
        self.model = PretrainedSpeakerEmbedding(spec, device=device(), token=token or None)
        self.torch = torch
        self.min_samples = int(getattr(self.model, "min_num_samples", 640))

    def embed_chunks(self, chunks: list[np.ndarray]) -> np.ndarray:
        """波形ごとに埋め込みを計算する。

        WeSpeaker は特徴量から発話全体の平均を引くので、ゼロでパディングすると無音が平均に混ざり、
        マスクを渡しても埋め込みが歪む。短い発話ほど影響が大きく、類似度が大きく下がっていた。
        そのためパディングはせず、同じ長さの波形どうしだけをまとめて推論する。
        最小長に満たない波形は、ゼロではなく同じ波形を繰り返して伸ばす。
        """
        torch = self.torch
        out: list[np.ndarray | None] = [None] * len(chunks)
        by_len: dict[int, list[int]] = {}
        prepared = []
        for k, c in enumerate(chunks):
            c = np.asarray(c, np.float32)
            if len(c) < self.min_samples:
                c = np.tile(c, int(np.ceil(self.min_samples / max(1, len(c)))))[:self.min_samples]
            prepared.append(c)
            by_len.setdefault(len(c), []).append(k)
        for idx in by_len.values():
            for b in range(0, len(idx), EMBED_BATCH):
                part = idx[b:b + EMBED_BATCH]
                wav = np.stack([prepared[k] for k in part])[:, None, :]
                emb = np.asarray(self.model(torch.from_numpy(wav)), dtype=np.float32)
                for k, e in zip(part, emb):
                    out[k] = e
        return np.stack(out) if out else np.zeros((0, 256), np.float32)

    def embed_regions(self, wav: np.ndarray, regions: list[tuple[float, float]]) -> list[np.ndarray | None]:
        """各区間の埋め込みを返す。

        MAX_CHUNK 秒までの区間はそのまま 1 つの埋め込みにする。長い区間は均等な長さに分けて
        埋め込み、長さで重み付けした平均をとる。
        """
        chunks, owner, weights = [], [], []
        max_len = int(MAX_CHUNK * SR)
        for r, (s, e) in enumerate(regions):
            a, b = int(s * SR), min(len(wav), int(e * SR))
            if b - a < int(0.25 * SR):
                continue
            n = int(np.ceil((b - a) / max_len))
            step = (b - a) // n
            for k in range(n):
                c = wav[a + k * step: b if k == n - 1 else a + (k + 1) * step]
                chunks.append(c)
                owner.append(r)
                weights.append(len(c))
        result: list[np.ndarray | None] = [None] * len(regions)
        if not chunks:
            return result
        embs = _normalize(self.embed_chunks(chunks))
        acc: dict[int, list[tuple[np.ndarray, int]]] = {}
        for e, o, w in zip(embs, owner, weights):
            if np.all(np.isfinite(e)):
                acc.setdefault(o, []).append((e, w))
        for r, items in acc.items():
            v = sum(e * w for e, w in items) / sum(w for _, w in items)
            result[r] = _normalize(v)
        return result


def _hf_token() -> str | None:
    from ..config import hf_token

    return hf_token()


# ---------------------------------------------------------------- 工程 1

def compute_reference(project: Project, character: Character, ctx: TaskContext) -> dict:
    """キャラクターの参照音声の埋め込みを計算して refs/embedding_<id>.npz に保存する。"""
    refs = character.references
    if not refs:
        raise ValueError(i18n.t("speaker.compute_reference.1", name=character.name))
    project.refs_dir.mkdir(parents=True, exist_ok=True)
    s = project.settings

    prepared: list[Path] = []
    for k, r in enumerate(refs):
        ctx.check()
        ctx.progress(k / (len(refs) + 1) * 0.7, i18n.t("speaker.compute_reference.2", name=r.name))
        dst = project.refs_dir / f"{r.id}_16k.wav"
        if r.separate:
            from .separate import separate_file

            sep = project.refs_dir / f"{r.id}_vocals.wav"
            src = project.refs_dir / f"{r.id}_src.wav"
            # 分離モデルは 44.1kHz ステレオで学習しているので、その形で渡す
            _decode_any(r.path, src, sr=44100, channels=2)
            separate_file(project, src, sep, ctx)
            data, _ = load_audio(sep, mono=True, sr=SR)
            src.unlink(missing_ok=True)
        else:
            tmp = project.refs_dir / f"{r.id}_src.wav"
            _decode_any(r.path, tmp)
            data, _ = load_audio(tmp, mono=True, sr=SR)
            tmp.unlink(missing_ok=True)
        r.duration = len(data) / SR
        save_audio(dst, data, SR, subtype="FLOAT")
        prepared.append(dst)

    ctx.progress(0.75, i18n.t("speaker.compute_reference.3"))
    emb = Embedder(s.embedding_model, _hf_token())
    try:
        vecs = []
        for r, path in zip(refs, prepared):
            data, _ = load_audio(path, mono=True)
            e = emb.embed_regions(data, [(0.0, len(data) / SR)])[0]
            if e is None:
                raise ValueError(i18n.t("speaker.compute_reference.4", name=r.name))
            vecs.append(e)
    finally:
        del emb
        free_gpu()
    vecs_arr = np.stack(vecs)
    weights = np.array([max(r.duration, 0.5) for r in refs])
    centroid = _normalize((vecs_arr * weights[:, None]).sum(0))
    np.savez(project.embedding_path(character), embeddings=vecs_arr, centroid=centroid,
             ids=np.array([r.id for r in refs]), model=np.array(s.embedding_model))
    sims = vecs_arr @ vecs_arr.T
    to_centroid = vecs_arr @ centroid
    ctx.progress(1.0)
    return {"pairwise": sims.tolist(), "to_centroid": to_centroid.tolist()}


def _decode_any(src: str, dst: Path, sr: int = SR, channels: int = 1) -> None:
    """参照音声を wav に変換する。mp3 や動画なども受け付けるので、どの形式でも一度 wav にしてから使う。"""
    from .. import media

    media.run_ffmpeg(["-i", str(src), "-vn", "-ac", str(channels), "-ar", str(sr), "-c:a", "pcm_f32le", str(dst)], 0)


def compute_references(project: Project, characters: list[Character], ctx: TaskContext) -> dict[str, dict]:
    """複数のキャラクターの埋め込みを順に計算する。キャラクターの id ごとに compute_reference の結果を返す。"""
    out = {}
    for k, c in enumerate(characters):
        sub = TaskContext(progress=lambda f, m, k=k: ctx.progress((k + f) / len(characters), f"{c.name} {m}"),
                          log=ctx.log, is_cancelled=lambda: ctx.cancelled)
        out[c.id] = compute_reference(project, c, sub)
    return out


def load_reference(project: Project, character: Character) -> np.ndarray:
    """キャラクターの参照音声の代表の埋め込みを返す。"""
    path = project.embedding_path(character)
    if not path.exists():
        raise FileNotFoundError(i18n.t("speaker.load_reference.1", name=character.name))
    data = np.load(path)
    model = str(data["model"]) if "model" in data else ""
    if model and model != project.settings.embedding_model:
        raise ValueError(i18n.t("speaker.load_reference.2", name=character.name))
    return data["centroid"]


def has_reference(project: Project, character: Character) -> bool:
    """キャラクターの特徴量が、現在の埋め込みモデルで計算済みか。"""
    try:
        load_reference(project, character)
    except (OSError, ValueError, KeyError):
        return False
    return True


# ---------------------------------------------------------------- 工程 3

def _diarize(pipeline, wav: np.ndarray, ctx: TaskContext, base: float, span: float):
    import torch

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        # 長い動画でも中断を待たせないように、話者分離の途中でも止める
        ctx.check()
        if total:
            ctx.progress(base + span * (completed or 0) / total, i18n.t("speaker._diarize.hook.1", step_name=step_name))

    out = pipeline({"waveform": torch.from_numpy(wav[None]), "sample_rate": SR}, hook=hook)
    exclusive = getattr(out, "exclusive_speaker_diarization", out)
    regular = getattr(out, "speaker_diarization", out)
    return exclusive, regular


def character_sims(turns: list[Turn], embs: list[np.ndarray | None], ref: np.ndarray) -> dict[int, tuple[float, float]]:
    """発話ごとの (区間単位, 話者クラスタ単位) の類似度を出す。埋め込みのない発話は含めない。

    区間単位の類似度は、発話そのものの埋め込みと参照音声の類似度。
    話者クラスタ単位の類似度は、話者分離が同じラベルを付けた発話全体の平均埋め込みから出す。

    以前は短い発話を同じラベルの前後とまとめて判定していたが、話者分離が別人に同じラベルを
    付けると、その人の短い台詞まで高い類似度になってしまうのでやめた。短い発話の取りこぼしは、
    区間の組み立てでのヒステリシス判定で補う。
    """
    by_spk: dict[str, list[tuple[np.ndarray, float]]] = {}
    for t, e in zip(turns, embs):
        if e is not None:
            by_spk.setdefault(t.speaker, []).append((e, t.end - t.start))
    cluster_sim = {}
    for spk, items in by_spk.items():
        c = _normalize(sum(e * w for e, w in items) / sum(w for _, w in items))
        cluster_sim[spk] = float(c @ ref)
    out = {}
    for i, (t, e) in enumerate(zip(turns, embs)):
        if e is not None:
            seg = float(e @ ref)
            out[i] = (seg, cluster_sim.get(t.speaker, seg))
    return out


def score_turns(turns: list[Turn], embs: list[np.ndarray | None], ref: np.ndarray,
                segment_weight: float) -> dict[int, tuple[float, float, float]]:
    """1 つの参照音声について、発話ごとの (総合, 区間単位, 話者クラスタ単位) の類似度を出す。

    総合は segment_weight で区間単位と話者クラスタ単位を合わせた値。発話の similarity などにも入れる。
    """
    scores = {}
    for t in turns:
        t.similarity = t.seg_similarity = t.cluster_similarity = None
    for i, (seg, clu) in character_sims(turns, embs, ref).items():
        scores[i] = (segment_weight * seg + (1 - segment_weight) * clu, seg, clu)
        t = turns[i]
        t.similarity, t.seg_similarity, t.cluster_similarity = round(scores[i][0], 4), round(seg, 4), round(clu, 4)
    return scores


def set_character_sims(turns: list[Turn], embs: list[np.ndarray | None], refs: dict[str, np.ndarray]) -> None:
    """全キャラクターの類似度を、発話の sims にキャラクターの id ごとに入れる。"""
    for t in turns:
        t.sims = {}
    for cid, ref in refs.items():
        for i, (seg, clu) in character_sims(turns, embs, ref).items():
            turns[i].sims[cid] = [round(seg, 4), round(clu, 4)]


def turn_scores(turns: list[Turn], character_id: str, segment_weight: float) -> dict[int, tuple[float, float, float]]:
    """保存済みの sims から、1 人のキャラクターについての (総合, 区間単位, 話者クラスタ単位) の類似度を出す。"""
    out = {}
    for i, t in enumerate(turns):
        v = t.sims.get(character_id)
        if v:
            seg, clu = v
            out[i] = (segment_weight * seg + (1 - segment_weight) * clu, seg, clu)
    return out


def turns_for(turns: list[Turn], character_id: str, segment_weight: float) -> list[Turn]:
    """1 人のキャラクターの類似度を similarity などに入れた発話の写しを返す。

    波形の表示と、確認画面で足す区間の境界合わせに使う。類似度を出していない発話は None のままにする。
    """
    scores = turn_scores(turns, character_id, segment_weight)
    out = []
    for i, t in enumerate(turns):
        sc = scores.get(i)
        out.append(replace(t, similarity=round(sc[0], 4) if sc else None, seg_similarity=sc[1] if sc else None,
                           cluster_similarity=sc[2] if sc else None))
    return out


def usable_embeddings(turns: list[Turn], embs: list[np.ndarray | None], min_turn: float) -> list[np.ndarray | None]:
    """判定に使う埋め込み。短すぎる発話は埋め込みが不安定なので使わない。

    埋め込みは短い発話の分も保存しておき、最短の長さの設定はここで当てはめる。設定を変えても埋め込みを
    計算し直さずに済む。
    """
    return [e if e is not None and t.end - t.start >= min_turn else None for t, e in zip(turns, embs)]


def set_neighbor_similarities(turns: list[Turn], embs: list[np.ndarray | None]) -> None:
    """時間順で前後の発話との声の近さを、発話ごとに prev_sim と next_sim に入れる。

    turns と embs は同じ順で、時間順に並んでいること。区間の組み立てで、隣接の判定で加える
    発話が隣の対象の発話と明らかに違う声なら加えないようにするために使う。
    """
    # 埋め込みを出せない短い断片は飛ばし、その向こうの発話と比べる。区間の組み立てでも断片を飛ばして隣を決める
    idx = [k for k, e in enumerate(embs) if e is not None]
    for t in turns:
        t.prev_sim = t.next_sim = None
    for n, k in enumerate(idx):
        if n > 0:
            turns[k].prev_sim = round(float(embs[k] @ embs[idx[n - 1]]), 4)
        if n + 1 < len(idx):
            turns[k].next_sim = round(float(embs[k] @ embs[idx[n + 1]]), 4)


def save_turn_embeddings(project: Project, video: Video, turns: list[Turn], embs: list[np.ndarray | None]) -> None:
    """発話ごとの埋め込みを保存する。埋め込みのない発話の行は NaN にする。"""
    dim = next((len(e) for e in embs if e is not None), 0)
    arr = np.full((len(turns), dim), np.nan, np.float32)
    for k, e in enumerate(embs):
        if e is not None:
            arr[k] = e
    path = project.turn_embeddings_path(video)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("turn_embeddings.tmp.npz")
    np.savez(tmp, embeddings=arr, starts=np.array([t.start for t in turns]), ends=np.array([t.end for t in turns]),
             model=np.array(project.settings.embedding_model))
    os.replace(tmp, path)


def load_turn_embeddings(project: Project, video: Video, turns: list[Turn]) -> list[np.ndarray | None] | None:
    """保存済みの発話ごとの埋め込みを返す。ない、発話が変わった、埋め込みモデルが違う、のどれかなら None。"""
    path = project.turn_embeddings_path(video)
    try:
        data = np.load(path)
        arr, starts, ends = data["embeddings"], data["starts"], data["ends"]
        if (str(data["model"]) != project.settings.embedding_model or len(arr) != len(turns)
                or not np.allclose(starts, [t.start for t in turns], atol=1e-3)
                or not np.allclose(ends, [t.end for t in turns], atol=1e-3)):
            return None
    except (OSError, ValueError, KeyError):
        return None
    return [None if not np.all(np.isfinite(row)) or row.size == 0 else row for row in arr]


def segmenter_params(project: Project, character_id: str | None = None) -> SegmenterParams:
    """区間の組み立ての設定。character_id を渡すと、そのキャラクターの類似度のしきい値を使う。"""
    s = project.settings
    threshold = project.threshold_of(character_id) if character_id else s.similarity_threshold
    return SegmenterParams(threshold=threshold, extend_margin=s.extend_margin,
                           merge_gap=s.merge_gap, min_duration=s.min_duration,
                           max_duration=s.max_duration, pad_start=s.pad_start, pad_end=s.pad_end,
                           split_silence=s.split_silence)


# ---- 複数のキャラクターの判定

OCCUPIED_RATIO = 0.5  # 発話のこの割合以上がほかのキャラクターの区間に入っていれば、その発話は選ばない
MIN_PIECE = 0.2  # ほかのキャラクターと重なる部分を除いて、これより短く残った区間は捨てる
OTHER_CHARACTER_NOTE = "speaker.module.4"


def rival_turns(scores: dict[str, dict[int, tuple[float, float, float]]], character_id: str,
                thresholds: dict[str, float], extend_margin: float) -> set[int]:
    """ほかのキャラクターのほうが似ている発話の番号を返す。character_id の区間には選ばない。

    ほかのキャラクターの類似度が、そのキャラクターのしきい値から延長幅を引いた値以上で、つまり隣の発話として
    選ばれうる水準にあり、しかも character_id より似ていれば、その発話はほかのキャラクターのものとみなす。
    どちらが似ているかは、類似度そのものではなく、それぞれのしきい値からの差で比べる。参照音声によって
    類似度の出方が違い、キャラクターごとにしきい値を変えていても、同じ物差しで比べられる。
    どのキャラクターにも似ていない発話は誰のものともしないので、これまでどおり続きの判定で拾える。
    """
    own = scores.get(character_id, {})
    own_thr = thresholds[character_id]
    out = set()
    for cid, sc in scores.items():
        if cid == character_id:
            continue
        thr = thresholds[cid]
        for i, (total, _, _) in sc.items():
            mine = own[i][0] - own_thr if i in own else float("-inf")
            if total >= thr - max(0.0, extend_margin) and total - thr > mine:
                out.add(i)
    return out


def _overlap(a0: float, a1: float, spans: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for b0, b1 in spans)


def occupied_turns(turns: list[Turn], spans: list[tuple[float, float]]) -> set[int]:
    """ほかのキャラクターの区間に大部分が入っている発話の番号を返す。"""
    return {i for i, t in enumerate(turns)
            if t.end > t.start and _overlap(t.start, t.end, spans) >= OCCUPIED_RATIO * (t.end - t.start)}


def cut_overlaps(segs: list[Segment], spans: list[tuple[float, float]], p: SegmenterParams) -> list[Segment]:
    """spans と重なる部分を区間から除く。区間が 2 つに分かれたら長いほうを残し、短く残りすぎた区間は捨てる。"""
    from .segmenter import SHORT_NOTE

    out = []
    for seg in segs:
        pieces = [(seg.start, seg.end)]
        for b0, b1 in spans:
            if b1 <= seg.start or b0 >= seg.end:
                continue
            pieces = [q for a0, a1 in pieces for q in ((a0, min(a1, b0)), (max(a0, b1), a1)) if q[1] - q[0] > 1e-6]
        if pieces == [(seg.start, seg.end)]:
            out.append(seg)
            continue
        if not pieces:
            continue
        a0, a1 = max(pieces, key=lambda q: q[1] - q[0])
        if a1 - a0 < MIN_PIECE:
            continue
        seg.start, seg.end = round(a0, 3), round(a1, 3)
        notes = i18n.split_notes(seg.note) + [i18n.t(OTHER_CHARACTER_NOTE)]
        if seg.duration < p.min_duration and not i18n.variants(SHORT_NOTE) & set(notes):
            notes.append(i18n.t(SHORT_NOTE))
            seg.included = False
        seg.note = i18n.join_notes(notes)
        out.append(seg)
    return out


def split_shared(segs_by_char: dict[str, list[Segment]]) -> None:
    """同時に作った別々のキャラクターの区間が重なっていれば、重なりの中央で分ける。

    ほかのキャラクターのほうが似ている発話は選ばないので、重なるのは類似度が同じ発話を両方が選んだときか、
    話者ラベルでつないだ断片を両方が選んだときに限られる。
    """
    items = sorted(((s, cid) for cid, segs in segs_by_char.items() for s in segs), key=lambda x: x[0].start)
    for k, (a, ca) in enumerate(items):
        for b, cb in items[k + 1:]:
            if b.start >= a.end:
                break
            if ca != cb and b.start < a.end:
                mid = round((b.start + min(a.end, b.end)) / 2, 3)
                a.end, b.start = mid, mid
    for cid, segs in segs_by_char.items():
        segs_by_char[cid] = [s for s in segs if s.duration >= MIN_PIECE]


def occupied_spans(project: Project, video: Video, exclude: set[str]) -> list[tuple[float, float]]:
    """exclude 以外のキャラクターの、話者抽出が済んでいる区間を返す。採用していない区間も含める。"""
    out = []
    for cid, track in video.tracks.items():
        if cid in exclude or project.find_character(cid) is None or not track.status.get(EXTRACT):
            continue
        out += [(s.start, s.end) for s in track.segments]
    return sorted(out)


def build_character_segments(project: Project, video: Video, turns: list[Turn], rms: np.ndarray, total: float,
                             targets: list[str]) -> dict[str, list[Segment]]:
    """targets のキャラクターの区間を同時に作る。turns には sims を入れておくこと。

    類似度はすべてのキャラクターのものを使い、ほかのキャラクターのほうが似ている発話は選ばない。
    今回作らないキャラクターの区間は、すでに決まったものとして重ならないようにする。後からキャラクターを
    足したときも、それまでのキャラクターの区間を避けて作る。
    """
    s = project.settings
    scores = {c.id: turn_scores(turns, c.id, s.segment_weight) for c in project.characters}
    scores = {cid: sc for cid, sc in scores.items() if sc}
    thresholds = {c.id: project.threshold_of(c.id) for c in project.characters}
    occupied = occupied_spans(project, video, set(targets))
    taken = occupied_turns(turns, occupied)
    out = {}
    for cid in targets:
        blocked = rival_turns(scores, cid, thresholds, s.extend_margin) | taken
        out[cid] = build_segments(turns, scores.get(cid, {}), rms, total, segmenter_params(project, cid), blocked)
    split_shared(out)
    return {cid: cut_overlaps(segs, occupied, segmenter_params(project, cid)) for cid, segs in out.items()}


@functools.lru_cache(maxsize=4)
def _analysis_rms(path: str, mtime_ns: int) -> tuple[np.ndarray, float]:
    data, _ = load_audio(path, mono=True)
    return frame_rms_db(data, SR, hop=FRAME_HOP), len(data) / SR


def fit_manual_span(project: Project, video: Video, character_id: str, start: float, end: float,
                    exclude: int | None, prev_end: float, next_start: float | None) -> tuple[float, float, bool] | None:
    """確認画面で足す区間の境界を、区間の組み立ての設定で整える。

    音の途中にある境界を広げるか縮め、余白を付け、音の小さい位置に寄せる。exclude は区間にする発話の番号で、
    ほかの発話は境界の限界に使う。prev_end と next_start は前後の区間の端で、後ろに区間がなければ
    next_start は None にする。分離後の声がなければ None を返す。
    音量は動画ごとに一度だけ求め、続けて足すときは使い回す。
    """
    path = project.vocals16k_path(video)
    if not path.exists():
        return None
    rms, total = _analysis_rms(str(path), path.stat().st_mtime_ns)
    turns = turns_for(video.turns, character_id, project.settings.segment_weight)
    others = [t for k, t in enumerate(turns) if k != exclude]
    return fit_span(start, end, others, rms, total, segmenter_params(project, character_id), prev_end, next_start)


DIARIZATION_MODELS = [
    ("pyannote/speaker-diarization-community-1", "speaker.module.5"),
    (MOSS_MODEL, "speaker.module.6"),
]
MIN_TURN_LENGTH = 0.05  # これより短い発話は捨てる


class _PyannoteDiarizer:
    """pyannote の話者分離。重なりを除いた発話と、重なりを含めた結果から求めた重なりの印を返す。"""

    def __init__(self, name: str, token: str | None):
        from pyannote.audio import Pipeline

        self.pipeline = Pipeline.from_pretrained(name, token=token or None)
        if self.pipeline is None:
            raise RuntimeError(i18n.t("speaker._PyannoteDiarizer.__init__.1"))
        self.pipeline.to(device())
        for attr in ("embedding_batch_size", "segmentation_batch_size"):
            if hasattr(self.pipeline, attr):
                setattr(self.pipeline, attr, 32)

    def turns(self, wav: np.ndarray, rms: np.ndarray, ctx: TaskContext, base: float, span: float) -> list[Turn]:
        import torch

        with torch.inference_mode():
            exclusive, regular = _diarize(self.pipeline, wav, ctx, base, span)
        overlap = regular.get_overlap() if hasattr(regular, "get_overlap") else None
        turns = []
        for seg, _, spk in exclusive.itertracks(yield_label=True):
            ov = False
            if overlap is not None:
                ov_dur = sum(o.duration for o in overlap.crop(seg, mode="intersection"))
                ov = ov_dur > 0.3 * seg.duration
            turns.append(Turn(start=round(seg.start, 3), end=round(seg.end, 3), speaker=str(spk), overlap=ov))
        return turns

    def close(self) -> None:
        del self.pipeline


class _MossDiarizer:
    """MOSS-Transcribe-Diarize の話者分離。音声を 2 分前後の窓に分けて処理する。moss.py を参照。"""

    def __init__(self, name: str, log):
        self.model = MossModel(name, log)

    def turns(self, wav: np.ndarray, rms: np.ndarray, ctx: TaskContext, base: float, span: float) -> list[Turn]:
        return moss.diarize(self.model, wav, rms, FRAME_HOP, ctx, base, span)

    def close(self) -> None:
        self.model.close()


TEXT_INSIDE = 0.9  # 発話のこの割合以上が区間に入っていれば、その発話の文章を区間の文章に使う
TEXT_OUTSIDE = 0.1  # 区間に入っている割合がこれ以下の発話は、区間に含まれないとみなす


def turn_text_punctuator(project: Project, turns: list[Turn]):
    """発話の文章に句読点を補うためのモデルを返す。文章のある発話がないか、句読点の設定が「付けない」なら None。"""
    from .transcribe import Punctuator

    mode = project.settings.asr_punctuation
    if mode == "off" or not any(t.text for t in turns):
        return None
    return Punctuator(mode)


def texts_from_turns(segs: list[Segment], turns: list[Turn], punctuator=None) -> int:
    """話者分離のモデルが出した発話の文章を、文章が空の区間に入れる。入れた区間の数を返す。

    MOSS-Transcribe-Diarize は話者分離と一緒に文章も出すので、それを使えば文字起こしを省ける。
    区間にかかる発話がどれもほぼ丸ごと区間に入っているときだけ、その文章を時刻順につなげて使う。
    長い区間を分けたときや、境界を縮めたときのように、発話の途中で区間が切れていれば、
    発話の文章のどこまでが区間に入っているかわからないので使わない。その区間は工程 4 で文字起こしする。
    句読点は、文字起こしと同じ設定で補う。
    """
    filled = 0
    ordered = sorted((t for t in turns if t.end > t.start), key=lambda t: t.start)
    for seg in segs:
        if seg.text:
            continue
        parts = []
        for t in ordered:
            if t.start >= seg.end:
                break
            inside = (min(t.end, seg.end) - max(t.start, seg.start)) / (t.end - t.start)
            if inside <= TEXT_OUTSIDE:
                continue
            if inside < TEXT_INSIDE or not t.text:
                parts = []
                break
            parts.append(t.text)
        if parts:
            text = "".join(parts)
            seg.text = punctuator.punctuate(text) if punctuator is not None else text
            seg.asr_logprob = None
            filled += 1
    return filled


def transcribed(segs: list[Segment]) -> bool:
    """採用する区間がすべて文章を持っているか。文字起こしの工程が済んだとみなせるかの判断に使う。"""
    included = [s for s in segs if s.included]
    return bool(included) and all(s.text for s in included)


def _make_diarizer(name: str, token: str | None, log):
    return _MossDiarizer(name, log) if is_moss(name) else _PyannoteDiarizer(name, token)


def needs_diarization(project: Project, video: Video) -> bool:
    """話者分離が必要か。まだしていないか、前回と違う話者分離のモデルを設定していれば必要。"""
    return (not video.status.get(DIARIZE)
            or bool(video.diarization) and video.diarization != project.settings.diarization_model)


def extract_videos(project: Project, jobs: list[tuple[Video, list[str]]], ctx: TaskContext,
                   results: dict | None = None) -> dict[str, tuple[list[Turn], dict[str, list[Segment]], bool]]:
    """話者分離と発話の埋め込みを動画ごとに 1 回だけ行い、全キャラクターを同時に判定して区間を作る。

    jobs は (動画, 区間を作るキャラクターの id の並び) の並び。話者分離は needs_diarization に当たる動画だけで行い、
    それ以外は保存済みの発話を使う。発話の埋め込みは保存しておき、ないときや埋め込みモデルが変わったときだけ
    計算する。後からキャラクターを足したときは、どちらのモデルも読み込まずに判定できる。
    類似度は特徴量を計算したすべてのキャラクターについて出し、ほかのキャラクターのほうが似ている発話は選ばない。

    戻り値は動画の id ごとの (発話, {キャラクターの id: 区間}, 話者分離をしたか)。
    results に辞書を渡すと、済んだ動画から順に書き込む。中断しても、それまでに済んだ動画の結果を残せる。
    """
    s = project.settings
    refs = {c.id: load_reference(project, c) for c in project.characters if has_reference(project, c)}
    if not refs:
        raise ValueError(i18n.t("speaker.extract_videos.1"))
    for v, _ in jobs:
        if not project.vocals16k_path(v).exists():
            raise FileNotFoundError(i18n.t("speaker.extract_videos.2", name=v.name))
    if results is None:
        results = {}
    token = _hf_token()
    diarizer = emb = None
    n = len(jobs)
    try:
        for k, (v, cids) in enumerate(jobs):
            ctx.check()
            skipped = [project.find_character(c).name for c in cids if c not in refs and project.find_character(c)]
            if skipped:
                ctx.log(i18n.t("speaker.extract_videos.3", name=v.name, join=', '.join(skipped)))
            cids = [c for c in cids if c in refs]
            wav, _ = load_audio(project.vocals16k_path(v), mono=True)
            rms = frame_rms_db(wav, SR, hop=FRAME_HOP)
            fresh = needs_diarization(project, v)
            embs = None
            if fresh:
                if diarizer is None:
                    ctx.log(i18n.t("speaker.extract_videos.4", diarization_model=s.diarization_model))
                    diarizer = _make_diarizer(s.diarization_model, token, ctx.log)
                ctx.log(i18n.t("speaker.extract_videos.5", name=v.name))
                turns = diarizer.turns(wav, rms, ctx, k / n, 0.7 / n)
                # 短すぎる発話と、処理対象の範囲の外の発話は扱わない
                turns = [t for t in turns if t.end - t.start >= MIN_TURN_LENGTH and v.in_ranges(t.start, t.end)]
            else:
                # UI が表示している発話を書き換えないように、写しに類似度を入れる
                turns = copy.deepcopy(v.turns)
                embs = load_turn_embeddings(project, v, turns)
            ctx.check()
            ctx.progress((k + 0.7) / n, i18n.t("speaker.extract_videos.6", name=v.name))
            if embs is None:
                if emb is None:
                    ctx.log(i18n.t("speaker.extract_videos.7", embedding_model=s.embedding_model))
                    emb = Embedder(s.embedding_model, token)
                embs = emb.embed_regions(wav, [(t.start, t.end) for t in turns])
                save_turn_embeddings(project, v, turns, embs)
            usable = usable_embeddings(turns, embs, s.min_turn)
            set_neighbor_similarities(turns, usable)
            set_character_sims(turns, usable, refs)
            segs = build_character_segments(project, v, turns, rms, len(wav) / SR, cids)
            punctuator = turn_text_punctuator(project, turns)
            for cid, cs in segs.items():
                name = project.find_character(cid).name
                if not fresh:
                    # 話者分離をやり直していなければ声は同じなので、範囲が変わらなかった区間の文章を引き継ぐ
                    old = {(round(x.start, 1), round(x.end, 1)): x for x in v.segments_of(cid) if x.text}
                    for x in cs:
                        o = old.get((round(x.start, 1), round(x.end, 1)))
                        if o is not None:
                            x.text, x.asr_logprob = o.text, o.asr_logprob
                n_text = texts_from_turns(cs, turns, punctuator) if punctuator is not None or any(t.text for t in turns) else 0
                ctx.log(i18n.t("speaker.extract_videos.8", name=v.name, name2=name, n=len(turns), n2=len(cs))
                        + (i18n.t("speaker.extract_videos.9", n_text=n_text) if n_text else ""))
            results[v.id] = (turns, segs, fresh)
            ctx.video_done(v.id, "extract")
    finally:
        if diarizer is not None:
            diarizer.close()
        del diarizer, emb
        free_gpu()
    ctx.progress(1.0)
    return results

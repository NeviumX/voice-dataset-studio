"""プロジェクトのデータモデルと保存・読み込み。

プロジェクトはフォルダ 1 つにまとまる。

    <project>/project.json      設定と区間データ
    <project>/refs/             参照音声と、キャラクターごとの埋め込み
    <project>/videos/<id>/      動画ごとの中間ファイルと、発話の埋め込み
    <project>/export/           書き出し先の既定値
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
from . import i18n

PROJECT_FILE = "project.json"
FORMAT_VERSION = 2  # 2 からキャラクターごとに参照音声と抽出結果を持つ
LEGACY_CHARACTER_ID = "default"  # 形式 1 の参照音声と区間を移したキャラクターの id

# 動画ごとの工程の状態。話者分離は全キャラクターで共有する
CONVERT, SEPARATE, DIARIZE = "convert", "separate", "diarize"
# キャラクターごとの工程の状態。Track.status のキー
EXTRACT, TRANSCRIBE = "extract", "transcribe"


def char_key(step: str, character_id: str) -> str:
    """キャラクターごとの工程の状態を、動画の状態と同じ 1 つの文字列で表す。Video.get_status で使う。"""
    return f"{step}:{character_id}"


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def _from_dict(cls, data: dict[str, Any]):
    """未知のキーを無視してデータクラスを作る。古い保存形式との互換用。"""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class Settings:
    # 2. wav 化と音量調節
    target_lufs: float = -18.0
    preview_video: str = "original"  # original / slow_seek / always。pipeline/convert.py を参照
    parallel_convert: int = 2  # 同時に wav 化する動画の数
    proxy_height: int = 540
    # 2. 音声分離
    separation_mode: str = "vocals_dialogue"  # vocals / vocals_dialogue / dialogue。pipeline/separate.py を参照
    separation_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    dereverb_model: str = ""
    denoise_model: str = ""
    separation_batch_size: int = 4
    separation_overlap: int = 2
    use_autocast: bool = True
    # 3. 話者抽出
    embedding_model: str = "pyannote/speaker-diarization-community-1"
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    similarity_threshold: float = 0.5  # キャラクターごとのしきい値を決めていないときに使う値
    extend_margin: float = 0.1
    segment_weight: float = 1.0
    min_turn: float = 0.4
    merge_gap: float = 0.6
    min_duration: float = 2.0
    max_duration: float = 20.0
    pad_start: float = 0.12
    pad_end: float = 0.20
    split_silence: float = 0.18
    # 4. 文字起こし
    asr_model: str = "kotoba-tech/kotoba-whisper-v2.2"
    asr_punctuation: str = "fill"  # fill / missing / off。pipeline/transcribe.py を参照
    asr_beam_size: int = 5
    asr_initial_prompt: str = ""
    # 6. 書き出し
    export_dir: str = ""
    export_prefix: str = "clip"
    export_sample_rate: int = 48000
    export_source: str = "vocals"  # vocals / original
    export_lufs: float = -20.0
    export_fade_ms: float = 8.0
    export_split: bool = True  # キャラクターごとにフォルダを分ける。書き出すのが 1 人でも分ける
    export_target: str = "irodori_v5_lora"  # pipeline/metadata.py の出力先の key


@dataclass
class Reference:
    path: str
    name: str = ""
    separate: bool = False
    duration: float = 0.0
    id: str = field(default_factory=_new_id)


@dataclass
class Character:
    """抽出したいキャラクター。参照音声の組と、そこから計算した特徴量を持つ。"""

    name: str
    references: list[Reference] = field(default_factory=list)
    # 3. 話者抽出の類似度のしきい値。None なら設定の similarity_threshold を使う
    threshold: float | None = None
    # 書き出しの設定。speaker_id が空なら名前を使う。caption は区間のキャプションが空のときに使う。
    # Irodori-TTS v5 では、caption を声の主の説明である Voice キャプションに使う。
    # style_caption は v5 の Style キャプションの既定値で、区間の Style キャプションが空のときに使う
    export: bool = True
    speaker_id: str = ""
    caption: str = ""
    style_caption: str = ""
    id: str = field(default_factory=_new_id)

    @property
    def speaker(self) -> str:
        return self.speaker_id.strip() or self.name

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Character":
        c = _from_dict(cls, d)
        c.references = [_from_dict(Reference, r) for r in d.get("references", [])]
        return c


@dataclass
class Turn:
    """話者分離が出した発話区間。抽出前の候補にあたる。"""

    start: float
    end: float
    speaker: str
    # 1 人のキャラクターの参照音声との類似度。保存はせず、sims から speaker.turns_for で作る表示用の値
    similarity: float | None = None
    seg_similarity: float | None = None
    cluster_similarity: float | None = None
    overlap: bool = False
    # キャラクターの id ごとの [区間単位, 話者クラスタ単位] の類似度。埋め込みを出せない発話は空
    sims: dict[str, list[float]] = field(default_factory=dict)
    # 時間順で前と次の発話との声の近さ。埋め込みのコサイン類似度で、出せないときは None
    prev_sim: float | None = None
    next_sim: float | None = None
    # 話者分離のモデルが発話と一緒に出した文章。MOSS-Transcribe-Diarize のときだけ入る
    text: str = ""


@dataclass
class Segment:
    """書き出し対象になる切り抜き区間。"""

    start: float
    end: float
    similarity: float = 0.0
    seg_similarity: float = 0.0
    cluster_similarity: float = 0.0
    speaker: str = ""
    text: str = ""
    caption: str = ""
    # 話し方の説明。Irodori-TTS v5 の Style キャプションに使う。空ならキャラクターの既定値を使う
    style_caption: str = ""
    asr_logprob: float | None = None
    included: bool = True
    reviewed: bool = False
    note: str = ""
    id: str = field(default_factory=_new_id)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def copy(self) -> "Segment":
        return Segment(**asdict(self))


TURN_VIEW_FIELDS = ("similarity", "seg_similarity", "cluster_similarity")


@dataclass
class Track:
    """動画 1 本での、キャラクター 1 人分の抽出結果。"""

    segments: list[Segment] = field(default_factory=list)
    status: dict[str, bool] = field(default_factory=dict)  # EXTRACT と TRANSCRIBE
    edited: bool = False  # 確認画面で区間を編集したか。抽出のやり直しで上書きする前の確認に使う

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Track":
        return cls(segments=[_from_dict(Segment, s) for s in d.get("segments", [])],
                   status=dict(d.get("status", {})), edited=bool(d.get("edited", False)))


@dataclass
class Video:
    path: str
    name: str = ""
    audio_stream: int = 0  # 音声ストリームの番号。ffmpeg の 0:a:N にあたる
    # 音声ストリームごとの説明。番号の順に並ぶ。動画を足したときに調べて残し、開くたびに ffprobe を呼ばずに済ませる
    stream_labels: list[str] = field(default_factory=list)
    channel_mode: str = "stereo"  # stereo / left / right
    av_offset: float = 0.0  # 動画の再生位置 = 音声の時刻 + av_offset
    duration: float = 0.0
    has_video: bool = True
    # 処理対象の範囲。[開始, 終了] の秒数の並びで、空なら動画全体を処理する
    ranges: list[list[float]] = field(default_factory=list)
    status: dict[str, bool] = field(default_factory=dict)  # CONVERT、SEPARATE、DIARIZE
    turns: list[Turn] = field(default_factory=list)
    # 話者分離に使ったモデル。設定のモデルと違えば、次の話者抽出で話者分離をやり直す。空なら不明で、やり直さない
    diarization: str = ""
    tracks: dict[str, Track] = field(default_factory=dict)  # キャラクターの id ごとの抽出結果
    id: str = field(default_factory=_new_id)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for t in d["turns"]:
            for k in TURN_VIEW_FIELDS:
                t.pop(k, None)
        return d

    def track(self, character_id: str) -> Track:
        """キャラクターの抽出結果。まだなければ空の結果を作る。"""
        return self.tracks.setdefault(character_id, Track())

    def segments_of(self, character_id: str) -> list[Segment]:
        t = self.tracks.get(character_id)
        return t.segments if t else []

    def get_status(self, key: str) -> bool:
        """工程の状態。キャラクターごとの工程は char_key で作ったキーで引く。"""
        if ":" in key:
            step, cid = key.split(":", 1)
            t = self.tracks.get(cid)
            return bool(t and t.status.get(step))
        return bool(self.status.get(key))

    def clear_character_status(self) -> None:
        """声が変わったときに、全キャラクターの話者抽出と文字起こしを済んでいないことにする。区間は残す。"""
        for t in self.tracks.values():
            t.status.clear()

    def merged_ranges(self, duration: float | None = None) -> list[tuple[float, float]]:
        """処理対象の範囲を、重なりをまとめて開始順に並べて返す。範囲の指定がなければ空。"""
        out: list[list[float]] = []
        for s, e in sorted((min(a, b), max(a, b)) for a, b in self.ranges):
            if duration is not None:
                s, e = max(0.0, s), min(duration, e)
            if e - s <= 0:
                continue
            if out and s <= out[-1][1]:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([s, e])
        return [(s, e) for s, e in out]

    def in_ranges(self, start: float, end: float, min_ratio: float = 0.5) -> bool:
        """区間が処理対象の範囲に min_ratio 以上重なっているか。範囲の指定がなければ常に True。"""
        ranges = self.merged_ranges()
        if not ranges:
            return True
        overlap = sum(max(0.0, min(end, e) - max(start, s)) for s, e in ranges)
        return overlap >= min_ratio * max(end - start, 1e-6)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Video":
        v = _from_dict(cls, d)
        v.turns = [_from_dict(Turn, t) for t in d.get("turns", [])]
        v.status = dict(d.get("status", {}))
        v.tracks = {k: Track.from_dict(t) for k, t in d.get("tracks", {}).items()}
        if "tracks" not in d:
            v._migrate_legacy(d)
        return v

    def _migrate_legacy(self, d: dict[str, Any]) -> None:
        """形式 1 の動画の区間と類似度を、参照音声を移したキャラクターのものにする。"""
        status = self.status
        self.tracks = {LEGACY_CHARACTER_ID: Track(
            segments=[_from_dict(Segment, s) for s in d.get("segments", [])],
            status={k: True for k in (EXTRACT, TRANSCRIBE) if status.get(k)},
            edited=bool(d.get("edited", False)))}
        if status.pop(EXTRACT, False):
            status[DIARIZE] = True
        status.pop(TRANSCRIBE, None)
        for t in self.turns:
            if t.seg_similarity is not None:
                clu = t.cluster_similarity if t.cluster_similarity is not None else t.seg_similarity
                t.sims = {LEGACY_CHARACTER_ID: [t.seg_similarity, clu]}
            t.similarity = t.seg_similarity = t.cluster_similarity = None


def _migrate_settings(settings: Settings, raw: dict[str, Any]) -> None:
    """古い保存形式の設定を今の形式に直す。"""
    if "separation_mode" not in raw:
        # 分離の方式を選べるようになる前のプロジェクトは、声の分離モデルだけで分離している。
        # 既定値の 2 段構成にすると結果が変わるので、それまでの方式のままにする
        settings.separation_mode = "vocals"
    if raw.get("asr_model") == "kotoba-tech/kotoba-whisper-v2.0-faster":
        # 以前の既定値。認識モデルの重みは v2.2 と同じなので、句読点の付与がある v2.2 に移す
        settings.asr_model = "kotoba-tech/kotoba-whisper-v2.2"
    if "preview_video" not in raw:
        # 以前はプレビュー用の動画を作るかどうかだけを選んでいた。作る設定だった場合は、
        # 元の動画のままでは確認画面での再生が重くなる TS などの動画に限って作り続ける
        settings.preview_video = "slow_seek" if raw.get("make_proxy", True) else "original"
    if "export_target" not in raw:
        # 以前は形式を個別に選んでいた。parquet を書き出していたなら Irodori-TTS 向けとみなす
        formats = raw.get("export_formats")
        parquet = "hf_parquet" in formats if formats is not None else raw.get("export_parquet", True)
        settings.export_target = "irodori_lora" if parquet else "hf_audiofolder"


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.name = self.root.name
        self.settings = Settings()
        self.characters: list[Character] = []
        self.videos: list[Video] = []
        self.dirty = False

    # ---- パス ----
    @property
    def file(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def refs_dir(self) -> Path:
        return self.root / "refs"

    def embedding_path(self, character: Character) -> Path:
        return self.refs_dir / f"embedding_{character.id}.npz"

    def turn_embeddings_path(self, video: Video) -> Path:
        """話者分離の発話ごとの埋め込み。キャラクターを足したときに、話者分離をやり直さずに判定するために残す。"""
        return self.video_dir(video) / "turn_embeddings.npz"

    # ---- キャラクター ----
    def find_character(self, character_id: str) -> Character | None:
        return next((c for c in self.characters if c.id == character_id), None)

    def threshold_of(self, character_id: str) -> float:
        """キャラクターの類似度のしきい値。決めていなければ設定の値を使う。"""
        c = self.find_character(character_id)
        return c.threshold if c is not None and c.threshold is not None else self.settings.similarity_threshold

    def ensure_character(self) -> Character:
        """先頭のキャラクターを返す。1 人もいなければ作る。"""
        if not self.characters:
            self.characters.append(Character(name=self.new_character_name()))
        return self.characters[0]

    def new_character_name(self) -> str:
        names = {c.name for c in self.characters}
        return next(i18n.t("project.Project.new_character_name.1", k=k) for k in range(1, len(names) + 2) if i18n.t("project.Project.new_character_name.1", k=k) not in names)

    def video_dir(self, video: Video) -> Path:
        return self.root / "videos" / video.id

    def audio_path(self, video: Video) -> Path:
        return self.video_dir(video) / "audio.wav"

    def proxy_path(self, video: Video) -> Path:
        return self.video_dir(video) / "proxy.mp4"

    def vocals_path(self, video: Video) -> Path:
        return self.video_dir(video) / "vocals.wav"

    def vocals16k_path(self, video: Video) -> Path:
        return self.video_dir(video) / "vocals_16k.wav"

    def audio16k_path(self, video: Video) -> Path:
        """元の音声の 16kHz モノラル。波形の表示に使う。"""
        return self.video_dir(video) / "audio_16k.wav"

    def default_export_dir(self) -> Path:
        return self.root / "export"

    def find_video(self, video_id: str) -> Video | None:
        return next((v for v in self.videos if v.id == video_id), None)

    # ---- 保存と読み込み ----
    @classmethod
    def create(cls, root: Path) -> "Project":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        p = cls(root)
        p.ensure_character()
        p.save()
        return p

    @classmethod
    def load(cls, root: Path) -> "Project":
        root = Path(root)
        if root.is_file():
            root = root.parent
        data = json.loads((root / PROJECT_FILE).read_text(encoding="utf-8"))
        p = cls(root)
        p.name = data.get("name", root.name)
        p.settings = _from_dict(Settings, data.get("settings", {}))
        _migrate_settings(p.settings, data.get("settings", {}))
        if "characters" in data:
            p.characters = [Character.from_dict(c) for c in data["characters"]]
        else:
            p._migrate_references(data.get("references", []), data.get("settings", {}))
        p.videos = [Video.from_dict(v) for v in data.get("videos", [])]
        return p

    def _migrate_references(self, refs: list[dict[str, Any]], settings: dict[str, Any]) -> None:
        """形式 1 のプロジェクトの参照音声を、プロジェクト名のキャラクター 1 人に移す。

        id を決まった値にして、計算済みの特徴量のファイルと動画ごとの区間も、そのキャラクターのものとして
        使い続ける。書き出しの speaker とキャプションの設定もそのキャラクターに移す。
        """
        c = Character(name=self.name, references=[_from_dict(Reference, r) for r in refs], id=LEGACY_CHARACTER_ID,
                      speaker_id=settings.get("export_speaker_id", ""), caption=settings.get("export_caption", ""))
        self.characters = [c]
        old, new = self.refs_dir / "embedding.npz", self.embedding_path(c)
        if old.exists() and not new.exists():
            os.replace(old, new)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "settings": asdict(self.settings),
            "characters": [asdict(c) for c in self.characters],
            "videos": [v.to_dict() for v in self.videos],
        }

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.file)
        self.dirty = False

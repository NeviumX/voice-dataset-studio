"""話者分離の発話から、書き出し用の切り抜き区間を組み立てる。

処理は次の順に進む。各規則の理由と、実データで決めた値の根拠は docs/segmentation.md にまとめてある。

1. 発話を選ぶ。参照音声との類似度がしきい値以上の発話に加え、その隣で続けて話している発話と、
   音が途切れずに続く短い発話を選ぶ。ほかのキャラクターのものとした発話は選ばない。
2. 選んだ発話のうち、短い間で続くものを 1 つの区間にまとめる。
3. 最大長を超える区間を息継ぎの位置で分ける。
4. 区間の境界を整える。音の途中にある境界は無音まで広げ、広げきれなければ内側の無音まで縮める。
   前後に余白を付け、音量が最も小さい位置に寄せる。
5. 区間ごとに類似度とメモを付け、採用するかを決める。

時刻の単位は秒で、音量は 10ms ごとの RMS を dB にした配列 rms_db で受け取る。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import i18n
from ..project import Segment, Turn

FRAME_HOP = 0.01  # rms_db の 1 フレームの長さ

# 1. 発話を選ぶ
SHORT_TURN = 1.5  # これより短い発話は、隣で続けて話しているかの判定の基準を長さに応じて緩める
SHORT_BONUS = 0.15  # 長さ 0 の発話で基準を緩める最大の幅
NEIGHBOR_MIN_SIM = 0.3  # 隣の対象の発話との声の近さがこれ未満なら、続けて話しているとはみなさない
FRAGMENT_TOLERANCE = 0.1  # 類似度を出せない短い断片を隣とつなげるときに、話者分離の境界のずれとして足す間隔
CONT_MAX_TURN = 2.0  # 音が途切れずに続く発話を続きとして含めるのは、これより短い発話だけ
CONT_MAX_GAP = 0.3  # 対象の発話との間がこれ以下のときだけ、続きかどうかを調べる
CONT_RANGE = 25.0  # 間の音量が、対象の発話の大きい音からこの dB 以内なら途切れていないとみなす
CONT_MARGIN = 10  # 間の音量を調べるときに、間の前後に含めるフレーム数

# 1, 2. 隣とつなげる間隔
# 短い発話や区間は、この長さより短ければ SHORT_MERGE_GAP の間隔まで隣とつなげる。
# 書き出しの「最短の長さ」とは切り離した固定値にしている
SHORT_GAP_TURN = 2.0
SHORT_MERGE_GAP = 1.2

# 3. 長い区間を分ける
SPLIT_RANGE = 30.0  # 区間内の大きい音からこの dB 以上小さければ息継ぎの無音とみなす
SPLIT_FLOOR = 6.0  # 無音の基準は、区間内の最も小さい音からこの dB 上より低くしない
SPLIT_MAX_PAUSE = 0.8  # 息継ぎの長さを分割の位置の評価に使う上限
SPLIT_EDGE = 0.1  # 分けた結果、片方がこれより短くなるなら分けない

# 4. 境界を整える
EDGE_REF = 1.0  # 境界の内側のこの長さの音量を、音の途中かどうかの基準にする
SOUND_RANGE = 30.0  # 基準の大きい音からこの dB 以上小さければ無音とみなす
MAX_EXTEND = 0.5  # 音の途中にある境界を、無音まで広げる最大の長さ
MAX_SHRINK = 1.5  # 広げきれなかった境界を、内側の無音まで縮める最大の長さ。区間の半分までに抑える
SHRINK_SILENCE = 0.05  # 縮めた先として認める無音の最短の長さ
TOUCH = 0.05  # 境界とこの秒数以内で接している発話は、境界の外側にある発話とみなす

# 5. 類似度とメモ。メモの文言のキーで、区間には書いたときの言語の文言が残る
OVERLAP_RATIO = 0.2  # 声の重なりがこの割合を超える区間は採用しない
MID_SOUND_NOTE = "segmenter.module.1"
OVERLAP_NOTE = "segmenter.module.2"
SHORT_NOTE = "segmenter.module.3"


@dataclass
class SegmenterParams:
    threshold: float = 0.5  # 参照音声との類似度のしきい値
    extend_margin: float = 0.1  # 隣で続けて話している発話は、しきい値からこれだけ低くても選ぶ
    merge_gap: float = 0.6  # 選んだ発話どうしを 1 つの区間にまとめる間隔
    min_duration: float = 2.0  # これより短い区間は採用しない
    max_duration: float = 20.0  # これより長い区間は分ける
    pad_start: float = 0.12  # 区間の前に付ける余白
    pad_end: float = 0.20  # 区間の後に付ける余白
    split_silence: float = 0.18  # 分割の位置として認める息継ぎの最短の長さ
    snap_window: float = 0.06  # 余白を付けた境界を、音量が最も小さい位置に寄せる範囲
    guard: float = 0.03  # 別話者の発話との間に必ず空ける時間


@dataclass
class _Span:
    """組み立て途中の区間。turns は区間に含まれる発話の番号。"""

    start: float
    end: float
    turns: list[int]


def _frame(t: float) -> int:
    return int(t / FRAME_HOP)


# ==================================================================== 1. 発話を選ぶ

class _Turns:
    """発話を時刻順に並べ、類似度と合わせて引けるようにする。

    類似度を出せない発話は、短すぎて埋め込みを計算しなかった断片で、scores に含まれない。
    """

    def __init__(self, turns: list[Turn], scores: dict[int, tuple[float, float, float]],
                 blocked: set[int] = frozenset()):
        self.turns = turns
        self.scores = scores
        self.blocked = blocked  # 選ばない発話。ほかのキャラクターのものとした発話
        self.order = sorted(range(len(turns)), key=lambda i: turns[i].start)

    def is_fragment(self, i: int) -> bool:
        return i not in self.scores

    def neighbors(self, k: int, sel: set[int], skip_fragments: bool) -> list[int | None]:
        """時刻順で k 番目の発話の、前と次の発話の番号を返す。

        skip_fragments が True なら、類似度を出せない断片で選ばれてもいないものを飛ばし、その向こうの
        発話を隣とする。話者分離は発話の切れ目に別ラベルの短い断片を出すことがあり、そのせいで
        続けて話している発話どうしが隣どうしでなくなるのを防ぐ。
        """
        out: list[int | None] = []
        for step in (-1, 1):
            m = k + step
            while (skip_fragments and 0 <= m < len(self.order) and self.is_fragment(self.order[m])
                   and self.order[m] not in sel):
                m += step
            out.append(self.order[m] if 0 <= m < len(self.order) else None)
        return out


def _gap_between(t: Turn, o: Turn) -> tuple[float, float]:
    """発話 t と隣の発話 o の間を (前の発話の終わり, 後の発話の始まり) で返す。"""
    return (o.end, t.start) if o.start < t.start else (t.end, o.start)


def _join_gap(p: SegmenterParams, short: bool) -> float:
    """隣とつなげる最大の間隔。短い発話や区間は間隔を広げる。"""
    return max(p.merge_gap, SHORT_MERGE_GAP) if short else p.merge_gap


def _select_by_similarity(tr: _Turns, p: SegmenterParams) -> set[int]:
    """しきい値以上の発話と、その隣で続けて話している発話を選ぶ。

    話者分離は同じ人の声を複数の話者に分け、続けて話している途中で話者が切り替わったことにする
    ことがある。その後半を取りこぼさないように、選んだ発話の隣はしきい値より低くても選ぶ。
    選んだ発話がまた隣を呼ぶので、増えなくなるまで繰り返す。
    """
    turns, scores = tr.turns, tr.scores
    sel = {i for i in tr.order if i in scores and scores[i][0] >= p.threshold and i not in tr.blocked}

    def low(t: Turn) -> float:
        # 短い発話ほど埋め込みが不安定で類似度が低めに出るので、そのぶん基準を緩める
        short = max(0.0, 1.0 - (t.end - t.start) / SHORT_TURN)
        return p.threshold - max(0.0, p.extend_margin) - SHORT_BONUS * short

    def joins(i: int, j: int) -> bool:
        """選ばれていない発話 i が、選んだ隣の発話 j と続けて話しているか。"""
        t, o = turns[i], turns[j]
        fragment = tr.is_fragment(i)
        if fragment:
            # 類似度がないので、話者ラベルが同じことを根拠にする
            if o.speaker != t.speaker:
                return False
            limit = p.merge_gap + FRAGMENT_TOLERANCE
        else:
            # 隣の対象の発話と明らかに違う声なら、続けて話しているとはみなさない
            pair = t.prev_sim if o.start < t.start else t.next_sim
            if pair is not None and pair < NEIGHBOR_MIN_SIM:
                return False
            limit = _join_gap(p, t.end - t.start < SHORT_GAP_TURN)
        a, b = _gap_between(t, o)
        return b - a <= limit + 1e-6

    changed = True
    while changed:
        changed = False
        for k, i in enumerate(tr.order):
            if i in sel or i in tr.blocked:
                continue
            fragment = tr.is_fragment(i)
            if not fragment and scores[i][0] < low(turns[i]):
                continue
            for j in tr.neighbors(k, sel, skip_fragments=not fragment):
                if j is not None and j in sel and joins(i, j):
                    sel.add(i)
                    changed = True
                    break
    return sel


def _select_continuations(tr: _Turns, sel: set[int], rms_db: np.ndarray) -> set[int]:
    """選んだ発話から音が途切れずに続く短い発話を、同じ台詞の続きとして選び、選んだ発話を合わせて返す。

    話者分離は、1 つの台詞の後半を別の話者として切り出すことがある。後半が短いと類似度も低く出るので、
    そのままでは台詞の途中で区間が切れる。別人が話し始めるときはほとんどの場合わずかでも間があくので、
    間がなく音も途切れていなければ、類似度や話者ラベルにかかわらず続きとみなす。
    """
    turns = tr.turns
    sel = set(sel)

    def continues(i: int, j: int) -> bool:
        t, o = turns[i], turns[j]
        a, b = _gap_between(t, o)
        if b - a > CONT_MAX_GAP:
            return False
        lo, hi = _frame(o.start), _frame(o.end)
        if hi <= lo:
            return False
        level = float(np.percentile(rms_db[lo:hi], 90))
        k0, k1 = max(0, _frame(min(a, b)) - CONT_MARGIN), _frame(max(a, b)) + CONT_MARGIN + 1
        return k1 > k0 and float(np.min(rms_db[k0:k1])) > level - CONT_RANGE

    changed = True
    while changed:
        changed = False
        for k, i in enumerate(tr.order):
            if i in sel or i in tr.blocked or tr.is_fragment(i) or turns[i].end - turns[i].start >= CONT_MAX_TURN:
                continue
            for j in tr.neighbors(k, sel, skip_fragments=True):
                if j is not None and j in sel and continues(i, j):
                    sel.add(i)
                    changed = True
                    break
    return sel


# ==================================================================== 2. まとめる

def _blocked(others: list[Turn], a: float, b: float) -> bool:
    """a から b の間に別話者の発話が入り込んでいるか。"""
    return any(o.end > a + TOUCH and o.start < b - TOUCH for o in others)


def _merge(tr: _Turns, selected: list[int], hard_others: list[Turn], p: SegmenterParams) -> list[_Span]:
    """時刻順に並べた選んだ発話を、間が短ければ 1 つの区間にまとめる。

    間に別話者の発話があるときと、まとめると最大長を超えるときはまとめない。
    """
    turns = tr.turns
    spans: list[_Span] = []
    for i in selected:
        t = turns[i]
        if spans:
            g = spans[-1]
            short = g.end - g.start < SHORT_GAP_TURN or t.end - t.start < SHORT_GAP_TURN
            if (t.start - g.end <= _join_gap(p, short) and max(g.end, t.end) - g.start <= p.max_duration
                    and not _blocked(hard_others, g.end, t.start)):
                g.turns.append(i)
                g.end = max(g.end, t.end)
                continue
        spans.append(_Span(t.start, t.end, [i]))
    return spans


# ==================================================================== 3. 分ける

def _silence_runs(rms_db: np.ndarray, i0: int, i1: int, min_len: float) -> list[tuple[int, int]]:
    """フレーム i0 から i1 の中で、min_len 秒以上続く無音を (始まり, 終わり) のフレームで返す。"""
    seg = rms_db[i0:i1]
    if seg.size == 0:
        return []
    thr = max(float(np.percentile(seg, 95)) - SPLIT_RANGE, float(np.min(seg)) + SPLIT_FLOOR)
    runs = []
    k, n = 0, len(seg)
    while k < n:
        if seg[k] >= thr:
            k += 1
            continue
        j = k
        while j < n and seg[j] < thr:
            j += 1
        if (j - k) * FRAME_HOP >= min_len:
            runs.append((i0 + k, i0 + j))
        k = j
    return runs


def _split_point(rms_db: np.ndarray, start: float, end: float, p: SegmenterParams) -> tuple[float, float]:
    """分ける位置を (左側の終わり, 右側の始まり) で返す。

    長い息継ぎほど文の切れ目である可能性が高いので、息継ぎの長さと左右の長さの釣り合いで選ぶ。
    息継ぎがなければ、中央付近で音が最も小さい位置で切る。
    """
    dur = end - start
    min_side = min(p.min_duration, dur / 4)
    best, best_score = None, -1e9
    for a, b in _silence_runs(rms_db, _frame(start), _frame(end), p.split_silence):
        ta, tb = a * FRAME_HOP, b * FRAME_HOP
        left, right = ta - start, end - tb
        if left < min_side or right < min_side:
            continue
        score = 1.0 - abs(left - right) / dur + 2.0 * min(tb - ta, SPLIT_MAX_PAUSE)
        if max(left, right) > p.max_duration:
            score -= 1.0
        if score > best_score:
            best_score, best = score, (ta, tb)
    if best is not None:
        return best
    lo, hi = _frame(start + dur * 0.35), _frame(start + dur * 0.65)
    lo, hi = max(lo, 0), min(max(hi, lo + 1), len(rms_db))
    k = lo + int(np.argmin(rms_db[lo:hi])) if hi > lo else (lo + hi) // 2
    return k * FRAME_HOP, k * FRAME_HOP


def _split_long(spans: list[_Span], tr: _Turns, rms_db: np.ndarray, p: SegmenterParams) -> list[_Span]:
    """最大長を超える区間を、収まるまで繰り返し 2 つに分ける。"""
    turns = tr.turns
    out = []
    stack = list(reversed(spans))
    while stack:
        sp = stack.pop()
        if sp.end - sp.start <= p.max_duration:
            out.append(sp)
            continue
        a, b = _split_point(rms_db, sp.start, sp.end, p)
        if a <= sp.start + SPLIT_EDGE or b >= sp.end - SPLIT_EDGE:
            out.append(sp)
            continue
        stack.append(_Span(b, sp.end, [i for i in sp.turns if turns[i].end > b]))
        stack.append(_Span(sp.start, a, [i for i in sp.turns if turns[i].start < a]))
    out.sort(key=lambda x: x.start)
    return out


# ==================================================================== 4. 境界を整える

def _sound_threshold(rms_db: np.ndarray, lo: float, hi: float) -> float | None:
    """lo から hi の大きい音から SOUND_RANGE dB 下の音量を返す。これより小さければ無音とみなす。"""
    a, b = _frame(max(lo, 0)), min(len(rms_db), _frame(hi) + 1)
    if b <= a:
        return None
    return float(np.percentile(rms_db[a:b], 90)) - SOUND_RANGE


def _outer_frame(t: float, direction: int) -> int:
    """境界 t のすぐ外側のフレーム。direction は外側の向きで、始まりなら -1、終わりなら 1。"""
    k = int(round(t / FRAME_HOP))
    return k - 1 if direction < 0 else k


def _sound_outside(rms_db: np.ndarray, t: float, direction: int, thr: float) -> bool:
    """境界 t のすぐ外側に音が続いているか。"""
    edge = _outer_frame(t, direction)
    return 0 <= edge < len(rms_db) and rms_db[edge] >= thr


def _extend_through_sound(rms_db: np.ndarray, t: float, limit: float, direction: int, thr: float | None) -> float:
    """境界 t のすぐ外側に音が続いていれば、無音になるところまで外側へ広げる。limit より先には行かない。"""
    if thr is None or not _sound_outside(rms_db, t, direction, thr):
        return t
    n = len(rms_db)
    edge = _outer_frame(t, direction)
    stop = _frame(limit)
    while 0 <= edge < n and rms_db[edge] >= thr and (edge > stop if direction < 0 else edge < stop):
        edge += direction
    return (edge + 1) * FRAME_HOP if direction < 0 else edge * FRAME_HOP


def _shrink_to_silence(rms_db: np.ndarray, t: float, limit: float, direction: int,
                       thr: float) -> tuple[float, float] | None:
    """音の途中にある境界 t を、区間の内側にある一番近い無音の向こう端まで縮める。

    direction は内側の向きで、始まりなら 1、終わりなら -1。
    (新しい境界, 無音の外側の端) を返す。外側の端は、余白や吸着で縮めた分に戻らないための限界に使う。
    limit までに SHRINK_SILENCE 秒以上の無音がなければ None を返す。
    """
    n = len(rms_db)
    need = max(1, int(round(SHRINK_SILENCE / FRAME_HOP)))
    k = int(round(t / FRAME_HOP)) - (0 if direction > 0 else 1)
    stop = _frame(limit)
    run = 0
    while 0 <= k < n and (k < stop if direction > 0 else k >= stop):
        if rms_db[k] < thr:
            run += 1
        elif run >= need:
            break
        else:
            run = 0
        k += direction
    if run < need or not (0 <= k < n):
        return None
    # k は無音のあとで音が戻った最初のフレーム
    if direction > 0:
        return k * FRAME_HOP, (k - run) * FRAME_HOP
    return (k + 1) * FRAME_HOP, (k + 1 + run) * FRAME_HOP


def _snap(rms_db: np.ndarray, t: float, lo: float, hi: float) -> float:
    """lo から hi の中で、音量が最も小さい位置を返す。"""
    i0, i1 = _frame(max(lo, 0)), min(_frame(hi) + 1, len(rms_db))
    if i1 <= i0:
        return t
    return (i0 + int(np.argmin(rms_db[i0:i1]))) * FRAME_HOP


@dataclass
class _Edges:
    start: float
    end: float
    mid_sound: bool  # 広げきれずに音の途中にあった境界があるか


def _fix_mid_sound(rms_db: np.ndarray, s: float, e: float, ext_lo: float, ext_hi: float,
                   total: float) -> tuple[float, float, float, float, bool]:
    """音の途中にある境界を、外側の無音まで広げ、広げきれなければ内側の無音まで縮める。

    ext_lo と ext_hi は広げてよい限界で、類似度を出せた別話者の発話と隣の区間の手前。
    (始まり, 終わり, 始まりの下限, 終わりの上限, 音の途中だったか) を返す。
    下限と上限は、縮めたときに余白で縮めた分へ戻らないようにするためのもの。
    """
    s_thr = _sound_threshold(rms_db, s, min(e, s + EDGE_REF))
    s = _extend_through_sound(rms_db, s, max(ext_lo, s - MAX_EXTEND), -1, s_thr)
    e_thr = _sound_threshold(rms_db, max(s, e - EDGE_REF), e)
    e = _extend_through_sound(rms_db, e, min(ext_hi, e + MAX_EXTEND), 1, e_thr)
    mid_sound = False
    floor, ceil = 0.0, total
    if s_thr is not None and _sound_outside(rms_db, s, -1, s_thr):
        mid_sound = True
        r = _shrink_to_silence(rms_db, s, min(s + MAX_SHRINK, (s + e) / 2), 1, s_thr)
        if r is not None:
            s, floor = r
    if e_thr is not None and _sound_outside(rms_db, e, 1, e_thr):
        mid_sound = True
        r = _shrink_to_silence(rms_db, e, max(e - MAX_SHRINK, (s + e) / 2), -1, e_thr)
        if r is not None:
            e, ceil = r
    return s, e, floor, ceil, mid_sound


def _place_edges(sp: _Span, prev_end: float, next_start: float, others: list[Turn], hard_others: list[Turn],
                 rms_db: np.ndarray, total: float, p: SegmenterParams) -> _Edges:
    """区間の最終的な始まりと終わりを決める。

    音の途中の境界を直したあと、前後に余白を付けて、音量が最も小さい位置に寄せる。
    余白は別話者の発話と隣の区間には食い込ませない。広げるときは類似度を出せない断片を越えてよいが、
    余白は断片にも食い込ませない。
    """
    s, e = sp.start, sp.end
    ext_lo = min(s, max([prev_end] + [o.end + p.guard for o in hard_others if o.end <= s + TOUCH]))
    ext_hi = max(e, min([next_start] + [o.start - p.guard for o in hard_others if o.start >= e - TOUCH]))
    s, e, floor, ceil, mid_sound = _fix_mid_sound(rms_db, s, e, ext_lo, ext_hi, total)

    lo = max([ext_lo, floor] + [o.end + p.guard for o in others if o.end <= s + TOUCH])
    hi = min([ext_hi, ceil] + [o.start - p.guard for o in others if o.start >= e - TOUCH])
    lo = max(0.0, min(lo, s))
    hi = min(total, max(hi, e))
    ns = max(lo, s - p.pad_start)
    ne = min(hi, e + p.pad_end)
    ns = _snap(rms_db, ns, max(lo, ns - p.snap_window), min(s, ns + p.snap_window))
    ne = _snap(rms_db, ne, max(e, ne - p.snap_window), min(hi, ne + p.snap_window))
    if ne <= ns:
        ns, ne = s, e
    return _Edges(ns, ne, mid_sound)


def fit_span(start: float, end: float, others: list[Turn], rms_db: np.ndarray, total: float, p: SegmenterParams,
             prev_end: float = 0.0, next_start: float | None = None) -> tuple[float, float, bool]:
    """1 つの範囲の境界を、区間の組み立ての 4 と同じ規則で整える。

    確認画面で発話から区間を手動で足すときに使う。others は区間に含めない発話で、
    類似度を出せた発話は広げる限界に、すべての発話は余白の限界に使う。
    prev_end と next_start は、前後にある区間の端。
    (始まり, 終わり, 境界が音の途中だったか) を返す。
    """
    hard_others = [o for o in others if o.seg_similarity is not None]
    edges = _place_edges(_Span(start, end, []), prev_end, total if next_start is None else next_start,
                         others, hard_others, rms_db, total, p)
    return edges.start, edges.end, edges.mid_sound


# ==================================================================== 5. 類似度とメモ

def _weighted(turns: list[Turn], values: list[float]) -> float:
    """発話の長さで重み付けした平均。"""
    w = np.array([max(t.end - t.start, 1e-3) for t in turns])
    return float(np.sum(w * np.array(values)) / np.sum(w))


def _make_segment(sp: _Span, edges: _Edges, tr: _Turns, p: SegmenterParams) -> Segment:
    """区間に類似度とメモを付ける。声の重なりが多い区間と、短すぎる区間は採用しない。"""
    turns, scores = tr.turns, tr.scores
    ids = [i for i in sp.turns if i in scores]
    sc = [scores[i] for i in ids] or [(0.0, 0.0, 0.0)]
    tt = [turns[i] for i in ids] or [turns[i] for i in sp.turns]
    ns, ne = edges.start, edges.end
    seg = Segment(
        start=round(ns, 3), end=round(ne, 3),
        similarity=round(_weighted(tt, [x[0] for x in sc]), 4),
        seg_similarity=round(_weighted(tt, [x[1] for x in sc]), 4),
        cluster_similarity=round(_weighted(tt, [x[2] for x in sc]), 4),
        speaker=turns[sp.turns[0]].speaker,
    )
    notes = [i18n.t(MID_SOUND_NOTE)] if edges.mid_sound else []
    overlap = sum(max(0.0, min(turns[i].end, ne) - max(turns[i].start, ns)) for i in sp.turns if turns[i].overlap)
    if overlap > OVERLAP_RATIO * (ne - ns):
        notes.append(i18n.t(OVERLAP_NOTE))
        seg.included = False
    if seg.duration < p.min_duration:
        notes.append(i18n.t(SHORT_NOTE))
        seg.included = False
    seg.note = i18n.join_notes(notes)
    return seg


# ==================================================================== 全体

def build_segments(turns: list[Turn], scores: dict[int, tuple[float, float, float]], rms_db: np.ndarray,
                   total: float, p: SegmenterParams, blocked: set[int] = frozenset()) -> list[Segment]:
    """turns と、その番号ごとの (総合, 区間単位, 話者クラスタ単位) の類似度から区間を作る。

    total は音声全体の長さ。類似度を出せない発話は scores に含めない。
    blocked は選ばない発話の番号で、ほかのキャラクターのものとした発話を渡す。選ばない発話は別話者の
    発話と同じ扱いになり、区間はその手前で切れる。
    """
    tr = _Turns(turns, scores, blocked)
    sel = _select_continuations(tr, _select_by_similarity(tr, p), rms_db)
    selected = [i for i in tr.order if i in sel]
    others = [turns[i] for i in tr.order if i not in sel]
    # 類似度を出せた別の発話。類似度のない短い断片は、話者分離が発話の切れ目に出す切れ端であることが
    # 多いので含めない。まとめるときと音の途中の境界を広げるときは、断片を別話者の発話とみなさない
    hard_others = [turns[i] for i in tr.order if i not in sel and i in scores]

    spans = _split_long(_merge(tr, selected, hard_others, p), tr, rms_db, p)
    segs = []
    for k, sp in enumerate(spans):
        prev_end = spans[k - 1].end if k > 0 else 0.0
        next_start = spans[k + 1].start if k + 1 < len(spans) else total
        edges = _place_edges(sp, prev_end, next_start, others, hard_others, rms_db, total, p)
        segs.append(_make_segment(sp, edges, tr, p))
    return segs

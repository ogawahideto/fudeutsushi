#!/usr/bin/env python3
"""fude - 任意のフォントを書道の手書き風フォントに変換する。

  python fude.py 入力.ttf 出力.ttf --style kaisho --preview 見本.png

仕組み: 字形を画像化 → 骨格(中心線)を抽出 → 交差点と角を解析して「画」に分解
      → 筆順の向きを推定し、起筆・送筆・収筆(とめ/はね/はらい)の筆圧を付けて
        斜めの筆先で描き直す → 輪郭を曲線化してフォントに書き戻す
"""
import argparse
import math
import os
import sys
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import freetype
import numpy as np
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont, newTable
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage.measure import find_contours
from skimage.morphology import skeletonize

import hitsujun

PPEM = 320        # 解析用の解像度 (px/em)
SCALE = 2         # 描画は解析の何倍の解像度で行うか
PAD = 48          # 周囲の余白 (解析px)


@dataclass(frozen=True)
class Style:
    weight: float = 1.0      # 線の太さ
    contrast: float = 1.25   # 筆圧の強弱 (0で均一)
    slope: float = 4.0       # 右肩上がりの角度 (度)
    wobble: float = 1.0      # 手の揺れ
    rounding: float = 0.0    # 折れの丸め (行書らしさ)
    dry: float = 0.0         # かすれ
    rough: float = 0.3       # にじみ・紙の凹凸
    seed: int = 1


STYLES = {
    "kaisho": Style(),
    "gyosho": Style(weight=0.95, contrast=1.5, slope=6.5, wobble=1.9,
                    rounding=1.0, dry=0.1, rough=0.35),
    "futofude": Style(weight=1.4, contrast=1.3, slope=5.0, wobble=1.5,
                      rounding=0.4, dry=0.35, rough=0.8),
    "hosofude": Style(weight=0.62, contrast=1.35, slope=4.5, wobble=1.2,
                      rounding=0.3, dry=0.0, rough=0.15),
}


# ---------------------------------------------------------------- 骨格の解析

def unit(v):
    n = math.hypot(v[0], v[1])
    return np.array([v[0] / n, v[1] / n]) if n > 1e-9 else np.zeros(2)


def path_length(p):
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def resample(p, step=1.0):
    """折れ線を等間隔の点列にする。"""
    p = np.asarray(p, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    keep = np.r_[True, d > 1e-9]
    p, s = p[keep], np.r_[0, np.cumsum(d[d > 1e-9])]
    if len(p) < 2:
        return p
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def smooth(p, sigma):
    """両端を固定したまま滑らかにする。"""
    if len(p) < 5 or sigma <= 0:
        return p
    base = np.linspace(p[0], p[-1], len(p))
    d = p - base
    n = min(len(p) - 1, int(4 * sigma) + 1)
    ext = np.r_[-d[n:0:-1], d, -d[-2:-n - 2:-1]]
    return base + gaussian_filter1d(ext, sigma, axis=0)[n:n + len(p)]


class Edge:
    """骨格グラフの辺。a, b は両端の節点番号 (None = 自由端)。"""

    def __init__(self, pts, a, b):
        self.pts, self.a, self.b = np.asarray(pts, float), a, b


def trace_skeleton(skel):
    """1px幅の骨格を (辺のリスト, 節点座標, 閉路のリスト) に分解する。"""
    ys, xs = np.nonzero(skel)
    pix = set(zip(xs.tolist(), ys.tolist()))

    def nbrs(p):
        x, y = p
        out = [q for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if q in pix]
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = (x + dx, y + dy)
            # 縦横でつながる場合、斜めの近道は数えない
            if q in pix and (x + dx, y) not in pix and (x, y + dy) not in pix:
                out.append(q)
        return out

    nb = {p: nbrs(p) for p in pix}
    node_of, nodes = {}, []
    for p in sorted(pix):
        if len(nb[p]) >= 3 and p not in node_of:
            idx, stack, members = len(nodes), [p], []
            node_of[p] = idx
            while stack:
                q = stack.pop()
                members.append(q)
                for r in nb[q]:
                    if len(nb[r]) >= 3 and r not in node_of:
                        node_of[r] = idx
                        stack.append(r)
            nodes.append(np.mean(members, axis=0))

    edges, seen = [], set()

    def walk(prev, cur):
        path = [cur]
        while True:
            seen.add(cur)
            nxt = [q for q in nb[cur] if q != prev and (q in node_of or q not in seen)]
            if not nxt:
                return path, None
            hit = [q for q in nxt if q in node_of]
            if hit:
                return path, node_of[hit[0]]
            prev, cur = cur, nxt[0]
            path.append(cur)

    for p in sorted(node_of):
        for q in nb[p]:
            if q not in node_of and q not in seen:
                path, end = walk(p, q)
                a = node_of[p]
                pts = [nodes[a]] + path + ([nodes[end]] if end is not None else [])
                edges.append(Edge(pts, a, end))
    for p in sorted(pix):
        if p in seen or p in node_of:
            continue
        if len(nb[p]) == 0:
            seen.add(p)
            edges.append(Edge([p, p], None, None))
        elif len(nb[p]) == 1:
            path, _ = walk(None, p)
            edges.append(Edge(path, None, None))
    loops = []
    for p in sorted(pix):
        if p not in seen and p not in node_of:
            path, _ = walk(nb[p][0], p)
            loops.append(np.array(path + [p], float))
    return edges, nodes, loops


@dataclass
class Path:
    pts: np.ndarray
    free: tuple            # 始端・終端が自由端か (False = 他の画に接する)
    closed: bool = False


def extract_paths(mask):
    """字形画像を、交差点を貫く「画」の候補に分解する。"""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    skel = skeletonize(mask)
    edges, nodes, loops = trace_skeleton(skel)
    h, w = mask.shape

    def radius(p):
        x, y = int(round(p[0])), int(round(p[1]))
        return max(1.0, float(dt[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max(initial=0)))

    # 太さに由来するヒゲを除去
    rad = [radius(n) for n in nodes]
    ends = {}
    for e in edges:
        for n in (e.a, e.b):
            if n is not None:
                ends[n] = ends.get(n, 0) + 1
    stubs = {}
    kept = []
    sy, sx = np.nonzero(skel)
    med = float(np.median(dt[sy, sx])) if len(sy) else 1.0

    def is_spur(e, n):
        L = path_length(e.pts)
        if L >= 1.55 * rad[n]:
            return False
        # 本物の短い突き出し (草かんむりの上端など) は先の方まで太さを保つ。
        # 角へ伸びるヒゲは先に向かって細くなる
        q = e.pts if e.b is None else e.pts[::-1]
        return L < 0.75 * rad[n] or radius(q[int(0.65 * (len(q) - 1))]) < 0.85 * med

    for e in edges:
        n = e.a if e.b is None else (e.b if e.a is None else None)
        if n is not None and is_spur(e, n):
            stubs.setdefault(n, []).append(e)
        else:
            kept.append(e)
    for n, st in stubs.items():
        if ends[n] == len(st):          # 節点の枝が全てヒゲ = 点。最長の対を残す
            st.sort(key=lambda e: -path_length(e.pts))
            a, b = st[0], st[1]
            kept.append(Edge(np.r_[a.pts[::-1], b.pts[1:]], None, None))
    edges = kept

    # 近接した節点 (太い線の交差は2つの三叉路に割れる) を1つにまとめる
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    rest = []
    for e in edges:
        if (e.a is not None and e.b is not None and e.a != e.b
                and path_length(e.pts) < 1.35 * max(rad[e.a], rad[e.b])):
            parent[find(e.a)] = find(e.b)
        else:
            rest.append(e)
    edges = rest
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(find(i), []).append(i)
    center = {g: np.mean([nodes[i] for i in m], axis=0) for g, m in groups.items()}
    grad = {g: max(rad[i] for i in m) for g, m in groups.items()}

    # 節点付近は骨格が歪むので切り落とし、外側の向きを測る
    half = []                      # half[i] = 辺端 (edge, side)
    at = {}
    for k, e in enumerate(edges):
        e.a = None if e.a is None else find(e.a)
        e.b = None if e.b is None else find(e.b)
        p = resample(e.pts)
        L = len(p) - 1
        ca = int(min(1.15 * grad[e.a], 0.35 * L)) if e.a is not None else 0
        cb = int(min(1.15 * grad[e.b], 0.35 * L)) if e.b is not None else 0
        e.pts = p[ca:len(p) - cb]
        for side, n in ((0, e.a), (1, e.b)):
            if n is not None:
                q = e.pts if side == 0 else e.pts[::-1]
                m = min(len(q) - 1, int(2.5 * grad[n]) + 2)
                at.setdefault(n, []).append((k, side, unit(q[m] - q[0])))

    # ヒゲを除いた結果、枝が1本だけになった節点は自由端
    for n, hs in list(at.items()):
        if len(hs) == 1:
            k, side, _ = hs[0]
            e = edges[k]
            if side == 0:
                e.pts, e.a = np.r_[center[n][None], e.pts], None
            else:
                e.pts, e.b = np.r_[e.pts, center[n][None]], None
            del at[n]

    # まっすぐ通り抜ける辺どうしを対にする
    link = {}
    for n, hs in at.items():
        cand = []
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                dev = math.degrees(math.acos(np.clip(-hs[i][2] @ hs[j][2], -1, 1)))
                if dev < 42 or len(hs) == 2:
                    cand.append((dev, i, j))
        used = set()
        for dev, i, j in sorted(cand):
            if i in used or j in used:
                continue
            used |= {i, j}
            a, b = hs[i][:2], hs[j][:2]
            link[a], link[b] = b, a

    paths, done = [], set()

    def follow(k, side):
        """辺kを side 側から入って、つながる限りたどる。"""
        chain, start = [], k
        closed = False
        while True:
            e = edges[k]
            done.add(k)
            chain.append(e.pts if side == 0 else e.pts[::-1])
            out = (k, 1 - side)
            if out not in link:
                n = e.b if side == 0 else e.a
                break
            k, side = link[out]
            if k in done:
                closed, n = k == start, None
                break
        return chain, n, closed

    def emit(k, side):
        e = edges[k]
        n0 = e.a if side == 0 else e.b
        chain, n1, closed = follow(k, side)
        pts = np.concatenate(chain)
        if closed:
            pts = np.r_[pts, pts[:1]]
        else:
            if n0 is not None:
                pts = np.r_[center[n0][None], pts]
            if n1 is not None:
                pts = np.r_[pts, center[n1][None]]
        paths.append(Path(resample(pts), (n0 is None, n1 is None), closed))

    for k in range(len(edges)):
        for side in (0, 1):
            if k not in done and (k, side) not in link:
                emit(k, side)
    for k in range(len(edges)):
        if k not in done:
            emit(k, 0)
    paths += [Path(resample(l), (True, True), True) for l in loops]

    # 自由端: 端の歪みを切り、まっすぐ輪郭まで延長する
    def fix_end(p):
        L = len(p) - 1
        if L < 4:
            return p
        cut = int(min(1.1 * radius(p[int(0.7 * L)]), 0.25 * L))
        q = p[:len(p) - cut]
        m = min(len(q) - 1, max(3, int(1.5 * radius(q[-1]))))
        d = unit(q[-1] - q[-1 - m])
        x = q[-1].copy()
        for _ in range(80):
            y = x + d
            i, j = int(round(y[1])), int(round(y[0]))
            if not (0 <= i < h and 0 <= j < w and mask[i, j]):
                break
            x = y
        back = 0.45 * radius(q[-1])
        t = max(0.0, np.hypot(*(x - q[-1])) - back)
        return np.r_[q, (q[-1] + d * t)[None]]

    for p in paths:
        if not p.closed:
            if p.free[1]:
                p.pts = fix_end(p.pts)
            if p.free[0]:
                p.pts = fix_end(p.pts[::-1])[::-1]
            p.pts = resample(p.pts)
    return paths, dt


# ---------------------------------------------------------------- 画の組み立て

@dataclass
class Seg:
    pts: np.ndarray
    width: float
    start: str       # free / joint(他の画に接する) / fold(折れ) / corner
    end: str
    hook: bool = False
    std: str = ""    # 手本で決まる画の種類 (dot/rise/tome/harai/hane)。空なら形から推定


def find_corners(p, r, closed):
    """鋭く曲がる点の添字を返す。"""
    n = len(p) - 1
    k = max(3, int(round(1.5 * r)))
    if n < 2 * k + 2:
        return []
    if closed:
        q = p[:-1]
        i = np.arange(n)
        a, c, b = q[(i - k) % n], q, q[(i + k) % n]
    else:
        i = np.arange(k, n - k + 1)
        a, c, b = p[i - k], p[i], p[i + k]
    u, v = c - a, b - c
    ang = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0],
                                       (u * v).sum(1))))
    out = []
    for j in np.argsort(-ang):
        if ang[j] < 52:
            break
        idx = int(i[j])
        gap = [min(abs(idx - o), n - abs(idx - o)) if closed else abs(idx - o) for o in out]
        if all(g > 1.6 * k for g in gap):
            out.append(idx)
    return sorted(out)


def sharpen(a, b, r):
    """骨格で丸まった角を、両側の直線の交点に戻す。"""
    k = int(1.2 * r)
    ka, kb = min(k, len(a) // 3), min(k, len(b) // 3)
    a2, b2 = a[:len(a) - ka], b[kb:]
    corner = a[-1]
    if len(a2) > 3 and len(b2) > 3:
        m = max(3, int(2 * r))
        da = unit(a2[-1] - a2[max(0, len(a2) - 1 - m)])
        db = unit(b2[min(len(b2) - 1, m)] - b2[0])
        det = da[0] * db[1] - da[1] * db[0]
        if abs(det) > 0.3:
            d = b2[0] - a2[-1]
            x = a2[-1] + da * (d[0] * db[1] - d[1] * db[0]) / det
            if np.hypot(*(x - corner)) < 2.0 * r:
                corner = x
    return resample(np.r_[a2, corner[None]]), resample(np.r_[corner[None], b2])


def heading(p, em, top):
    """書く向きの尤度。正なら p の並び順のまま、負なら逆向き。"""
    d = p[-1] - p[0]
    dx, dy = d
    if dx * dy < 0 and abs(dy) < 0.6 * abs(dx) and abs(dy) > 0.12 * abs(dx):
        # 右上-左下に寝た線: 字の上部なら左払い (千の1画目)、他は右への跳ね上げ
        if p[:, 1].mean() < top + 0.22 * em and abs(dx) < 0.6 * em:
            return dy
        return dx
    return dx * 0.55 + dy


def flick_dir(path, paths, r, em):
    """縦画の下端から出る短い枝 (「に」の左下など) は、はね上げとみなす。"""
    L = path_length(path.pts)
    if path.free[0] == path.free[1] or L > 0.24 * em:
        return 0
    sgn = 1 if path.free[1] else -1
    q = path.pts[::sgn]
    if q[-1, 1] > q[0, 1] - 0.6 * L or q[-1, 0] < q[0, 0]:
        return 0
    for o in paths:
        if o is path or o.closed or path_length(o.pts) < 1.8 * L:
            continue
        # e: 縦画を下端から上へたどった点列。その下寄りに枝の根元があるか
        e = o.pts if o.pts[0, 1] > o.pts[-1, 1] else o.pts[::-1]
        near = np.hypot(*(e - q[0]).T)
        j = int(near.argmin())
        d = e[min(len(e) - 1, j + int(L))] - e[j]
        if near[j] < 2.2 * r and j < min(0.22 * em, 0.35 * len(e)) and d[1] < -2 * abs(d[0]):
            return sgn
    return 0


def match_standard(paths, std):
    """かな・数字の経路を標準の書き方の手本と照合する。{経路番号: Trace}"""
    if not std or not paths:
        return {}
    ch, kind = std
    pts = [p.pts for p in paths]
    skip = hitsujun.marks(pts, [all(p.free) for p in paths], kind)
    if kind == "゛" and len(skip) < 2 or kind == "゜" and not skip:
        return {}
    body = [i for i in range(len(paths)) if i not in skip and len(pts[i]) > 1]
    if not body:
        return {}
    return dict(zip(body, hitsujun.align(ch, [pts[i] for i in body])))


def switches(tr, n, r):
    """手本の画または向きが途中で変わる点。両側に十分な長さがある所だけを返す。"""
    key = tr.stroke * 2 + (tr.sign > 0)
    out, prev = [], 0
    for c in np.flatnonzero(np.diff(key)) + 1:
        if c - prev > 3 * r and n - c > 3 * r:
            out.append(int(c))
            prev = c
    return out


def std_kind(tr, a, b, sign, whole, em, L):
    """経路の a..b の部分に、手本から画の種類を与える。"""
    end = b if sign > 0 else a
    code = tr.codes[int(tr.stroke[end])]
    if whole and code[0] == "T":
        return "rise"
    if whole and code[0] == "D" and L < 0.42 * em:
        return "dot"
    if tr.pos[end] < 0.65:
        return "tome"
    return {"r": "harai", "h": "hane"}.get(code[1], "tome")


def kanji_dir(path, paths, em, top):
    """漢字の右上-左下の画の向きを、周りの画との位置関係から決める。

    (向き, 種類) を返す。向きは +1 = 並び順のまま、-1 = 逆、0 = 判断しない。
    """
    def rising(p):
        """右上-左下の線なら (左端x, 右端x, 上端y, 下端y, 傾き)。"""
        a, b = (p[0], p[-1]) if p[0, 0] <= p[-1, 0] else (p[-1], p[0])
        w, h = b[0] - a[0], a[1] - b[1]
        if h <= 0 or w <= 0 or np.hypot(w, h) < 0.86 * path_length(p):
            return None
        return a[0], b[0], b[1], a[1], h / w

    me = rising(path.pts)
    if me is None:
        return 0, ""
    x0, x1, y0, y1, k = me
    to_right = 1 if path.pts[0, 0] <= path.pts[-1, 0] else -1
    L = path_length(path.pts)
    left = min(p.pts[:, 0].min() for p in paths)
    others = [o for o in paths if o is not path and not o.closed and len(o.pts) > 1]
    core = path.pts[len(path.pts) // 5: -(len(path.pts) // 5) or None]
    crossed = any(np.hypot(*(core[:, None] - o.pts[None, ::2]).T).min() < 0.02 * em
                  for o in others)
    free = {True: path.free[1], False: path.free[0]}
    right_free, left_free = free[to_right > 0], free[to_right < 0]

    if left_free and 0.3 < k < 4 and L < 0.45 * em:
        for o in others:                # 氵・冫・求: 真上に右下向きの点があれば払い上げ
            a, b = o.pts[0], o.pts[-1]
            if a[1] > b[1]:
                a, b = b, a
            w, h, lo = b[0] - a[0], b[1] - a[1], path_length(o.pts)
            if (any(o.free) and w > 0.25 * h > 0 and h > 0.2 * w and 0.35 * L < lo < 1.4 * L
                    and lo < 0.3 * em and -0.03 * em < y0 - b[1] < (0.34 if x1 < left + 0.3 * em else 0.24) * em
                    and min(x1, b[0]) - max(x0, a[0]) > 0.5 * min(x1 - x0, w)):
                if right_free and all(o.free):
                    return to_right, "rise"
                return 0, ""            # 兆・羽など、縦画に接する払い上げ
    if left_free and k > 0.25 and not crossed:
        same = 0                        # 彡・豕: 平行な左払いが重なる
        for o in others:
            q = rising(o.pts)
            if (q and q[4] > 0.25 and 0.5 < q[4] / k < 2 and 0.45 < path_length(o.pts) / L < 2.2
                    and o.free[0 if o.pts[0, 0] <= o.pts[-1, 0] else 1]
                    and all(o.free) == right_free
                    and min(x1, q[1]) - max(x0, q[0]) > 0.5 * min(x1 - x0, q[1] - q[0])
                    and abs((q[2] + q[3]) - (y0 + y1)) < 0.8 * em):
                same += 1
        if same >= (2 if right_free else 1):
            return -to_right, "harai"
    if left_free and k > 0.25 and not crossed and L < 0.45 * em:
        for o in others:                # 貝・糸の下など: 右側の点と「ハ」の形に開く
            a, b = o.pts[0], o.pts[-1]
            if a[1] > b[1]:
                a, b = b, a
            if (b[0] - a[0] > 0.4 * (b[1] - a[1]) > 0 and b[1] - a[1] > 0.25 * (b[0] - a[0])
                    and 0 < a[0] - x1 < 0.35 * em and abs(a[1] - y0) < 0.1 * em
                    and abs(b[1] - y1) < 0.1 * em and path_length(o.pts) < 0.45 * em):
                return -to_right, "harai"
    if right_free and not left_free and 0.3 < k < 1.6 and 0.12 * em < L < 0.5 * em:
        return -to_right, "harai"       # 北・比・化: 縦画の右から左下へ払う
    if right_free and k > 0.08 and (y0 + y1) / 2 < top + 0.14 * em and 0.6 * em <= x1 - x0 < 0.92 * em:
        flat = []                       # 千・手・毛: 他の横画より明らかに傾いた一番上の画
        for o in others:
            d = o.pts[-1] - o.pts[0]
            if abs(d[0]) > 0.25 * em and abs(d[1]) < 0.3 * abs(d[0]):
                flat.append(-d[1] / d[0])
        if flat and k > np.median(flat) + 0.07:
            return -to_right, "harai"
    return 0, ""


def build_strokes(paths, dt, em, std=None, kanji=False):
    """経路を、筆の動きの順に並んだ Seg の連なり (=1画) にする。"""
    top = min((p.pts[:, 1].min() for p in paths), default=0)
    strokes = []
    traces = match_standard(paths, std)
    for num, path in enumerate(paths):
        tr = traces.get(num)
        p = path.pts
        if len(p) < 2:                  # 骨格が1点に縮む丸い点 (ピリオドなど)
            p = p[0] + np.array([[-0.5, -0.5], [0.5, 0.5]])
            path = Path(p, (True, True))
        xi = np.clip(np.rint(p).astype(int), 0, [dt.shape[1] - 1, dt.shape[0] - 1])
        r = max(1.0, float(np.median(dt[xi[:, 1], xi[:, 0]])))
        closed = path.closed
        cs = find_corners(p, r, closed)

        if closed and not cs:           # 丸: 上から反時計回りに一筆
            q = p[:-1]
            area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))
            if area > 0:
                q = q[::-1]
                tr = tr and hitsujun.flip(tr)
            first = int(np.argmin(q[:, 1] - 0.3 * q[:, 0]))
            if tr:                      # 手本の書き始めに最も近い点から
                if tr.sign[:-1].sum() < 0:
                    q, tr = q[::-1], hitsujun.flip(tr)
                first = int(np.argmin(tr.pos[:-1] + tr.err[:-1]))
            q = np.roll(q, -first, axis=0)
            m = min(len(q) // 6, int(1.2 * r))
            q = np.r_[q, q[:m + 1]]
            strokes.append([Seg(smooth(q, 0.8 * r), 2 * r, "free", "free")])
            continue
        if tr and not closed:           # 角がなくても、別の画に移る所で切る
            for c in switches(tr, len(p), r):
                near = [abs(c - k) for k in cs]
                if not near or min(near) > 2.5 * r:
                    cs = sorted(cs + [c])
        if closed:
            tr = tr and hitsujun.roll(tr, cs[0])
            p = np.r_[p[cs[0]:-1], p[:cs[0] + 1]]
            cs = [c - cs[0] for c in cs] + [len(p) - 1]
            cuts = cs
        else:
            cuts = [0] + cs + [len(p) - 1]

        spans = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
        parts = [p[a:b + 1] for a, b in spans]
        m = len(parts)
        for i in range(m - 1 if not closed else m):
            j = (i + 1) % m
            if i != j:
                parts[i], parts[j] = sharpen(parts[i], parts[j], r)
        parts = [smooth(q, 0.9 * r) for q in parts]

        def width(q):
            t = q[len(q) // 5: max(len(q) // 5 + 1, len(q) - len(q) // 5)]
            ij = np.clip(np.rint(t).astype(int), 0, [dt.shape[1] - 1, dt.shape[0] - 1])
            v = 2 * float(np.median(dt[ij[:, 1], ij[:, 0]]))
            return v if 0.4 * r < v < 4 * r else 2 * r

        head = [heading(q, em, top) for q in parts]
        # 手本と照合できた部分は、手本の向きと画の区切りに従う
        sid, sure = [None] * m, [False] * m
        if tr:
            for i, (a, b) in enumerate(spans):
                c = slice(a + (b - a) // 6, b + 1 - (b - a) // 6)
                vote = float(tr.sign[c].mean())
                sure[i] = bool(np.median(tr.err[c]) < 0.2 and abs(vote) > 0.3)
                if sure[i]:
                    sid[i] = int(np.bincount(tr.stroke[c]).argmax())
                    head[i] = math.copysign(1, vote)
        forced = ""
        if kanji and m == 1 and not closed:
            sgn, forced = kanji_dir(path, paths, em, top)
            head[0] = sgn or head[0]
        flick = (m == 1 and not closed and not sure[0] and not forced) and flick_dir(path, paths, r, em)
        if flick:
            head[0] = flick
        length = [path_length(q) for q in parts]
        hook = [bool(flick)] * m
        if not closed and m >= 2:       # 画の末端の短い折返し = はね
            for i, nb, sgn, free in ((m - 1, m - 2, 1, path.free[1]),
                                     (0, 1, -1, path.free[0])):
                if (free and length[i] < 0.5 * length[nb] and length[i] < 0.24 * em
                        and head[nb] * sgn > 0):
                    d = (parts[i][-1] - parts[i][0]) * sgn
                    if d[1] < 0.35 * abs(d[0]) and (d[0] < 0 or d[1] < 0):
                        hook[i], head[i] = True, sgn

        def seg(i, s, e):
            q = parts[i] if head[i] >= 0 else parts[i][::-1]
            kind = forced
            if sure[i]:
                whole = m == 1 and list(tr.codes[sid[i]])[0] in "DT"
                kind = std_kind(tr, *spans[i], head[i], whole, em, path_length(q))
            return Seg(q, width(q), s, e, hook[i], kind)

        # 隣と向きがそろっていれば続け書き、ぶつかる角は画を分ける
        def boundary(i, at_end):
            """parts[i] の並び順での端の種類。"""
            j = i + 1 if at_end else i - 1
            if closed:
                j %= m
            if not 0 <= j < m or j == i:
                return "free" if path.free[1 if at_end else 0] else "joint"
            if (head[i] >= 0) != (head[j] >= 0):
                return "corner"
            if sure[i] and sure[j]:
                return "fold" if sid[i] == sid[j] else "corner"
            # 左下の角で、続く横画の先も角なら (口の最終画) 別の画にする
            first, second = (i, j) if at_end == (head[i] >= 0) else (j, i)
            k = second + (1 if head[second] >= 0 else -1)
            if closed:
                k %= m
            d1 = parts[first][-1] - parts[first][0]
            if (0 <= k < m and (head[k] >= 0) != (head[second] >= 0)
                    and abs(d1[1]) > abs(d1[0])):
                return "corner"
            return "fold"

        segs = []
        for i in range(m):
            s, e = boundary(i, False), boundary(i, True)
            segs.append(seg(i, s, e) if head[i] >= 0 else seg(i, e, s))
        run = []
        runs = []
        for i in range(m):
            run.append(i)
            nxt = i + 1 if i + 1 < m else None
            if nxt is None or boundary(i, True) != "fold":
                runs.append(run)
                run = []
        if closed and len(runs) > 1 and boundary(m - 1, True) == "fold":
            runs[0] = runs.pop() + runs[0]
        for run in runs:
            order = run if head[run[0]] >= 0 else run[::-1]
            strokes.append([segs[i] for i in order])
    return strokes


# ---------------------------------------------------------------- 筆の描画

def bump(x, c=0.0, w=0.75):
    return np.exp(-((x - c) / w) ** 2)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def classify(s, em, bbox):
    d = s.pts[-1] - s.pts[0]
    L = path_length(s.pts)
    ang = math.degrees(math.atan2(d[1], d[0]))      # 0=右 90=下 180=左
    straight = np.hypot(*d) / max(L, 1e-6)
    if s.hook:
        return "hane"
    if s.std in ("dot", "rise"):
        return s.std
    if L < 2.6 * s.width and L < 0.2 * em and s.start == s.end == "free":
        return "dot"
    if s.std == "harai" and s.end == "free":
        if straight >= 0.86 and 68 <= ang <= 180:
            return "hidari"
        return "migi" if straight >= 0.86 and 17 <= ang < 68 else "curve"
    if s.std == "hane" and s.end == "free":
        if straight < 0.86:
            return "curve"                          # 角を作らず丸く回るはね
        if ang > 110 or ang < -150:
            return "hidari"
        if -80 < ang < -14:
            return "rise"
    if s.std:                                       # とめる画
        return "yoko" if straight >= 0.86 and -40 < ang < 17 else (
            "tate" if straight >= 0.86 and 68 <= ang <= 100 else "naname")
    if straight < 0.86:
        return "curve"
    if -40 < ang < 17:
        return "rise" if ang < -14 and s.end == "free" and L < 0.4 * em else "yoko"
    if 100 < ang <= 180 and s.end == "free":
        return "hidari"
    if 17 <= ang < 68 and s.end == "free" and L > 0.2 * em:
        return "migi"
    if 68 <= ang <= 100:
        x0, y0, x1, y1 = bbox
        mid = abs(s.pts[:, 0].mean() - (x0 + x1) / 2) < 0.13 * em
        if (s.end == "free" and L > 0.55 * em and mid and s.pts[-1, 1] > y1 - 0.06 * em):
            return "kenshin"
        return "tate"
    return "naname"


def pressure(s, kind, contrast):
    """画に沿った筆圧 (線幅の倍率)。"""
    p = s.pts
    ds = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    L = max(ds[-1], 1e-6)
    t, a, b = ds / L, ds / s.width, (L - ds) / s.width
    tan = np.gradient(p, axis=0)
    tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
    down = gaussian_filter1d(np.abs(tan[:, 1]), 3, mode="nearest")
    f = 0.74 + 0.28 * down                          # 横は細く縦は太く
    press_in = {"free": 1.0, "corner": 0.7, "fold": 0.45, "joint": 0.0}[s.start]
    press_out = {"free": 1.0, "corner": 0.45, "fold": 0.45, "joint": 0.0}[s.end]
    if kind == "dot":
        f = 0.45 + 0.8 * ease(t / 0.75) - 0.1 * ease((t - 0.85) / 0.15)
    elif kind == "hane":
        f = 1.05 * (1 - t) ** 0.8 + 0.06
    elif kind == "rise":
        f = 1.15 * (1 - t ** 1.4) + 0.08
    elif kind == "hidari":
        f = (f + 0.2 * press_in * bump(a)) * (1 - t ** 2.4) + 0.05
    elif kind == "migi":
        f = 0.5 + 0.85 * ease(t / 0.8)
        f = f * (1 - ease((t - 0.78) / 0.22) ** 0.8) + 0.05
        f = f + 0.12 * press_in * bump(a)
    elif kind == "kenshin":
        f = f + 0.2 * press_in * bump(a) - 0.08 * np.sin(np.pi * t)
        f = f * (1 - np.clip((t - 0.6) / 0.4, 0, 1) ** 1.7) + 0.05
    else:
        waist = 0.12 if kind in ("yoko", "tate") else 0.05
        f = f + 0.24 * press_in * bump(a) - waist * np.sin(np.pi * t)
        if kind == "curve" and s.end == "free":     # かな・欧文の抜き
            n = min(4.5, 0.45 * L / s.width)
            f = f * (0.22 + 0.78 * ease(b / n))
        else:
            f = f + (0.34 if kind == "yoko" else 0.2) * press_out * bump(b, 0.25)
    return np.maximum(0.05, 1 + (f - 1) * contrast if contrast <= 1 else f ** contrast)


def noise_field(rng, x, y, em, amp, wave=0.55):
    """滑らかな変位場。全ての画を同じ場で動かすので接点が離れない。"""
    out = np.zeros(np.shape(x))
    for _ in range(4):
        th, ph = rng.uniform(0, 2 * np.pi, 2)
        k = 2 * np.pi / (em * wave * rng.uniform(0.8, 1.8))
        out = out + np.sin(k * (np.cos(th) * x + np.sin(th) * y) + ph)
    return out * amp / 2


def render(strokes, shape, em, st, rng, cjk, gain):
    h, w = shape[0] * SCALE, shape[1] * SCALE
    img = np.zeros((h, w), np.uint8)
    allp = np.concatenate([s.pts for k in strokes for s in k])
    bbox = (*allp.min(0), *allp.max(0))
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    slope = math.tan(math.radians(st.slope)) if cjk else 0.0
    slant = 0.0 if cjk else 0.09 * min(2.0, st.slope / 4)
    seeds = rng.integers(0, 2 ** 31, 2)
    amp = 0.0065 * em * st.wobble

    # 線の太い細いは残しつつ、明朝体の極端な細線は太らせる
    lens = np.array([path_length(s.pts) for k in strokes for s in k])
    wid = np.array([s.width for k in strokes for s in k])
    ref = float(np.average(wid, weights=lens + 1))
    th = math.radians(48)                           # 穂先の傾き
    c0 = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    nib = np.c_[np.cos(c0), 0.62 * np.sin(c0)] @ np.array(
        [[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])

    for stroke in strokes:
        P, W, ink = [], [], rng.uniform(0.94, 1.06)
        for s in stroke:
            s.width = ref ** 0.55 * s.width ** 0.45
            kind = classify(s, em, bbox)
            f = pressure(s, kind, st.contrast)
            p = s.pts.copy()
            L = path_length(p)
            t = np.linspace(0, 1, len(p))[:, None]
            d = unit(p[-1] - p[0])
            nrm = np.array([d[1], -d[0]])           # 進行方向の左 (横画なら上)
            if kind == "yoko":
                p += nrm * L * 0.018 * st.wobble * np.sin(np.pi * t)
            elif kind == "hidari":
                p -= nrm * L * 0.03 * np.sin(np.pi * t)
            elif kind == "migi":                    # 払いの先を水平に流す
                p -= nrm * L * 0.035 * np.sin(np.pi * t)
                p[:, 0] += 0.05 * L * ease((t[:, 0] - 0.75) / 0.25)
            elif kind == "hane" and d[0] < 0 and d[1] > -0.5:
                p[:, 1] -= 0.42 * L * t[:, 0] ** 1.3    # 左上へ跳ね上げる
            if len(P):
                p, f = p[1:], f[1:]
            P.append(p)
            W.append(f * s.width * ink)
        brk = np.cumsum([len(p) for p in P])[:-1]
        P, W = np.concatenate(P), np.concatenate(W)
        if len(brk):
            W = gaussian_filter1d(W, 0.25 * ref, mode="nearest")
            if st.rounding:
                P = smooth(P, 0.5 * ref * st.rounding)
        W = W * st.weight * gain
        x = P[:, 0] + noise_field(np.random.default_rng(seeds[0]), P[:, 0], P[:, 1], em, amp)
        y = P[:, 1] + noise_field(np.random.default_rng(seeds[1]), P[:, 0], P[:, 1], em, amp)
        y = y - slope * (x - cx)
        x = x - slant * (y - cy)
        P = np.c_[x, y]

        # 筆先の楕円を連続して押し、隣どうしの凸包で隙間なく塗る
        layer = np.zeros_like(img)
        hull = (P[:, None] + 0.56 * W[:, None, None] * nib[None]) * SCALE + SCALE / 2 - 0.5
        q = np.rint(hull * 16).astype(np.int32)
        if len(q) == 1:
            cv2.fillConvexPoly(layer, q[0], 255, cv2.LINE_AA, 4)
        for i in range(0, len(q) - 1):
            poly = cv2.convexHull(np.r_[q[i], q[i + 1]])
            cv2.fillConvexPoly(layer, poly, 255, cv2.LINE_AA, 4)
        if st.dry > 0:
            dry_brush(layer, P, W, em, st.dry, rng)
        np.maximum(img, layer, out=img)
    return img


def dry_brush(layer, P, W, em, amount, rng):
    """長い画の後半に、毛筋に沿った白いかすれを入れる。"""
    L = path_length(P)
    if L < 0.3 * em or len(P) < 12:
        return
    tan = np.gradient(gaussian_filter1d(P, 3, axis=0, mode="nearest"), axis=0)
    tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
    nrm = np.c_[tan[:, 1], -tan[:, 0]]
    n = len(P)
    for _ in range(rng.poisson(amount * 10 * min(1.5, L / (0.6 * em)))):
        u = rng.uniform(-0.42, 0.42)
        c = rng.beta(3.2, 2.0) * n
        ln = rng.uniform(0.06, 0.22) * em
        i0, i1 = int(max(0.2 * n, c - ln / 2)), int(min(0.97 * n, c + ln / 2))
        if i1 - i0 < 6:
            continue
        i = np.arange(i0, i1)
        t = np.linspace(0, 1, len(i))
        th = np.sin(np.pi * t) ** 0.7 * rng.uniform(0.025, 0.075) * W[i]
        th *= 0.8 + 0.3 * np.sin(t * rng.uniform(8, 25) + rng.uniform(0, 6))
        mid = P[i] + nrm[i] * (u * W[i])[:, None]
        poly = np.r_[mid + nrm[i] * th[:, None], (mid - nrm[i] * th[:, None])[::-1]]
        cv2.fillPoly(layer, [np.rint((poly * SCALE + SCALE / 2 - 0.5) * 16).astype(np.int32)],
                     0, cv2.LINE_AA, 4)


# ---------------------------------------------------------------- 輪郭化

@lru_cache(maxsize=1)
def paper_noise():
    """紙の凹凸。1枚だけ作り、字ごとにずらして使う。"""
    g = np.random.default_rng(0)
    n, n2 = (gaussian_filter(g.standard_normal((1024, 1024)).astype(np.float32), s, mode="wrap")
             for s in (2.6, 9))
    return 0.13 * n / n.std() + 0.10 * n2 / n2.std()


def outline(img, st, rng, em):
    """画像 → [(x, y, on_curve)] の輪郭リスト (画像座標)。"""
    x0, y0, bw, bh = cv2.boundingRect(img)
    if bw == 0:
        return []
    x0, y0 = x0 - 6, y0 - 6
    img = np.pad(img[y0 + 6:y0 + 6 + bh, x0 + 6:x0 + 6 + bw], 6)
    f = cv2.GaussianBlur(img.astype(np.float32) / 255, (0, 0), 1.0)
    if st.rough > 0:
        oy, ox = rng.integers(0, 1024, 2)
        n = paper_noise()[(np.arange(f.shape[0]) + oy)[:, None] % 1024,
                          (np.arange(f.shape[1]) + ox) % 1024]
        f = f + st.rough * n * (f > 0.02) * (f < 0.98)
    out = []
    for c in find_contours(f, 0.5):
        c = c[:, ::-1] + (x0, y0)
        x, y = c[:-1].T
        if len(c) < 8 or abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2 < 14:
            continue
        q = gaussian_filter1d(c[:-1], 1.0, axis=0, mode="wrap")
        a = cv2.approxPolyDP(q.astype(np.float32)[:, None], 0.45, True)[:, 0].astype(float)
        if len(a) < 3:
            continue
        u, v = a - np.roll(a, 1, 0), np.roll(a, -1, 0) - a
        turn = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0],
                                            (u * v).sum(1))))
        # 緩い点は制御点(Bスプライン)、鋭い点は曲線上の角として残す
        out.append([(px, py, bool(tn > 55)) for (px, py), tn in zip(a, turn)])
    return out


KEEP_RANGES = ((0x2500, 0x259F), (0x25A0, 0x25A9), (0x2800, 0x28FF), (0xE000, 0xF8FF),
               (0x1F000, 0x1FAFF))


def is_cjk(cp):
    return cp is not None and (0x2E80 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF
                               or 0xAC00 <= cp <= 0xD7AF or 0x20000 <= cp <= 0x3FFFF
                               or 0xFF66 <= cp <= 0xFF9D)


def is_kanji(cp):
    return cp is not None and (0x3400 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF
                               or 0x20000 <= cp <= 0x3FFFF)


class Converter:
    def __init__(self, path, style, gain=1.0):
        self.face = freetype.Face(path)
        self.face.set_pixel_sizes(PPEM, PPEM)
        self.upem = self.face.units_per_EM
        self.style, self.gain = style, gain

    def bitmap(self, gid):
        """字形のマスクと、マスク(0,0)のフォント座標(px)を返す。"""
        self.face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING
                             | freetype.FT_LOAD_NO_BITMAP)
        g = self.face.glyph
        b = g.bitmap
        if b.width == 0 or b.rows == 0:
            return None
        a = np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch)[:, :b.width]
        return np.pad(a > 127, PAD), g.bitmap_left - PAD, g.bitmap_top + PAD

    def stroke_width(self, gid):
        got = self.bitmap(gid)
        if got is None or not got[0].any():
            return None
        dt = cv2.distanceTransform(got[0].astype(np.uint8), cv2.DIST_L2, 5)
        return 2 * float(np.median(dt[skeletonize(got[0])])) / PPEM

    def convert(self, gid, cp, like=None):
        """輪郭のリスト(フォント座標)。None なら元の字形のまま。"""
        if cp is not None and any(a <= cp <= b for a, b in KEEP_RANGES):
            return None
        got = self.bitmap(gid)
        if got is None or got[0].sum() < 12:
            return None
        mask, left, top = got
        st = self.style
        rng = np.random.default_rng([st.seed, zlib.crc32(b"%d" % (cp or gid + 0x200000))])
        paths, dt = extract_paths(mask)
        total = sum(path_length(p.pts) for p in paths)
        thick = 2 * float(dt.max())
        if not paths or (thick > 0.3 * PPEM and total < 3 * thick):
            return None                             # ■●など、線ではない図形
        strokes = build_strokes(paths, dt, PPEM, hitsujun.lookup(cp or like),
                                is_kanji(cp or like))
        cjk = is_cjk(cp) or (cp is None and self.face.glyph.advance.x >= 0.95 * 64 * PPEM)
        # 画の混んだ字は、つぶれないよう太らせ方を抑える
        ys, xs = np.nonzero(mask)
        area = max(np.ptp(xs) + 1, 0.4 * PPEM) * max(np.ptp(ys) + 1, 0.4 * PPEM)
        dens = len(xs) / area
        g = self.gain * st.weight
        g = min(g, math.sqrt(g * max(min(g, 1.0), 0.43 / dens)))
        img = render(strokes, mask.shape, PPEM, st, rng, cjk, g / st.weight)
        k = self.upem / PPEM
        res = []
        for c in outline(img, st, rng, PPEM):
            res.append([(round(((x + 0.5) / SCALE + left) * k),
                         round((top - (y + 0.5) / SCALE) * k), on) for x, y, on in c])
        return res or None


_conv = None


def _init(path, style, gain):
    global _conv
    cv2.setNumThreads(1)
    _conv = Converter(path, style, gain)


def _work(job):
    gid, cp, like = job
    try:
        return gid, _conv.convert(gid, cp, like), None
    except Exception as e:                          # 1字の失敗で全体を止めない
        return gid, None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- フォント入出力

def load_font(path, index, wght):
    with open(path, "rb") as f:
        ttc = f.read(4) == b"ttcf"
    if ttc:
        font = TTCollection(path).fonts[index]
    else:
        font = TTFont(path)
    if "fvar" in font:
        from fontTools.varLib import instancer
        loc = {a.axisTag: a.defaultValue for a in font["fvar"].axes}
        for a in font["fvar"].axes:
            if a.axisTag == "wght":
                loc["wght"] = min(max(wght, a.minValue), a.maxValue)
        font = instancer.instantiateVariableFont(font, loc)
    if not {"glyf", "CFF ", "CFF2"} & set(font.keys()):
        sys.exit("エラー: 輪郭を持たないフォント(ビットマップ専用など)は変換できません。")
    return font


def charset(name, cmap):
    if name == "all":
        return None
    keep = set(range(0x20, 0x7F)) | set(range(0x3000, 0x3100)) | set(range(0xFF01, 0xFF5F))
    if name in ("jis1", "jis2"):
        rows = list(range(1, 9)) + list(range(16, 48 if name == "jis1" else 85))
        for r in rows:
            for c in range(1, 95):
                try:
                    keep.add(ord(bytes([r + 0xA0, c + 0xA0]).decode("euc_jp")))
                except UnicodeDecodeError:
                    pass
    return keep & set(cmap)


def subset(font, unicodes):
    from fontTools import subset as ss
    o = ss.Options()
    o.layout_features = ["*"]
    o.name_IDs = ["*"]
    o.name_languages = ["*"]
    o.notdef_outline = True
    o.hinting = False
    o.drop_tables += ["DSIG"]
    s = ss.Subsetter(o)
    s.populate(unicodes=unicodes)
    s.subset(font)


def rename(font, family, family_ja=None, credit=None, about=None):
    """名前を付け替える。元の著作権・商標・ライセンスの表示 (0, 7, 13, 14) は必ず残す。

    製作者・デザイナー名と URL (8, 9, 11, 12) は、元の作者がこの改変版を作った、
    または推奨したように見えるので外し、改変版であることを説明 (10) に書く。
    """
    name = font["name"]
    origin = name.getBestFamilyName() or "an existing font"
    ps = "".join(c for c in family if 33 <= ord(c) < 127 and c not in "[](){}<>/%")
    ps = (ps or "FudeFont")[:50]
    name.names = [r for r in name.names if r.nameID in (0, 7, 13, 14)]
    if credit:
        old = [r for r in name.names if r.nameID == 0]
        for r in old:
            r.string = f"{r.toUnicode().strip()} {credit}"
        if not old:
            name.setName(credit, 0, 3, 1, 0x409)
    about = about or (f"Modified version of {origin}, redrawn in a brush style with fude. "
                      "Not made or endorsed by the authors of the original font.")
    for nid, val in ((1, family), (2, "Regular"), (3, f"fude;{ps}"), (4, family),
                     (5, "Version 1.000"), (6, f"{ps}-Regular"), (10, about)):
        name.setName(val, nid, 3, 1, 0x409)
    ja = family_ja or (None if family.isascii() else family)
    if ja:
        for nid, val in ((1, ja), (2, "Regular"), (4, ja)):
            name.setName(val, nid, 3, 1, 0x411)
    font["OS/2"].achVendID = "NONE"


def variants(font, rev):
    """文字コードのない異体の字形 (縦組み用・半角・ルビなど) → 元の文字コード。"""
    out = {}
    if "GSUB" not in font or not font["GSUB"].table.LookupList:
        return out
    table = font["GSUB"].table
    skip = set()                                    # 分数・丸数字などは形が別物
    for f in table.FeatureList.FeatureRecord if table.FeatureList else ():
        if f.FeatureTag not in ("vert", "hkna", "vkna", "ruby", "hwid", "pwid", "fwid", "pkna",
                                "twid", "qwid", "tnum", "pnum", "lnum"):
            skip |= set(f.Feature.LookupListIndex)
    for i, lk in enumerate(table.LookupList.Lookup):
        for st in lk.SubTable if i not in skip else ():
            st = getattr(st, "ExtSubTable", st)
            if st.LookupType == 1:
                for a, b in st.mapping.items():
                    if a in rev and b not in rev and rev[a] != 0x30FC:   # 縦のーは向きが違う
                        out.setdefault(b, rev[a])
    return out


def write_font(font, results, out):
    order = font.getGlyphOrder()
    gs = font.getGlyphSet()
    from fontTools.pens.cu2quPen import Cu2QuPen
    glyphs = {}
    for gid, gname in enumerate(order):
        cs = results.get(gid)
        pen = TTGlyphPen(None)
        if cs is None:                              # 元の字形 (合成は展開)
            from fontTools.pens.recordingPen import DecomposingRecordingPen
            rec = DecomposingRecordingPen(gs)
            gs[gname].draw(rec)
            rec.replay(Cu2QuPen(pen, font["head"].unitsPerEm / 1000, reverse_direction=False))
        else:
            for c in cs:
                on = next((i for i, q in enumerate(c) if q[2]), None)
                if on is None:
                    pen.qCurveTo(*[(x, y) for x, y, _ in c], None)
                else:
                    c = c[on:] + c[:on]
                    pen.moveTo(c[0][:2])
                    buf = []
                    for x, y, o in c[1:] + c[:1]:
                        buf.append((x, y))
                        if o:
                            pen.qCurveTo(*buf) if len(buf) > 1 else pen.lineTo(buf[0])
                            buf = []
                pen.closePath()
        glyphs[gname] = pen.glyph()

    old_top = {}
    if "vmtx" in font and "VORG" not in font and "glyf" in font:
        for g in order:
            old_top[g] = font["vmtx"][g][1] + getattr(font["glyf"][g], "yMax", 0)
    elif "vmtx" in font and "VORG" in font:
        for g in order:
            old_top[g] = font["VORG"][g]

    for t in ("CFF ", "CFF2", "VORG", "fpgm", "prep", "cvt ", "gasp", "hdmx", "VDMX", "LTSH",
              "DSIG", "EBDT", "EBLC", "EBSC", "CBDT", "CBLC", "sbix", "SVG ", "COLR", "CPAL",
              "kern" if "GPOS" in font else "DSIG", "FFTM", "PfEd", "meta", "STAT", "avar",
              "MVAR", "HVAR", "VVAR"):
        if t in font:
            del font[t]
    font.sfntVersion = "\0\1\0\0"
    font["loca"] = newTable("loca")
    font["glyf"] = g = newTable("glyf")
    g.glyphs, g.glyphOrder = glyphs, order
    m = font["maxp"] = newTable("maxp")
    m.tableVersion = 0x00010000
    m.numGlyphs = len(order)
    for k in ("maxPoints", "maxContours", "maxCompositePoints", "maxCompositeContours",
              "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements",
              "maxComponentDepth"):
        setattr(m, k, 0)
    m.maxZones = 1
    for gname, gl in glyphs.items():
        gl.recalcBounds(g)
        font["hmtx"][gname] = (font["hmtx"][gname][0], getattr(gl, "xMin", 0))
        if gname in old_top:
            font["vmtx"][gname] = (font["vmtx"][gname][0],
                                   old_top[gname] - getattr(gl, "yMax", 0))
    font["head"].flags &= ~0b11100              # ヒント依存の指定を解除
    font["head"].glyphDataFormat = 0
    font["post"].formatType = 3.0
    ext = os.path.splitext(out)[1].lower()
    font.flavor = {".woff": "woff", ".woff2": "woff2"}.get(ext)
    font.save(out)


def preview(src_bytes_path, out_path, text, png):
    from PIL import Image, ImageDraw, ImageFont
    size, pad = 150, 50
    tmp = None
    if out_path.lower().endswith((".woff", ".woff2")):
        f = TTFont(out_path)
        f.flavor = None
        tmp = tempfile.NamedTemporaryFile(suffix=".ttf", delete=False).name
        f.save(tmp)
    try:
        a = ImageFont.truetype(src_bytes_path, size // 3)
        b = ImageFont.truetype(tmp or out_path, size)
        lines = text.split("\n")
        w = int(max(b.getlength(t) for t in lines)) + pad * 2
        row = int(size * 1.75)
        im = Image.new("RGB", (w, row * len(lines) + pad), "#f7f3e8")
        d = ImageDraw.Draw(im)
        for i, t in enumerate(lines):
            y = pad // 2 + i * row
            d.text((pad, y + size // 3), t, font=a, fill="#a09888", anchor="ls")
            d.text((pad, y + size * 1.4), t, font=b, fill="#16130f", anchor="ls")
        im.save(png)
    finally:
        if tmp:
            os.unlink(tmp)


def main(argv=None):
    ap = argparse.ArgumentParser(description="任意のフォントを書道の手書き風に変換します。",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="TTF / OTF / TTC / WOFF / WOFF2 (可変フォント可)")
    ap.add_argument("output", help="出力先 (.ttf / .woff / .woff2)")
    ap.add_argument("--style", choices=STYLES, default="kaisho",
                    help="kaisho=楷書風 gyosho=行書風 futofude=太筆 hosofude=細筆")
    for k, h in (("weight", "線の太さの倍率"), ("contrast", "筆圧の強弱"),
                 ("slope", "右肩上がりの角度(度)"), ("wobble", "手の揺れ"),
                 ("rounding", "折れの丸み"), ("dry", "かすれ"), ("rough", "にじみ")):
        ap.add_argument("--" + k, type=float, default=argparse.SUPPRESS,
                        help=h + " (省略時は --style の値)")
    ap.add_argument("--follow", type=float, default=0.75,
                    help="元の太さへの連動 (1=元の細さ・太さを残す 0=同じ太さにそろえる)")
    ap.add_argument("--seed", type=int, default=1, help="乱数の種。変えると揺れ方が変わる")
    ap.add_argument("--charset", choices=("all", "kana", "jis1", "jis2"), default="all",
                    help="収録文字。kana=英数かな jis1=+第一水準漢字 jis2=+第二水準漢字")
    ap.add_argument("--chars", help="この文字だけを変換・収録する (試し書きに便利)")
    ap.add_argument("--name", help="フォント名 (省略時は 元の名前に依らない 'Fude ...')")
    ap.add_argument("--name-ja", help="日本語環境で表示するフォント名")
    ap.add_argument("--credit", help="元の著作権表示の後ろに足す、改変者の著作権表示")
    ap.add_argument("--about", help="フォントの説明 (省略時は 改変版であることを英語で書く)")
    ap.add_argument("--wght", type=float, default=400, help="可変フォントの元の太さ")
    ap.add_argument("--index", type=int, default=0, help="TTC内のフォント番号")
    ap.add_argument("--preview", metavar="PNG", help="変換前後の見本画像を保存")
    ap.add_argument("--text", default="永字八法 春夏秋冬\nいろはにほへと 書道\nカタカナ Brush 123",
                    help="見本の文 (\\n で改行)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="並列数")
    a = ap.parse_args(argv)

    if os.path.abspath(a.input) == os.path.abspath(a.output):
        ap.error("入力と出力に同じファイルは指定できません")
    if not a.output.lower().endswith((".ttf", ".woff", ".woff2")):
        ap.error("出力の拡張子は .ttf / .woff / .woff2 にしてください")
    style = replace(STYLES[a.style], seed=a.seed,
                    **{k: v for k, v in vars(a).items()
                       if k in Style.__dataclass_fields__ and k != "seed"})
    text = a.text.replace("\\n", "\n")

    font = load_font(a.input, a.index, a.wght)
    if font["OS/2"].fsType & 0x0002:
        print("注意: このフォントは埋め込み・改変を制限する設定です。ライセンスを確認してください。",
              file=sys.stderr)
    lic = font["name"].getDebugName(13) or font["name"].getDebugName(14)
    print("元フォント:", font["name"].getDebugName(4))
    print("ライセンス:", (lic or "記載なし (配布元で確認してください)").strip()[:200])

    cmap = font.getBestCmap() or {}
    want = set(map(ord, a.chars)) & set(cmap) if a.chars else charset(a.charset, cmap)
    if want is not None:
        if not want:
            sys.exit("エラー: 指定した文字がこのフォントにありません。")
        subset(font, want)
    if a.preview:
        have = font.getBestCmap() or {}
        lost = {c for c in text if c not in "\n " and ord(c) not in have}
        if a.chars and "--text" not in (argv or sys.argv):
            text = "\n".join(a.chars[i:i + 10] for i in range(0, len(a.chars), 10))
        elif lost:
            text = "".join(c for c in text if c not in lost)

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src.ttf")
        font.flavor = None
        font.save(src)
        font = TTFont(src)
        order = font.getGlyphOrder()
        rev = {}
        for cp, g in sorted((font.getBestCmap() or {}).items()):
            if g not in rev or is_cjk(cp) and not is_cjk(rev[g]):
                rev[g] = cp
        like = variants(font, rev)
        jobs = [(i, rev.get(g), like.get(g)) for i, g in enumerate(order) if i > 0]

        # 普通の太さ (0.073em) を基準に、元の太さとの差をどこまで残すかを follow で決める
        conv = Converter(src, style)
        probe = [j for j in jobs if j[1] and chr(j[1]).isalnum()] or jobs
        ws = [conv.stroke_width(j[0]) for j in probe[::max(1, len(probe) // 60)]]
        ws = [x for x in ws if x]
        med = float(np.median(ws)) if ws else 0.07
        gain = float(np.clip(1.25 * (0.073 / med) ** (1 - a.follow), 0.6, 2.2))

        results, errors = {}, []
        with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(src, style, gain)) as ex:
            for n, (gid, cs, err) in enumerate(ex.map(_work, jobs, chunksize=16), 1):
                results[gid] = cs
                if err:
                    errors.append((order[gid], err))
                if n % 50 == 0 or n == len(jobs):
                    print(f"\r変換中 {n}/{len(jobs)}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        rename(font, a.name or f"Fude {a.style.capitalize()}", a.name_ja, a.credit, a.about)
        write_font(font, results, a.output)
        if a.preview:
            preview(src, a.output, text, a.preview)
    if errors:
        print(f"警告: {len(errors)} 字は変換に失敗し元の字形のままです。例: {errors[:3]}",
              file=sys.stderr)
    print(f"完了: {a.output} ({len(jobs)} 字形)")


if __name__ == "__main__":
    main()

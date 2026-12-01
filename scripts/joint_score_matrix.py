# -*- coding: utf-8 -*-
"""
joint_score_matrix.py — 多玩法联合反解比分矩阵引擎 (v29)

设计主张
--------
体彩的胜平负 / 竞彩让球 / 总进球 / 正确比分 不是 4 份独立信息，而是
**同一张比分联合分布的 4 种边缘投影**。庄家为不被套利，必须让它们大致自洽。
反过来：给定这些赔率，可以反解出庄家心里那张完整的 8x8 比分概率表。

比"读最低赔"强在：
  1. 单格赔率受热度/流动性污染；联合反解用全部约束，单点噪声被稀释
  2. 正确比分只开 31 格，总进球覆盖 0~7+，让球给净胜球——交叉可推出未开售格
  3. 玩法间不自洽程度本身是信号：矛盾大=定价未定型或某处故意错价

算法：迭代比例拟合（IPF，Sinkhorn 式交替投影）
  1. 先验：双泊松 + Dixon-Coles 低分修正，λ 由方向概率与期望总球二分解出
  2. 轮流对每个玩法做比例缩放 P <- P*(目标边缘/当前边缘) 后归一，
     等价于概率单纯形上的交替 KL 投影，收敛到近似满足全部约束的分布
  3. 记录各玩法残差 -> 自洽性诊断
"""
from __future__ import annotations

import math
import re

VERSION = "joint-matrix-v29"
N = 8              # 单队 0..7
IPF_ROUNDS = 80
EPS = 1e-12

CRS_FIELD = {
    (1,0):"w10",(2,0):"w20",(2,1):"w21",(3,0):"w30",(3,1):"w31",(3,2):"w32",
    (4,0):"w40",(4,1):"w41",(4,2):"w42",(5,0):"w50",(5,1):"w51",(5,2):"w52",
    (0,0):"s00",(1,1):"s11",(2,2):"s22",(3,3):"s33",
    (0,1):"l01",(0,2):"l02",(1,2):"l12",(0,3):"l03",(1,3):"l13",(2,3):"l23",
    (0,4):"l04",(1,4):"l14",(2,4):"l24",(0,5):"l05",(1,5):"l15",(2,5):"l25",
}
CELLS = [(h,a) for h in range(N) for a in range(N)]


def _odds(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 1.01 else None


def power_devig(odds):
    """幂次去水：求 k 使 sum((1/o)^k)=1，修正 favourite-longshot bias。"""
    inv = [1.0/o for o in odds]
    lo, hi = 0.4, 4.0
    for _ in range(80):
        k = (lo+hi)/2
        if sum(p**k for p in inv) > 1: lo = k
        else: hi = k
    k = (lo+hi)/2
    raw = [p**k for p in inv]
    s = sum(raw)
    return [r/s for r in raw]


def _devig(pairs):
    pairs = [(k,o) for k,o in pairs if o]
    if len(pairs) < 2:
        return None
    return dict(zip([k for k,_ in pairs], power_devig([o for _,o in pairs])))


def parse_line(raw):
    if raw is None: return None
    s = str(raw).strip()
    if not s: return None
    try:
        return float(s)
    except ValueError:
        pass
    neg = "受" in s
    for t,v in [("三球",3.0),("两半",2.5),("两球",2.0),("球半",1.5),
                ("一球",1.0),("半球",0.5),("平手",0.0)]:
        if t in s: return -v if neg else v
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def _dir(h, a):
    return "home" if h > a else "away" if h < a else "draw"


def _poisson(lam):
    out = [math.exp(-lam)*lam**k/math.factorial(k) for k in range(N)]
    s = sum(out)
    return [x/s for x in out]


def _prior(lh, la, rho=0.06):
    ph, pa = _poisson(lh), _poisson(la)
    P = {}
    for h, a in CELLS:
        p = ph[h]*pa[a]
        if h <= 1 and a <= 1:
            if   (h,a)==(0,0): p *= 1 + rho*lh*la
            elif (h,a)==(0,1): p *= 1 - rho*lh
            elif (h,a)==(1,0): p *= 1 - rho*la
            else:              p *= 1 - rho
        P[(h,a)] = max(p, EPS)
    s = sum(P.values())
    return {k: v/s for k,v in P.items()}


def _lambdas(pdir, eg):
    total = max(0.3, min(6.5, eg if eg else 2.6))
    target = pdir.get("home",1/3) - pdir.get("away",1/3)
    lo, hi = 0.05, 0.95
    for _ in range(50):
        f = (lo+hi)/2
        ph, pa = _poisson(total*f), _poisson(total*(1-f))
        diff = sum(ph[i]*pa[j]*(1 if i>j else -1 if i<j else 0) for i in range(N) for j in range(N))
        if diff < target: lo = f
        else: hi = f
    f = (lo+hi)/2
    return total*f, total*(1-f)


def _scale(P, groups, target):
    cur = {}
    for c, g in groups.items():
        cur[g] = cur.get(g, 0.0) + P[c]
    out = {}
    for c, g in groups.items():
        cg = cur.get(g, 0.0)
        out[c] = P[c]*(target[g]/cg) if (g in target and cg > EPS) else P[c]
    s = sum(out.values())
    return {k: v/s for k,v in out.items()}


def _resid(P, groups, target):
    cur = {}
    for c, g in groups.items():
        cur[g] = cur.get(g, 0.0) + P[c]
    return sum(abs(cur.get(g,0.0)-t) for g,t in target.items())/2


def solve_matrix(match, use=("1x2","ttg","hhad","crs")):
    """联合反解。use 控制参与约束的玩法，便于消融实验。"""
    p1 = _devig([("home",_odds(match.get("sp_home"))),("draw",_odds(match.get("sp_draw"))),
                 ("away",_odds(match.get("sp_away")))])
    if not p1:
        return {"available": False, "reason": "缺胜平负报价"}
    pt = _devig([(g,_odds(match.get("a%d"%g))) for g in range(8)])
    pc = _devig([(c,_odds(match.get(f))) for c,f in CRS_FIELD.items()])
    ph = _devig([("home",_odds(match.get("hhad_win"))),("draw",_odds(match.get("hhad_same"))),
                 ("away",_odds(match.get("hhad_lose")))])
    line = parse_line(match.get("give_ball"))

    eg = sum(g*p for g,p in pt.items()) if pt else None
    lh, la = _lambdas(p1, eg)
    P = _prior(lh, la)

    cons = []
    if "1x2" in use:
        cons.append(("胜平负", {c: _dir(*c) for c in CELLS}, p1))
    if "ttg" in use and pt:
        cons.append(("总进球", {c: min(c[0]+c[1],7) for c in CELLS}, pt))
    if "hhad" in use and ph and line is not None:
        cons.append(("让球", {c: _dir(c[0]+line, c[1]) for c in CELLS}, ph))
    if "crs" in use and pc:
        g, t = {}, dict(pc)
        pri = {"home":0.0,"draw":0.0,"away":0.0}
        for c in CELLS:
            if c in pc: g[c] = c
            else:
                d = _dir(*c); g[c] = "o_"+d; pri[d] += P[c]
        rest = max(0.0, 1.0 - sum(pc.values()))
        tot = sum(pri.values()) or 1.0
        for d in pri: t["o_"+d] = rest*pri[d]/tot
        cons.append(("正确比分", g, t))

    for _ in range(IPF_ROUNDS):
        for _n, gr, tg in cons:
            P = _scale(P, gr, tg)

    resid = {n: round(_resid(P,gr,tg),4) for n,gr,tg in cons}
    dirp = {"home":0.0,"draw":0.0,"away":0.0}
    ttg = [0.0]*8
    btts = 0.0
    for (h,a),p in P.items():
        dirp[_dir(h,a)] += p
        ttg[min(h+a,7)] += p
        if h and a: btts += p
    ranked = sorted(P.items(), key=lambda x: -x[1])
    return {
        "available": True, "policy": VERSION,
        "P": P,
        "top_scores": [{"score":"%d-%d"%k,"prob":round(v,4)} for k,v in ranked[:10]],
        "direction_probs": {k: round(v,4) for k,v in dirp.items()},
        "total_goals_curve": {str(g): round(p,4) for g,p in enumerate(ttg)},
        "expected_goals": round(sum(g*p for g,p in enumerate(ttg)),2),
        "btts_prob": round(btts,4),
        "lambda": (round(lh,3), round(la,3)),
        "handicap_line": line,
        "markets_used": [n for n,_,_ in cons],
        "residuals": resid,
        "incoherence": round(sum(resid.values()),4),
    }

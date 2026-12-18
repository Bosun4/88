"""Fit a regulation-time 8×8 score grid to the available prematch markets."""
from __future__ import annotations

import math
try:
    from .research_data import markets, handicap_value
except ImportError:
    from research_data import markets, handicap_value

VERSION = "joint-matrix-v31"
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


def complete_prices(prices, size):
    if len(prices) == size:
        return dict(zip(prices, power_devig(prices.values())))
    return None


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
            else:              p *= 1 + rho
        P[(h,a)] = max(p, EPS)
    s = sum(P.values())
    return {k: v/s for k,v in P.items()}


def _lambdas(pdir, eg, offset=0):
    total = max(0.3, min(6.5, eg if eg else 2.6))
    target = pdir.get("home",1/3) - pdir.get("away",1/3)
    lo, hi = 0.05, 0.95
    for _ in range(50):
        f = (lo+hi)/2
        ph, pa = _poisson(total*f), _poisson(total*(1-f))
        diff = sum(ph[i]*pa[j]*(1 if i+offset>j else -1 if i+offset<j else 0) for i in range(N) for j in range(N))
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
    quotes = markets(match)
    p1 = complete_prices(quotes['result'], 3)
    totals = {min(7, int(k.rstrip('+'))): v for k, v in quotes['total_goals'].items()}
    pt = complete_prices(totals, 8)
    handicap = quotes['handicap']
    ph = complete_prices({k.replace('_cover', ''): v for k, v in handicap.items()}, 3)
    line = handicap_value(match.get('give_ball'))
    correct = quotes['correct_score']
    other = {'home': '胜其他', 'draw': '平其他', 'away': '负其他'}
    score_groups = {cell: ('%d-%d' % cell if cell in CRS_FIELD else other[_dir(*cell)]) for cell in CELLS}
    score_mode = 'complete' if len(correct) == 31 else 'conditional' if len(correct) >= 2 else 'unavailable'

    eg = sum(g*p for g,p in pt.items()) if pt else None
    # Fit the sign of (H-A+line) when only the integer handicap is offered.
    # A partial 1X2 is a damaged feed, not a handicap-only market.
    if not p1 and (quotes['result'] or not ph or not pt or line is None or abs(line) >= N
                   or not {'hhad', 'ttg'} <= set(use)):
        return {"available": False, "reason": "胜平负缺失且完整让球与总球约束不可用"}
    lh, la = _lambdas(p1 or ph, eg, 0 if p1 else line)
    P = _prior(lh, la)

    cons = []
    if "1x2" in use and p1:
        cons.append(("胜平负", {c: _dir(*c) for c in CELLS}, p1))
    if "ttg" in use and pt:
        cons.append(("总进球", {c: min(c[0]+c[1],7) for c in CELLS}, pt))
    if "hhad" in use and ph and line is not None:
        cons.append(("让球", {c: _dir(c[0]+line, c[1]) for c in CELLS}, ph))
    if "crs" in use and score_mode != 'unavailable':
        if score_mode == 'complete':
            target = complete_prices(correct, 31)
        else:
            # Unknown margins prevent full-market de-vig. Constrain quoted ratios
            # only, reserving the prior mass of groups that have no quoted price.
            inverse = {k: 1 / price for k, price in correct.items()}
            mass = sum(P[c] for c, group in score_groups.items() if group in correct)
            total = sum(inverse.values())
            target = {k: mass * weight / total for k, weight in inverse.items()}
            score_groups = {c: g if g in target else 'unquoted' for c, g in score_groups.items()}
            target['unquoted'] = 1 - mass
        cons.append(("正确比分", score_groups, target))

    # Parallel projections give conflicting complete markets equal weight. The
    # fitted grid cannot depend on which market happened to be processed last.
    for _ in range(IPF_ROUNDS):
        if not cons:
            break
        projected = [_scale(P, groups, target) for _, groups, target in cons]
        updated = {c: sum(q[c] for q in projected) / len(projected) for c in CELLS}
        delta = sum(abs(updated[c] - P[c]) for c in CELLS)
        P = updated
        if delta < 1e-9:
            break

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
        "P": P, "basis": "1x2" if p1 else "handicap_totals",
        "top_scores": [{"score":"%d-%d"%k,"prob":round(v,4)} for k,v in ranked[:10]],
        "direction_probs": {k: round(v,4) for k,v in dirp.items()},
        "total_goals_curve": {str(g): round(p,4) for g,p in enumerate(ttg)},
        "expected_goals": round(sum((h+a)*p for (h,a),p in P.items()),2),
        "btts_prob": round(btts,4),
        "lambda": (round(lh,3), round(la,3)),
        "handicap_line": line,
        "correct_score_mode": score_mode, "quoted_scores": correct,
        "markets_used": [n for n,_,_ in cons],
        "residuals": resid,
        "incoherence": round(sum(resid.values()),4),
    }

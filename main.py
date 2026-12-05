import json
import os
from math import erf, exp, factorial, log, log2, sqrt

W1 = (7.830319323668228, -0.08471419509325394, 0.11122787117569535, -0.9237690546206891, -3.8206112080870165, -0.5049102871392142, 2.411426859454695, -0.3383940917639942, -19.02454648272837, 0.049548516528235616, -0.5379664698286747)
W3 = (7.608784679859092, 0.9863977212704952, -0.5912713165220549, -3.4412713198830316, -2.962638794870561, 1.3764639781241161, 5.505363694569851, -0.8478121408462207, -13.649849338283428, -0.7467019039598239, -2.304670007189446, 3.707827204479591, 0.07433264180311805, 0.9222233185418129, 1.7083297302531197)
A0 = -0.0061009074195636495
A1 = 0.49187695151496463
B0 = -0.05404930097925143
B1 = -0.1682824067509603
S1 = exp(-3.5810915611221796)
S0 = exp(-2.1020934599564467)
C0 = -0.0059111306899687615
C1 = 0.46716691983638614
C2 = 0.0017549128618726494
D0 = -0.06552078852657861
D1 = -0.19059858190523007
T1 = 0.04 + exp(-15.566708440740335)
T0 = exp(-2.1077265945758796)
SQ2 = sqrt(2)


def sig(z):
    return 1 / (1 + exp(-z))


def cdf(x, mu, sd):
    return 0.5 * (1 + erf((x - mu) / (sd * SQ2)))


def reg(a):
    x = []
    y = []
    for i, v in enumerate(a):
        if v > 0:
            x.append(i)
            y.append(log(v))
    if not x:
        return 0.0, 0.0
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    den = sum((i - mx) * (i - mx) for i in x)
    sl = 0.0 if den == 0 else sum((i - mx) * (j - my) for i, j in zip(x, y)) / den
    return sl, exp(my + sl * (len(a) - mx))


def s30(r):
    return float("inf") if r > 0.5 else sum(exp(r * k) for k in range(1, 31))


def rneed(visits, level):
    need = (100000 - visits) / level
    if need <= s30(-0.6):
        return -1.0
    if need >= s30(0.6):
        return 1.0
    lo = -0.6
    hi = 0.6
    for _ in range(50):
        mid = (lo + hi) / 2
        if s30(mid) < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def dot(w, x):
    return sum(a * b for a, b in zip(w, x))


def prob(g, drift):
    dv = g["daily_visits"]
    n = len(dv)
    age = g["days_since_release"]
    visits = g["visits"]
    total = sum(dv)
    level = sum(dv[-3:]) / max(1, min(3, age, n))
    if level <= 0:
        return 0.0
    rn = rneed(visits, level)
    if rn <= -1:
        return 1.0
    if rn >= 1:
        return 0.0
    slope, fit = reg(dv)
    slope7, _ = reg(dv[-7:])
    rg = (sum(dv[-4:]) + 1) / (sum(dv[-8:-4]) + 1) if n >= 8 else 1
    x = [
        1,
        g["favorites"] / visits * 10,
        g["avg_session_min"] / 10,
        min(age, 60) / 30,
        1.0 if age >= 55 else 0.0,
        drift,
        log(max(visits / max(total, 1), 0.05)),
        slope * 5,
        max(dv) / total,
        log(max(rg, 0.05)),
        log(level + 1) / 3,
    ]
    xe = x + [
        1.0 if age <= 4 else 0.0,
        slope7 * 5,
        (slope7 - slope) * 5,
        log(fit + 1) / 3,
    ]
    pc = sig(dot(W1, x))
    m1 = pc * (1 - cdf(rn, A0 + A1 * slope, S1)) + (1 - pc) * (1 - cdf(rn, B0 + B1 * slope, S0))
    pc = sig(dot(W3, xe))
    m3 = pc * (1 - cdf(rn, C0 + C1 * slope + C2 * slope7, T1)) + (1 - pc) * (1 - cdf(rn, D0 + D1 * slope, T0))
    return 0.5 * (m1 + m3)


def drift_of(games):
    vals = []
    for g in games:
        if g["visits"] >= 25000:
            dv = g["daily_visits"]
            vals.append((sum(dv[-3:]) + 1) / (sum(dv[:3]) + 1))
    if not vals:
        return 1.0
    vals.sort()
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def week_pmf(drift):
    centers = (0.7696177062374245, 0.8901023890784983, 1.001476058369813, 1.3382687927107062)
    weights = [exp(-((drift - c) ** 2) / (2 * 0.08 ** 2)) for c in centers]
    total = sum(weights)
    weights = [w / total for w in weights]
    means = (0, 3, 6, 14.5)
    pmf = []
    for t in range(26):
        pmf.append(sum(w * exp(-m) * m ** t / factorial(t) for w, m in zip(weights, means)))
    return pmf


def choose(scored, pmf):
    disc = [1 / log2(i + 2) for i in range(10)]
    dsum = [0.0]
    for d in disc:
        dsum.append(dsum[-1] + d)
    pref = [0.0]
    for i, (p, _) in enumerate(scored[:10]):
        pref.append(pref[-1] + p * disc[i])
    best_k = 0
    best = pmf[0]
    for k in range(1, min(10, len(scored)) + 1):
        val = sum(pmf[t] * pref[k] / dsum[max(k, min(t, 10))] for t in range(26))
        if val > best:
            best = val
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def solve(data):
    games = data["games"]
    drift = drift_of(games)
    pmf = week_pmf(drift)
    scored = []
    for g in games:
        if g["visits"] < 25000:
            scored.append((prob(g, drift), g["id"]))
    scored.sort(reverse=True)
    return choose(scored, pmf)


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if name.endswith(".in"):
            with open(os.path.join(inp, name), encoding="utf-8-sig") as f:
                data = json.load(f)
            ranked = solve(data)
            with open(os.path.join(out, name[:-3] + ".out"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Certificate: 9 nondegenerate positive steady states of the 5-site sequential distributive
phosphorylation network (problem n-site-phosphorylation-2n-1-steady-states).

Pure exact arithmetic (fractions.Fraction) for root counting and sign checks; mpmath interval
arithmetic only for the Jacobian determinant and positivity enclosures. Prints on its last line
{"interval": ["N", "N"]} with N the certified number of nondegenerate positive steady states.
"""
import json
from fractions import Fraction as Fr
import mpmath
from mpmath import iv

DATA = json.loads(r"""{
 "n": 5,
 "rates": [
  {
   "kon": "1",
   "koff": "6194745676583567/4611686018427387904",
   "kcat": "6194745676583567/4611686018427387904",
   "lon": "1",
   "loff": "751821398778692894720",
   "lcat": "311977228111264896"
  },
  {
   "kon": "1",
   "koff": "2776156655229331/67108864",
   "kcat": "2776156655229331/67108864",
   "lon": "1",
   "loff": "4793206656331201/34359738368",
   "lcat": "3623136440275737/274877906944"
  },
  {
   "kon": "1",
   "koff": "5818996479851277/4194304",
   "kcat": "6595520787871313/4294967296",
   "lon": "1",
   "loff": "710892013914309/36893488147419103232",
   "lcat": "710892013914309/36893488147419103232"
  },
  {
   "kon": "1",
   "koff": "8436867105444997/4398046511104",
   "kcat": "8436867105444997/4398046511104",
   "lon": "1",
   "loff": "1412165236981261/17592186044416",
   "lcat": "2112077070439601/281474976710656"
  },
  {
   "kon": "1",
   "koff": "6048042744116969/562949953421312",
   "kcat": "4639296644877537/151115727451828646838272",
   "lon": "1",
   "loff": "7542675527419197/154742504910672534362390528",
   "lcat": "7542675527419199/154742504910672534362390528"
  }
 ],
 "Etot": "1383965175294797/72057594037927936",
 "Ftot": "8449169826351517/36028797018963968",
 "Stot": "8057419971640169/18014398509481984"
}""")
n = DATA["n"]
R = [{k: Fr(v) for k, v in r.items()} for r in DATA["rates"]]
Et, Ft, St = Fr(DATA["Etot"]), Fr(DATA["Ftot"]), Fr(DATA["Stot"])
assert all(v > 0 for r in R for v in r.values()) and Et > 0 and Ft > 0 and St > 0
assert all(set(r) == {"kon", "koff", "kcat", "lon", "loff", "lcat"} for r in R)

# ---------- exact polynomial arithmetic, coefficient lists low -> high ----------
def trim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a
def add(a, b):
    m = max(len(a), len(b)); return trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(m)])
def scl(c, a): return trim([c * x for x in a])
def sub(a, b): return add(a, scl(-1, b))
def mul(a, b):
    r = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return trim(r)
def ev(a, x):
    r = Fr(0)
    for c in reversed(a):
        r = r * x + c
    return r
def deriv(a): return trim([i * a[i] for i in range(1, len(a))]) if len(a) > 1 else [Fr(0)]
def deg(a):
    a = trim(a)
    return -1 if (len(a) == 1 and a[0] == 0) else len(a) - 1
def rem(a, b):  # remainder of a divided by b (b nonzero)
    a = trim(a); db = deg(b)
    while deg(a) >= db:
        c = a[-1] / b[-1]; k = len(a) - len(b)
        a = trim([a[i] - (c * b[i - k] if i >= k else 0) for i in range(len(a))])
        if deg(a) < 0:
            break
    return a
def sturm(a):  # standard Sturm sequence p0 = a, p1 = a', p_{k+1} = -rem(p_{k-1}, p_k)
    s = [trim(a), deriv(a)]
    while deg(s[-1]) > 0:
        r = scl(-1, rem(s[-2], s[-1]))
        if deg(r) < 0:
            break
        s.append(r)
    return s
def changes(seq, x):
    v = [ev(p, x) for p in seq]; v = [t for t in v if t != 0]
    return sum(1 for i in range(len(v) - 1) if (v[i] > 0) != (v[i + 1] > 0))
def nroots(seq, a, b):  # distinct real roots in (a, b], valid when seq is a Sturm sequence of a squarefree poly
    return changes(seq, a) - changes(seq, b)
def is_squarefree(a):  # the Sturm chain ends in a nonzero constant iff gcd(a, a') = 1
    return deg(sturm(a)[-1]) == 0

# ---------- the steady-state parametrization (Wang-Sontag / Flockerzi et al.) ----------
# Michaelis constants K_i = (koff+kcat)/kon, L_i = (loff+lcat)/lon, ratios lam_i = kcat_i L_i / (lcat_i K_i).
# At steady state S_i = S0 u^i Lam_i with u = E/F, ES_i = E S_i / K_i, FS_{i+1} = F S_{i+1} / L_i.
K = [(r["koff"] + r["kcat"]) / r["kon"] for r in R]
L = [(r["loff"] + r["lcat"]) / r["lon"] for r in R]
lam = [R[i]["kcat"] * L[i] / (R[i]["lcat"] * K[i]) for i in range(n)]
Lam = [Fr(1)]
for l in lam:
    Lam.append(Lam[-1] * l)
P = trim([Lam[i] / K[i] for i in range(n)])                    # sum Lam_i u^i / K_i
Q = trim([Fr(0)] + [Lam[i] / L[i - 1] for i in range(1, n + 1)])  # sum Lam_i u^i / L_{i-1}
Qt = Q[1:]                                                       # Q = u * Qt
T = [Lam[i] for i in range(n + 1)]
U = [Fr(0), Fr(1)]
N = [Et, -Ft]
Dt = sub(scl(Ft, P), scl(Et, Qt))       # D = Ft u P - Et Q = u * Dt
PQ = sub(P, Q)
# Conservation laws give S0 = N/D, F = D/(u (P-Q)), E = u F; the substrate total then reads
# St = S0 (T + F (uP + Q)); clearing denominators (and a factor u):
G = sub(mul(N, add(mul(T, PQ), mul(Dt, add(mul(U, P), Q)))), scl(St, mul(U, mul(Dt, PQ))))
assert is_squarefree(G), "G must have only simple roots"
SG = sturm(G); SN = sturm(N); SD = sturm(Dt); SP = sturm(PQ)
for p in (Dt, PQ):
    assert is_squarefree(p)

# Cauchy bound for positive roots
B = 1 + max(abs(c / G[-1]) for c in G[:-1])
# isolate positive roots of G by exact bisection
todo = [(Fr(0), Fr(B))]
iso = []
while todo:
    a, b = todo.pop()
    k = nroots(SG, a, b)
    if k == 0:
        continue
    if k == 1:
        iso.append((a, b)); continue
    m = (a + b) / 2
    todo += [(a, m), (m, b)]
assert ev(G, 0) != 0
iso.sort()
print("positive real roots of G:", len(iso))

def refine(a, b, tol):
    while b - a > tol:
        m = (a + b) / 2
        if nroots(SG, a, m) == 1:
            b = m
        else:
            a = m
    return a, b

def sgn(x): return (x > 0) - (x < 0)
valid = []
for a, b in iso:
    # shrink until N, Dt, P-Q have no root in [a, b]: then their signs are constant there
    while True:
        clean = all(nroots(S, a, b) == 0 and ev(p, a) != 0 for S, p in ((SN, N), (SD, Dt), (SP, PQ)))
        if clean:
            break
        a, b = refine(a, b, (b - a) / 4)
    m = (a + b) / 2
    sN, sD, sP = sgn(ev(N, m)), sgn(ev(Dt, m)), sgn(ev(PQ, m))
    if sN * sD > 0 and sD * sP > 0:        # S0 > 0 and F > 0 (then E = uF > 0 and all species > 0)
        valid.append(refine(a, b, Fr(1, 10 ** 60) * b))
print("roots giving positive concentrations:", len(valid))

# ---------- interval-arithmetic check: positivity and nonsingular Jacobian ----------
iv.dps = 100
mpmath.mp.dps = 100
def I(x):  # rigorous enclosure of a rational
    return iv.mpf(x.numerator) / iv.mpf(x.denominator) if isinstance(x, Fr) else x
def ievp(a, x):
    r = iv.mpf(0)
    for c in reversed(a):
        r = r * x + I(c)
    return r
def state(a, b):
    u = iv.mpf([I(a).a, I(b).b])
    S0 = ievp(N, u) / (u * ievp(Dt, u)); F = ievp(Dt, u) / ievp(PQ, u); E = u * F
    S = [S0 * u ** i * I(Lam[i]) for i in range(n + 1)]
    ES = [E * S[i] / I(K[i]) for i in range(n)]
    FS = [F * S[i + 1] / I(L[i]) for i in range(n)]
    return S + [E, F] + ES + FS
dim = 3 * n + 3
iS = lambda i: i; iE = n + 1; iF = n + 2; iES = lambda i: n + 3 + i; iFS = lambda i: 2 * n + 3 + i
def jacobian(x):
    J = [[iv.mpf(0)] * dim for _ in range(dim)]
    for i in range(n):
        r = R[i]
        kon, koff, kcat, lon, loff, lcat = (I(r[k]) for k in ("kon", "koff", "kcat", "lon", "loff", "lcat"))
        # v1 = kon S_i E - koff ES_i ; v2 = kcat ES_i ; w1 = lon S_{i+1} F - loff FS_i ; w2 = lcat FS_i
        dv1 = {iS(i): kon * x[iE], iE: kon * x[iS(i)], iES(i): -koff}
        dv2 = {iES(i): kcat}
        dw1 = {iS(i + 1): lon * x[iF], iF: lon * x[iS(i + 1)], iFS(i): -loff}
        dw2 = {iFS(i): lcat}
        for sp, coef in ((iS(i), {"v1": -1, "w2": 1}), (iS(i + 1), {"v2": 1, "w1": -1}), (iE, {"v1": -1, "v2": 1}),
                         (iES(i), {"v1": 1, "v2": -1}), (iF, {"w1": -1, "w2": 1}), (iFS(i), {"w1": 1, "w2": -1})):
            for name, c in coef.items():
                for var, val in {"v1": dv1, "v2": dv2, "w1": dw1, "w2": dw2}[name].items():
                    J[sp][var] += c * val
    return J
cons = {iE: [1 if (k == iE or iES(0) <= k < iES(0) + n) else 0 for k in range(dim)],
        iF: [1 if (k == iF or iFS(0) <= k < iFS(0) + n) else 0 for k in range(dim)],
        iS(0): [0 if k in (iE, iF) else 1 for k in range(dim)]}
def idet(M):
    M = [row[:] for row in M]; d = iv.mpf(1); m = len(M)
    for c in range(m):
        piv = max(range(c, m), key=lambda r: abs(mpmath.mpf(M[r][c].mid)))
        if piv != c:
            M[c], M[piv] = M[piv], M[c]; d = -d
        p = M[c][c]
        if 0 in p:
            return p * d * 0 + iv.mpf([-1e300, 1e300])
        d *= p
        for r in range(c + 1, m):
            f = M[r][c] / p
            for k in range(c, m):
                M[r][k] -= f * M[c][k]
    return d
count = 0
for j, (a, b) in enumerate(valid):
    x = state(a, b)
    pos = all(v.a > 0 for v in x)
    J = jacobian(x)
    for row, vec in cons.items():
        J[row] = [iv.mpf(v) for v in vec]
    dt = idet(J)
    nonsing = not (0 in dt)
    print("state %d: u in [%s, %s], all concentrations > 0: %s, det(J with conservation rows) = %s, nonzero: %s"
          % (j + 1, mpmath.nstr(mpmath.mpf(a.numerator) / a.denominator, 12), mpmath.nstr(mpmath.mpf(b.numerator) / b.denominator, 12),
             pos, mpmath.nstr(mpmath.mpf(dt.mid), 6), nonsing))
    if pos and nonsing:
        count += 1
print("certified nondegenerate positive steady states:", count)
print(json.dumps({"interval": [str(count), str(count)]}))

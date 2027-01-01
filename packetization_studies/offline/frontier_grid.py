"""Exact finite action, response and threshold spaces for the 028 intervention."""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import factorial

import numpy as np

from packetization_studies.audit import require

EPS = 1e-12
ACTIONS = np.array(list(product(range(3), repeat=8)), dtype=np.int16)
ALL = np.ones(len(ACTIONS), bool)
BITS = np.array(list(product((0, 1), repeat=3)), dtype=np.int16)
MASKS = np.array(list(product((0, 1), repeat=8)), dtype=np.int16)
OBS = BITS[:, ACTIONS].transpose(1, 0, 2) @ (1 << np.arange(7, -1, -1))
QUOTA = np.stack([(ACTIONS == s).reshape(-1, 2, 4).sum(-1) for s in range(3)], -1)
COMMON = (QUOTA[:, 0] == QUOTA[:, 1]).all(-1)
INDEPENDENT = (QUOTA != 3).all((1, 2))
IDENTITIES = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [3, 2, 1, 0, 7, 6, 5, 4],
                       [3, 2, 1, 0, 4, 5, 6, 7], [0, 1, 2, 3, 7, 6, 5, 4]])
REORDER = (ACTIONS[:, IDENTITIES] @ (3**np.arange(7, -1, -1))).T
CELLS = list(product(range(5), repeat=2))
M, R = np.array(CELLS).T
DOSE = MASKS[:, :4].sum(1)*5 + MASKS[:, 4:].sum(1)
FAKE = MASKS[:, [0, 5, 2, 7]].sum(1)*5 + MASKS[:, [4, 1, 6, 3]].sum(1)
STEPS = np.array(sorted((t[::-1] for t in combinations_with_replacement(range(6), 5)),
                        key=lambda t: (-sum(t), t)))
H = (R >= STEPS[:, M]).astype(float)
MINIMA = ((STEPS < 5) & (STEPS < np.column_stack([np.full(len(STEPS), 5), STEPS[:, :-1]])))


def families():
    breaks = {Fraction(0), Fraction(1)}
    for (m, r), (n, s) in combinations(CELLS, 2):
        if m-r != n-s:
            u = Fraction(s-r, m-r-n+s)
            if 0 <= u <= 1:
                breaks.add(u)
    order = sorted(breaks)
    linear = {(False,)*25}
    for u in breaks.union((a+b)/2 for a, b in zip(order, order[1:])):
        values = [u*m+(1-u)*r for m, r in CELLS]
        linear.update(tuple(z >= t for z in values) for t in set(values))
    rectangles = {tuple(m >= i and r >= j for m, r in CELLS) for i, j in product(range(6), repeat=2)}
    motion, residual = [], []
    for h in H:
        gap = h.reshape(5, 5)[1:, :-1] - h.reshape(5, 5)[:-1, 1:]
        motion.append(bool((gap >= 0).all()))
        residual.append(bool((gap <= 0).all()))
    require(linear | rectangles <= set(map(tuple, H)), "nonmonotone subset")
    return dict(main=np.ones(len(H), bool), linear=np.array([tuple(h) in linear for h in H]),
                rectangle=np.array([tuple(h) in rectangles for h in H]),
                motion_first=np.array(motion), residual_first=np.array(residual))


FAMILY = families()


def check_space():
    require(len(H) == len(np.unique(H, axis=0)) == 252 and H.shape == (252, 25), "incomplete tables")
    require((COMMON.sum(), INDEPENDENT.sum()) == (639, 3249), "wrong action sets")
    for group, n in ((ALL, 225), (COMMON, 15), (INDEPENDENT, 81)):
        require(len(np.unique(QUOTA[group], axis=0)) == n, "wrong quotas")
    for k in REORDER:
        require(np.array_equal(k[k], np.arange(len(ALL))) and
                np.array_equal(QUOTA, QUOTA[k]), "wrong member reversal")


def scrambled(w):
    return np.mean([w[BITS[:, p] @ [4, 2, 1]] for p in permutations(range(3))], axis=0)


def tables(target, cell):
    counts = np.eye(25)[cell]
    return target @ counts/counts.sum(0)


def integrate(y, w, cell=None):
    idx = OBS if cell is None else cell[OBS]
    return np.sum(y[:, idx]*w, axis=-1)


def winner(predicted, valid=ALL, secondary=None):
    require(np.isfinite(predicted).all() and valid.any(), "bad candidates")
    ok = valid & (predicted >= np.max(predicted[:, valid], axis=1)[:, None]-EPS)
    if secondary is not None:
        ok &= secondary >= np.where(ok, secondary, -np.inf).max(1)[:, None]-EPS
    require(ok.any(1).all(), "no maximum")
    return ok.argmax(1)


def project(z, family):
    # H is already in the tie order: fewest passing cells, then lexicographic thresholds.
    cost = ((z[:, None]-H)**2).mean(-1)
    return winner(-cost, family)


def choose(z, w, family="main", valid=ALL, cell=DOSE):
    table = project(z, FAMILY[family])
    return winner(integrate(H[table], w, cell), valid, integrate(z, w, cell)), table


def controls(z, w, iid=None):
    choices, rows = {}, {}
    for name in FAMILY:
        choices[name], rows[name] = choose(z, w, name)
    for name, valid in (("C", COMMON), ("I", INDEPENDENT)):
        choices[name], _ = choose(z, w, valid=valid)
    choices["raw"] = winner(integrate(z, w, DOSE))
    if iid is not None:
        choices["iid"] = choose(z, iid)[0]
        choices["scrambled"] = choose(z, scrambled(w))[0]
    return choices, rows


def orbits(values, average):
    # Same quotas give the orbit of independent within-branch permutations.
    # Every distinct element occurs prod_s m_s! r_s! times among 24**2 relabelings.
    quotas, idx = np.unique(QUOTA.reshape(-1, 6), axis=0, return_inverse=True)
    idx = idx.ravel()
    rows = []
    for k, q in enumerate(quotas):
        ids = np.flatnonzero(idx == k)
        mult = np.prod([factorial(int(a)) for a in q])
        require(len(ids)*mult == 576, "wrong permutation multiplicity")
        f = values[:, ids]
        mu = f.sum(1)*mult/576
        require(np.max(abs(mu[:, None]-average[:, ids])) < EPS, "exchangeability average changed")
        rows.append(np.stack((f.min(1), f.max(1), f.std(1), mu), -1))
    return np.stack(rows, 1), idx

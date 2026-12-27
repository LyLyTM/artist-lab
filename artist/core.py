"""Exact small model of trajectory-acceleration regularization (ARTIST).

Inspired only by the abstract of arXiv:2612.41152 (submitted 24 Dec 2026):
total-variation regularization favours objects that jump or vanish between
frames; penalizing space-time isosurface curvature restores continuous
motion only when objects move less than their own size between frames;
regularizing the acceleration of explicit trajectories removes that limit,
with forward/backward flows coupled by a consistency term.

This lab formalizes that mechanism in exact rational arithmetic
(`Fraction`, standard library only).  A 1-D object of integer size ``s``
sits at integer position ``x_t`` (left edge) or is absent (``None``).
The camera integrates: each observed frame is the average occupancy over
a window of ``E`` consecutive sharp frames (long exposure).  Recovery is
exact dynamic programming over states ``(x_{t-1}, x_t)`` minimizing

    data L1 (predicted blurred occupancy vs observed)
    + lam * prior(trajectory)

for three priors:

- ``tv``    : sum |x_{t+1} - x_t|            (vanish/reappear costs s)
- ``curv``  : sum |x_{t+1} - 2 x_t + x_{t-1}|, but a term is only
              *seen* (nonzero) when both adjacent steps are smaller
              than the object size ``s`` -- the discrete isosurface
              curvature needs overlapping supports to correspond.
              Steps >= s make the term blind (0), which is the limit
              the abstract traces to the curvature discretization.
- ``accel`` : sum |x_{t+1} - 2 x_t + x_{t-1}| always (explicit
              trajectory), vanish/reappear counted with the object's
              size as the jump scale.

All costs are `Fraction`; optima are counted exactly and, when the count
is small, enumerated.
"""

from fractions import Fraction
from itertools import product

F = Fraction
ABSENT = None


# ---------------------------------------------------------------- occupancy

def occupancy(x, s, width):
    """Occupancy vector (tuple of Fraction 0/1) of object at x, size s."""
    if x is ABSENT:
        return tuple(F(0) for _ in range(width))
    return tuple(F(1) if x <= c < x + s else F(0) for c in range(width))


def blur(traj, s, width, exposure):
    """Observed frames: average occupancy over windows of `exposure`."""
    assert len(traj) % exposure == 0
    frames = []
    for k in range(0, len(traj), exposure):
        acc = [F(0)] * width
        for t in range(k, k + exposure):
            occ = occupancy(traj[t], s, width)
            for c in range(width):
                acc[c] += occ[c]
        frames.append(tuple(a / exposure for a in acc))
    return tuple(frames)


def data_cost(traj, obs, s, width, exposure):
    pred = blur(traj, s, width, exposure)
    return sum(abs(p - o) for pf, of in zip(pred, obs) for p, o in zip(pf, of))


# ------------------------------------------------------------------- priors

def _step(a, b, s):
    """Step length; vanishing/reappearing costs the object size."""
    if a is ABSENT and b is ABSENT:
        return F(0)
    if a is ABSENT or b is ABSENT:
        return F(s)
    return F(abs(b - a))


def _second(a, b, c, s):
    """Second difference with absent handled as a size-scale jump."""
    if a is ABSENT or b is ABSENT or c is ABSENT:
        # any appearance/disappearance inside the window is one jump
        return F(s) if not (a is ABSENT and b is ABSENT and c is ABSENT) else F(0)
    return F(abs(c - 2 * b + a))


def prior_cost(traj, s, kind):
    if kind == "tv":
        return sum(_step(traj[t], traj[t + 1], s) for t in range(len(traj) - 1))
    if kind == "accel":
        return sum(_second(traj[t], traj[t + 1], traj[t + 2], s)
                   for t in range(len(traj) - 2))
    if kind == "curv":
        total = F(0)
        for t in range(len(traj) - 2):
            a, b, c = traj[t], traj[t + 1], traj[t + 2]
            if a is ABSENT or b is ABSENT or c is ABSENT:
                continue  # no isosurface to curve: blind
            if abs(b - a) < s and abs(c - b) < s:
                total += abs(c - 2 * b + a)
            # else: supports disjoint, discrete curvature sees nothing
        return total
    raise ValueError(kind)


def total_cost(traj, obs, s, width, exposure, kind, lam):
    return data_cost(traj, obs, s, width, exposure) + lam * prior_cost(traj, s, kind)


# ---------------------------------------------------------------- exact DP

def _transition_add(state, x, s, kind, lam):
    add = F(0)
    if kind == "tv":
        add += lam * _step(state[-1], x, s)
    elif len(state) >= 2:
        a, b = state[-2], state[-1]
        if kind == "accel":
            add += lam * _second(a, b, x, s)
        elif kind == "curv" and a is not ABSENT and b is not ABSENT \
                and x is not ABSENT and abs(b - a) < s and abs(x - b) < s:
            add += lam * abs(x - 2 * b + a)
    return add


def recover(obs, s, width, exposure, kind, lam, horizon, allow_absent=True,
            enumerate_cap=64, truth=None):
    """Exact DP recovery (two passes: cost/count tables, then backtrack).

    Returns dict with best cost, exact number of optima, up to
    `enumerate_cap` optima, and -- when `truth` is given -- the exact
    min/max mean position error over *all* optima (DP over the optimal
    DAG, so it stays exact when optima exceed the enumeration cap).
    State is the last max(exposure, 2) positions; an exposure window's
    data cost is charged when the window closes.
    """
    positions = list(range(width - s + 1)) + ([ABSENT] if allow_absent else [])
    occ = {x: occupancy(x, s, width) for x in positions}
    keep = max(exposure, 2)
    # integer scaling: all costs * scale are integers (fast exact DP)
    from math import gcd
    scale = exposure * lam.denominator
    for frame in obs:
        for val in frame:
            d = val.denominator
            scale = scale * d // gcd(scale, d)
    lam_i = int(lam * scale)
    obs_i = [tuple(int(val * scale) for val in frame) for frame in obs]
    wcache = {}

    def window_cost(window, fi):
        key = (window, fi)
        if key not in wcache:
            frame = obs_i[fi]
            wcache[key] = sum(
                abs(scale // exposure * sum(int(occ[x][c]) for x in window)
                    - frame[c])
                for c in range(width))
        return wcache[key]

    add_cache = {}

    def step_add(state, x, t):
        key = (state, x, t % exposure == exposure - 1, t // exposure)
        if key not in add_cache:
            add = lam_i * int(_transition_add(state, x, s, kind, F(1)))
            if (t + 1) % exposure == 0:
                window = (state[-(exposure - 1):] + (x,)) if exposure > 1 else (x,)
                add += window_cost(window, t // exposure)
            add_cache[key] = add
        return add_cache[key]

    tables = [{(x,): (0, 1) for x in positions}]
    for t in range(1, horizon):
        ndp = {}
        for state, (cost, cnt) in tables[-1].items():
            for x in positions:
                nstate = (state + (x,))[-keep:]
                ncost = cost + step_add(state, x, t)
                if nstate not in ndp or ncost < ndp[nstate][0]:
                    ndp[nstate] = (ncost, cnt)
                elif ncost == ndp[nstate][0]:
                    ndp[nstate] = (ncost, ndp[nstate][1] + cnt)
        tables.append(ndp)
    best = min(v[0] for v in tables[-1].values())
    n_opt = sum(v[1] for v in tables[-1].values() if v[0] == best)

    # backtrack optima (capped enumeration over the optimal DAG)
    optima = []
    stack = [(horizon - 1, state, [])
             for state, v in tables[-1].items() if v[0] == best]
    while stack and len(optima) < enumerate_cap:
        t, state, suffix = stack.pop()
        if t == 0:
            optima.append(tuple([state[0]] + suffix))
            continue
        x = state[-1]
        for pstate, (pcost, _) in tables[t - 1].items():
            if (pstate + (x,))[-keep:] != state:
                continue
            if pcost + step_add(pstate, x, t) == tables[t][state][0]:
                stack.append((t - 1, pstate, [x] + suffix))

    err_min = err_max = None
    if truth is not None:
        # forward DP restricted to transitions on some optimal path:
        # state -> (min_err_sum, max_err_sum) reaching it optimally,
        # where optimal means tables[t][state] + suffix == best; suffix
        # optimality is enforced by only extending states whose cost
        # equals the table cost and finally filtering by best.  To avoid
        # dead ends we first mark states that can reach `best`.
        reach = [set() for _ in range(horizon)]
        reach[horizon - 1] = {st for st, v in tables[-1].items() if v[0] == best}
        for t in range(horizon - 1, 0, -1):
            for pstate, (pcost, _) in tables[t - 1].items():
                for x in positions:
                    nstate = (pstate + (x,))[-keep:]
                    if nstate in reach[t] and \
                            pcost + step_add(pstate, x, t) == tables[t][nstate][0]:
                        reach[t - 1].add(pstate)
                        break
        def frame_err(x, tx):
            if x is ABSENT and tx is ABSENT:
                return F(0)
            if x is ABSENT or tx is ABSENT:
                return F(s)
            return F(abs(x - tx))
        cur = {}
        for state in reach[0]:
            e = frame_err(state[0], truth[0])
            cur[state] = (e, e)
        for t in range(1, horizon):
            nxt = {}
            for state, (emin, emax) in cur.items():
                pcost = tables[t - 1][state][0]
                for x in positions:
                    nstate = (state + (x,))[-keep:]
                    if nstate not in reach[t]:
                        continue
                    if pcost + step_add(state, x, t) != tables[t][nstate][0]:
                        continue
                    e = frame_err(x, truth[t])
                    cand = (emin + e, emax + e)
                    if nstate in nxt:
                        cand = (min(nxt[nstate][0], cand[0]),
                                max(nxt[nstate][1], cand[1]))
                    nxt[nstate] = cand
            cur = nxt
        err_min = min(v[0] for v in cur.values()) / horizon
        err_max = max(v[1] for v in cur.values()) / horizon
    return {"cost": F(best, scale), "n_optima": n_opt, "optima": optima,
            "err_min": err_min, "err_max": err_max}


def traj_error(traj, truth, s):
    """Mean per-frame position error; absent vs present costs s."""
    total = F(0)
    for a, b in zip(traj, truth):
        if a is ABSENT and b is ABSENT:
            continue
        if a is ABSENT or b is ABSENT:
            total += s
        else:
            total += abs(a - b)
    return total / len(truth)


def recovery_report(truth, s, width, exposure, kind, lam, obs=None):
    if obs is None:
        obs = blur(truth, s, width, exposure)
    r = recover(obs, s, width, exposure, kind, lam, len(truth), truth=truth)
    r["truth_is_optimal"] = \
        total_cost(truth, obs, s, width, exposure, kind, lam) == r["cost"]
    r["unique_truth"] = r["n_optima"] == 1 and r["err_max"] == 0
    return r


# ------------------------------------------------------- aliasing (point obj)

def histogram_preimages(counts):
    """Number of sequences with a given occupancy histogram (multinomial)."""
    from math import factorial
    n = sum(counts)
    denom = 1
    for c in counts:
        denom *= factorial(c)
    return factorial(n) // denom


def sequences_with_histogram(counts, width):
    """All sequences (positions) whose occupancy histogram equals counts."""
    cells = []
    for c in range(width):
        cells.extend([c] * counts[c])
    seen = set()
    for perm in product(range(width), repeat=len(cells)):
        if sorted(perm) == sorted(cells) and perm not in seen:
            seen.add(perm)
    return sorted(seen)


# ------------------------------------------------------------- flow coupling

def quantize(v):
    """Round a Fraction to nearest integer, halves away from zero."""
    n = v.numerator // v.denominator
    frac = v - n
    if frac > F(1, 2):
        return n + 1
    if frac == F(1, 2):
        return n + 1 if v >= 0 else n
    return n


def flow_census():
    """Forward/backward flow estimates rounded independently vs coupled.

    True velocity v (quarters), estimator noise e_f, e_b in {-1/4,0,1/4}.
    Independent: f=round(v+e_f), b=round(-v+e_b); inconsistency |f+b|.
    Coupled: project (f,b) to consistency, f'=(f-b)/2, b'=-f'.
    Returns counts and exact mean squared velocity error of each scheme.
    """
    rows = []
    for vq in range(-8, 9):
        v = F(vq, 4)
        for ef in (F(-1, 4), F(0), F(1, 4)):
            for eb in (F(-1, 4), F(0), F(1, 4)):
                f = quantize(v + ef)
                b = quantize(-v + eb)
                rows.append((v, ef, eb, f, b))
    n = len(rows)
    inconsistent = sum(1 for r in rows if r[3] + r[4] != 0)
    mse_ind = sum((F(r[3]) - r[0]) ** 2 for r in rows) / n
    mse_coup = sum(((F(r[3]) - r[4]) / 2 - r[0]) ** 2 for r in rows) / n
    return {
        "n": n,
        "inconsistent": inconsistent,
        "mse_forward_only": mse_ind,
        "mse_coupled": mse_coup,
        "rows": rows,
    }


# ------------------------------------------------------------- two objects

def blur_two(traj_a, traj_b, s, width, exposure):
    """Blurred occupancy of two labelled objects (sum, unlabelled)."""
    frames = []
    for k in range(0, len(traj_a), exposure):
        acc = [F(0)] * width
        for traj in (traj_a, traj_b):
            for t in range(k, k + exposure):
                occ = occupancy(traj[t], s, width)
                for c in range(width):
                    acc[c] += occ[c]
        frames.append(tuple(a / exposure for a in acc))
    return tuple(frames)


def prior_two(traj_a, traj_b, s, kind):
    return prior_cost(traj_a, s, kind) + prior_cost(traj_b, s, kind)


def recover_two(obs, s, width, exposure, kind, lam, horizon, truth=None):
    """Exact DP for two labelled objects; state ((a',b'),(a,b)) pairs.

    Only exposure 1 or 2 (window cost charged on the closing pair).
    Returns best cost, exact optima count, capped optima as (A,B)
    trajectory pairs, and exact error range over all optima when the
    truth pair is given (error averaged over both objects and frames,
    labels fixed -- crossing vs bouncing differ under fixed labels).
    """
    assert exposure in (1, 2)
    positions = list(range(width - s + 1)) + [ABSENT]
    pairs = [(a, b) for a in positions for b in positions]
    occ = {x: occupancy(x, s, width) for x in positions}
    from math import gcd
    scale = exposure * lam.denominator
    for frame in obs:
        for val in frame:
            scale = scale * val.denominator // gcd(scale, val.denominator)
    lam_i = int(lam * scale)
    obs_i = [tuple(int(v * scale) for v in f) for f in obs]
    wcache = {}

    def window_cost(prev_pair, pair, fi):
        key = (prev_pair, pair, fi)
        if key not in wcache:
            objs = (pair,) if exposure == 1 else (prev_pair, pair)
            wcache[key] = sum(
                abs(scale // exposure *
                    sum(int(occ[x][c]) for pr in objs for x in pr)
                    - obs_i[fi][c])
                for c in range(width))
        return wcache[key]

    def step_add(state, pair, t):
        # state = (pair_{t-2}, pair_{t-1}) or (pair_{t-1},) at t=1
        add = 0
        if kind == "tv":
            prev = state[-1]
            add += lam_i * int(_step(prev[0], pair[0], s)
                               + _step(prev[1], pair[1], s))
        elif len(state) >= 2:
            for i in (0, 1):
                a, b, c = state[-2][i], state[-1][i], pair[i]
                if kind == "accel":
                    add += lam_i * int(_second(a, b, c, s))
                elif (a is not ABSENT and b is not ABSENT and c is not ABSENT
                      and abs(b - a) < s and abs(c - b) < s):
                    add += lam_i * abs(c - 2 * b + a)
        if (t + 1) % exposure == 0:
            prev_pair = state[-1] if exposure == 2 else None
            add += window_cost(prev_pair, pair, t // exposure)
        return add

    tables = [{(p,): (0, 1) for p in pairs}]
    for t in range(1, horizon):
        ndp = {}
        for state, (cost, cnt) in tables[-1].items():
            for pair in pairs:
                nstate = (state + (pair,))[-2:]
                ncost = cost + step_add(state, pair, t)
                if nstate not in ndp or ncost < ndp[nstate][0]:
                    ndp[nstate] = (ncost, cnt)
                elif ncost == ndp[nstate][0]:
                    ndp[nstate] = (ncost, ndp[nstate][1] + cnt)
        tables.append(ndp)
    best = min(v[0] for v in tables[-1].values())
    n_opt = sum(v[1] for v in tables[-1].values() if v[0] == best)
    optima = []
    stack = [(horizon - 1, st, []) for st, v in tables[-1].items()
             if v[0] == best]
    while stack and len(optima) < 64:
        t, state, suffix = stack.pop()
        if t == 0:
            seq = [state[0]] + suffix
            optima.append((tuple(p[0] for p in seq),
                           tuple(p[1] for p in seq)))
            continue
        pair = state[-1]
        for pstate, (pcost, _) in tables[t - 1].items():
            if (pstate + (pair,))[-2:] != state:
                continue
            if pcost + step_add(pstate, pair, t) == tables[t][state][0]:
                stack.append((t - 1, pstate, [pair] + suffix))
    err_min = err_max = None
    if truth is not None and optima:
        errs = []
        for oa, ob in optima:
            errs.append((traj_error(oa, truth[0], s)
                         + traj_error(ob, truth[1], s)) / 2)
        # exact only when enumeration is complete
        if n_opt == len(optima):
            err_min, err_max = min(errs), max(errs)
    return {"cost": F(best, scale), "n_optima": n_opt, "optima": optima,
            "err_min": err_min, "err_max": err_max}


def prior_threshold(truth, s, width, exposure, kind):
    """Exact lambda* above which `truth` stops being optimal.

    Truth cost is lam * P_truth (exact data, cost 0).  A competitor with
    data cost D and prior P < P_truth beats it iff lam > D/(P_truth-P).
    DP over (state, prior value) -> min scaled data cost gives the exact
    minimum ratio.  Returns None when P_truth == 0 (truth optimal for
    every lambda; it can only tie, never lose).
    """
    p_truth = int(prior_cost(truth, s, kind))
    if p_truth == 0:
        return None
    obs = blur(truth, s, width, exposure)
    positions = list(range(width - s + 1)) + [ABSENT]
    occ = {x: occupancy(x, s, width) for x in positions}
    keep = max(exposure, 2)
    obs_i = [tuple(int(v * exposure) for v in f) for f in obs]
    wcache = {}

    def window_data(window, fi):
        key = (window, fi)
        if key not in wcache:
            wcache[key] = sum(
                abs(sum(int(occ[x][c]) for x in window) - obs_i[fi][c])
                for c in range(width))
        return wcache[key]

    # dp[state][prior] = min scaled data (data * exposure)
    dp = {(x,): {0: 0} for x in positions}
    for t in range(1, len(truth)):
        ndp = {}
        for state, by_prior in dp.items():
            for x in positions:
                pinc = int(_transition_add(state, x, s, kind, F(1)))
                dinc = 0
                if (t + 1) % exposure == 0:
                    window = (state[-(exposure - 1):] + (x,)) \
                        if exposure > 1 else (x,)
                    dinc = window_data(window, t // exposure)
                nstate = (state + (x,))[-keep:]
                slot = ndp.setdefault(nstate, {})
                for p, d in by_prior.items():
                    np_, nd = p + pinc, d + dinc
                    if np_ >= p_truth and nd > 0:
                        continue  # cannot beat truth at any lambda > 0
                    if np_ not in slot or nd < slot[np_]:
                        slot[np_] = nd
        dp = ndp
    best = None
    for by_prior in dp.values():
        for p, d in by_prior.items():
            if p < p_truth:
                ratio = F(d, exposure) / (p_truth - p)
                if best is None or ratio < best:
                    best = ratio
    return best

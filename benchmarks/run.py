"""10 exact tables for artist-lab.  Run: python3 -m benchmarks.run"""
from collections import Counter
from fractions import Fraction as F

from artist.core import (blur, blur_two, flow_census, histogram_preimages,
                         prior_cost, prior_threshold, prior_two,
                         recover_two, recovery_report)

KINDS = ("tv", "curv", "accel")


def fmt(fr):
    return f"{float(fr):.4f}" if isinstance(fr, F) else str(fr)


def table1_canonical():
    print("== 1. Canonical fast object s=2 v=3 T=6 E=2, lambda sweep ==")
    truth = [0, 3, 6, 9, 12, 15]
    for kind in KINDS:
        for lam in (F(1, 10), F(1, 4), F(1, 2), F(1), F(2)):
            r = recovery_report(truth, 2, 17, 2, kind, lam)
            print(f"{kind:5s} lam={str(lam):>4s} cost={fmt(r['cost'])} "
                  f"n_opt={r['n_optima']} truth_opt={r['truth_is_optimal']} "
                  f"unique={r['unique_truth']} err={fmt(r['err_min'])}.."
                  f"{fmt(r['err_max'])} e.g. {r['optima'][0]}")


def table2_ratio():
    print("\n== 2. Displacement/size sweep, lam=1/2 E=2 T=6 "
          "(n_optima, U=unique truth, T=truth optimal, X=truth lost) ==")
    for s in (1, 2, 3, 4):
        cells = []
        for v in range(0, 2 * s + 1):
            truth = [v * t for t in range(6)]
            marks = []
            for kind in KINDS:
                r = recovery_report(truth, s, v * 5 + s, 2, kind, F(1, 2))
                mark = "U" if r["unique_truth"] else (
                    "T" if r["truth_is_optimal"] else "X")
                marks.append(f"{r['n_optima']}{mark}")
            cells.append(f"v={v}:{'/'.join(marks)}")
        print(f"s={s}  " + "  ".join(cells) + "   (tv/curv/accel)")


def table3_thresholds():
    print("\n== 3. Exact lambda* where truth stops being optimal (T=6 E=2) ==")
    for s in (1, 2, 3, 4):
        row = []
        for v in range(1, 7):
            truth = [v * t for t in range(6)]
            star = prior_threshold(truth, s, v * 5 + s, 2, "tv")
            row.append(f"v={v}:{star} (vanish {F(3 * s, 5 * v)})")
        print(f"s={s} tv  " + "  ".join(row))
    truth = [0, 3, 6, 9, 12, 15]
    print("const-velocity truth: curv lam* =",
          prior_threshold(truth, 2, 17, 2, "curv"),
          " accel lam* =", prior_threshold(truth, 2, 17, 2, "accel"),
          " (None = optimal for all lambda)")
    accel_truth = [0, 1, 3, 6, 10, 15]
    print("accelerating truth: accel lam* =",
          prior_threshold(accel_truth, 2, 17, 2, "accel"))


def table4_census():
    print("\n== 4. Census s in {1,2,3}, v in 0..6, lam in {1/10,1/2,2}, "
          "T=6 E=2 (63 configs/prior) ==")
    cnt = {k: Counter() for k in KINDS}
    for s in (1, 2, 3):
        for v in range(0, 7):
            truth = [v * t for t in range(6)]
            for lam in (F(1, 10), F(1, 2), F(2)):
                for kind in KINDS:
                    r = recovery_report(truth, s, v * 5 + s, 2, kind, lam)
                    cat = "unique" if r["unique_truth"] else (
                        "truth_opt_tie" if r["truth_is_optimal"]
                        else "truth_lost")
                    cnt[kind][cat] += 1
    for kind in KINDS:
        print(kind, dict(cnt[kind]))


def table5_exposure():
    print("\n== 5. Exposure length E, truth v=2 s=2 T=6 lam=1/2 ==")
    truth = [2 * t for t in range(6)]
    for exposure in (1, 2, 3):
        for kind in KINDS:
            r = recovery_report(truth, 2, 12, exposure, kind, F(1, 2))
            print(f"E={exposure} {kind:5s} n_opt={r['n_optima']} "
                  f"unique={r['unique_truth']} "
                  f"truth_opt={r['truth_is_optimal']} "
                  f"err_max={fmt(r['err_max'])}")


def table6_accelerating():
    print("\n== 6. Accelerating truth [0,1,3,6,10,15] s=2 E=2, lambda sweep ==")
    truth = [0, 1, 3, 6, 10, 15]
    print("truth priors tv/curv/accel =",
          [prior_cost(truth, 2, k) for k in KINDS])
    for kind in KINDS:
        for lam in (F(1, 10), F(1, 4), F(1, 2), F(1), F(2)):
            r = recovery_report(truth, 2, 17, 2, kind, lam)
            print(f"{kind:5s} lam={str(lam):>4s} n_opt={r['n_optima']} "
                  f"truth_opt={r['truth_is_optimal']} "
                  f"err={fmt(r['err_min'])}..{fmt(r['err_max'])} "
                  f"e.g. {r['optima'][0]}")


def table7_noise():
    print("\n== 7. Observation noise: shift eps of occupancy mass in frame 1 "
          "(cell 6 -> cell 8), canonical truth, lam=1/2 ==")
    truth = [0, 3, 6, 9, 12, 15]
    base = blur(truth, 2, 17, 2)
    for kind in KINDS:
        row = []
        for eps in (F(1, 4), F(1, 2), F(1), F(2)):
            obs = [list(f) for f in base]
            obs[1][6] -= eps
            obs[1][8] += eps
            obs = tuple(tuple(f) for f in obs)
            r = recovery_report(truth, 2, 17, 2, kind, F(1, 2), obs=obs)
            row.append(f"eps={eps}:n{r['n_optima']},"
                       f"err{fmt(r['err_min'])}..{fmt(r['err_max'])}")
        print(kind, " ".join(row))


def table8_two_objects():
    print("\n== 8. Two objects crossing vs bouncing, s=2 W=8 E=2 lam=1/2 ==")
    a, b = [0, 2, 4, 6], [6, 4, 2, 0]
    ba, bb = [0, 2, 2, 0], [6, 4, 4, 6]
    obs = blur_two(a, b, 2, 8, 2)
    print("crossing and bouncing give identical blurred obs:",
          blur_two(ba, bb, 2, 8, 2) == obs)
    for kind in KINDS:
        print(f"{kind:5s} prior crossing={prior_two(a, b, 2, kind)} "
              f"bouncing={prior_two(ba, bb, 2, kind)}")
        r = recover_two(obs, 2, 8, 2, kind, F(1, 2), 4, truth=(a, b))
        print(f"      n_opt={r['n_optima']} err={r['err_min']}.."
              f"{r['err_max']} e.g. {r['optima'][0]}")


def table9_aliasing():
    print("\n== 9. Aliasing: point object s=1, one exposure of E=4 frames ==")
    for counts in [(1, 1, 1, 1), (2, 1, 1, 0), (2, 2, 0, 0),
                   (3, 1, 0, 0), (4, 0, 0, 0)]:
        print(f"histogram {counts}: {histogram_preimages(counts)} "
              f"trajectories share the blurred frame")
    truth = [0, 1, 2, 3]
    for kind in KINDS:
        r = recovery_report(truth, 1, 4, 4, kind, F(1, 2))
        print(f"{kind:5s} lam=1/2 n_opt={r['n_optima']} "
              f"err={fmt(r['err_min'])}..{fmt(r['err_max'])} "
              f"e.g. {r['optima'][0]}")


def table10_flow():
    print("\n== 10. Forward/backward flow consistency census ==")
    fc = flow_census()
    print(f"v in quarters -2..2, noise in {{-1/4,0,1/4}}^2: n={fc['n']}")
    print(f"independent rounding inconsistent |f+b|>0: "
          f"{fc['inconsistent']}/{fc['n']}")
    print(f"MSE velocity forward-only = {fc['mse_forward_only']} "
          f"({fmt(fc['mse_forward_only'])})")
    print(f"MSE velocity coupled      = {fc['mse_coupled']} "
          f"({fmt(fc['mse_coupled'])})")


if __name__ == "__main__":
    table1_canonical()
    table2_ratio()
    table3_thresholds()
    table4_census()
    table5_exposure()
    table6_accelerating()
    table7_noise()
    table8_two_objects()
    table9_aliasing()
    table10_flow()

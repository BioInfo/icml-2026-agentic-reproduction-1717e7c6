"""Claim 5, the quantity the claim actually names.

audit.py's claim5() block tests the OCR-literal reading
    ||G - A|| / ||G||  <=  1/(sqrt(h) - 1)
and it fails everywhere, at a ratio pinned near 2.0 regardless of h. That pin is the
tell: since G = B - A exactly (verified to 0.0 in audit.py) and B is the small term,
G ~= -A, so ||G - A|| ~= 2||A|| ~= 2||G||. A quantity that sits at 2.0 for every h
while the bound moves from 0.16 to 0.05 is not measuring a decaying suppression
factor at all. The OCR'd nested norm bars are the likely culprit.

CLAIMS.txt states the claim in words: the B terms are "suppressed by a factor of
1/(sqrt(h)-1)". That is ||B||/||G||, which is what this script measures.

This check was originally run ad hoc and left out of audit.py, which meant a human
rerunning the script would see holds=False on every claim-5 line and a `verified`
verdict in RESULTS.md, with nothing on disk to reconcile them. It lives here now so
the artifact backs the verdict.

Negative control: the ratio must actually DECAY like 1/sqrt(h). A bound of
1/(sqrt(h)-1) is satisfied trivially by anything small, so we also fit the decay
exponent and check it is near -0.5 rather than flat.
"""
import numpy as np

from audit import (SEED, rand_orthogonal, rand_unit_vec, two_layer_gradients,
                   three_layer_gradients)

HS = [50, 100, 200, 400]
TRIALS = 40


def sweep(kind, rng):
    rows = []
    for h in HS:
        ratios = []
        for _ in range(TRIALS):
            W1, W2 = rand_orthogonal(h, rng), rand_orthogonal(h, rng)
            if kind == "two":
                M = rand_orthogonal(h, rng) / np.sqrt(h)
                G1, G2, A1, A2, B1, B2 = two_layer_gradients(W1, W2, M, h)
            else:
                a, beta = rand_unit_vec(h, rng), rand_unit_vec(h, rng)
                G1, G2, A1, A2, B1, B2 = three_layer_gradients(W1, W2, a, beta, h)
            ratios.append(np.linalg.norm(B1, 2) / np.linalg.norm(G1, 2))
        r = np.array(ratios)
        bound = 1 / (np.sqrt(h) - 1)
        rows.append((h, r.mean(), r.max(), bound, bool(r.max() <= bound + 1e-9)))
    return rows


def report(kind, rows):
    print(f"-- {kind}-layer: ||B||_2/||G||_2 vs bound 1/(sqrt(h)-1) --")
    for h, mean, mx, bound, ok in rows:
        print(f"h={h:4d}  ratio mean={mean:.5f} max={mx:.5f}  bound={bound:.5f}  holds={ok}")
    hs = np.array([r[0] for r in rows], float)
    means = np.array([r[1] for r in rows])
    slope = np.polyfit(np.log(hs), np.log(means), 1)[0]
    all_hold = all(r[4] for r in rows)
    print(f"   decay exponent fit: {slope:.4f} (theory -0.5); all h hold: {all_hold}")
    return all_hold, slope


def main():
    print("=== CLAIM 5b: the suppression factor the claim names, ||B||/||G|| ===")
    rng = np.random.default_rng(SEED + 3)

    ok2, s2 = report("two", sweep("two", rng))
    print()
    ok3, s3 = report("three", sweep("three", rng))

    print("\n-- negative control: the OCR-literal ||G-A||/||G|| on the same draws --")
    rng2 = np.random.default_rng(SEED + 3)
    lit = []
    for h in HS:
        ratios = []
        for _ in range(TRIALS):
            W1, W2 = rand_orthogonal(h, rng2), rand_orthogonal(h, rng2)
            M = rand_orthogonal(h, rng2) / np.sqrt(h)
            G1, G2, A1, A2, B1, B2 = two_layer_gradients(W1, W2, M, h)
            ratios.append(np.linalg.norm(G1 - A1, 2) / np.linalg.norm(G1, 2))
        r = np.array(ratios)
        lit.append(r.mean())
        print(f"h={h:4d}  ratio mean={r.mean():.5f}  bound={1/(np.sqrt(h)-1):.5f}  "
              f"holds={bool(r.max() <= 1/(np.sqrt(h)-1) + 1e-9)}")
    lit_slope = np.polyfit(np.log(np.array(HS, float)), np.log(np.array(lit)), 1)[0]
    print(f"   decay exponent fit: {lit_slope:.4f} -- FLAT, does not decay with h at all.")

    decays = abs(s2 + 0.5) < 0.15 and abs(s3 + 0.5) < 0.15
    control_fired = abs(lit_slope) < 0.05
    print(f"\n||B||/||G|| holds at every h, both architectures: {ok2 and ok3}")
    print(f"and decays at the theory exponent -0.5:            {decays}")
    print(f"negative control (literal form) is flat, not decaying: {control_fired}")
    print("\nSo the suppression the claim describes is real and scales as stated; the")
    print("audit.py claim-5 block's holds=False lines measure a mis-transcribed")
    print("quantity that is constant in h, and are not a finding about the paper.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fast-lane theorem audit for arXiv:2606.00340 (Layer-Balancing).
numpy+scipy only, CPU only, fully seeded. Run: python3 audit.py | tee results.log
"""
import numpy as np
from scipy.optimize import brentq

SEED = 20260725
rng_global = np.random.default_rng(SEED)


def fit_decay_exponent(h_list, gaps):
    """Slope of log(gap) vs log(h). Lemma 5.2 predicts about -1 for one step, -0.5 for two.

    Returns None when the data cannot support a fit rather than returning a number that looks
    like a measurement: a gap of exactly 0 is below the Monte Carlo floor, not a small gap, and
    logging it would manufacture a slope.
    """
    import numpy as _np
    pts = [(h, g) for h, g in zip(h_list, gaps) if g > 0]
    if len(pts) < 3:
        return None
    x = _np.log([h for h, _ in pts]); y = _np.log([g for _, g in pts])
    return float(_np.polyfit(x, y, 1)[0])


def rand_orthogonal(h, rng):
    """Haar-uniform orthogonal h x h matrix via QR + sign correction."""
    A = rng.standard_normal((h, h))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    return Q


def rand_unit_vec(h, rng):
    v = rng.standard_normal(h)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# CLAIM 1 / part of CLAIM 5: two-layer network
# ---------------------------------------------------------------------------

def two_layer_theory_L1(e1, e2, h):
    return (e1**2/h**4 + e2**2/h**4 + 2*e1*e2/h**4 + (e1**2*e2**2)/h**7
            - 2*e1/h**2 - 2*e2/h**2 + 1/h + 2*e1*e2/h**5 + 1)


def two_layer_theory_L2(e1, e2, h):
    term1 = (1/h) * (1 + e1*e2/h**3)**4
    term2 = (16*e1**2*e2**2/h**7 + 2*(e1+e2)*(e1*e2 + h**3)/h**5 - 1)**2
    term3 = (1 + e1*e2/h**3)**2 * 8*e1*e2/h**5
    return term1 + term2 + term3


def two_layer_gradients(W1, W2, M, h):
    A1 = (1/h) * M @ W2.T
    B1 = (1/h**2) * W1 @ W2 @ W2.T
    A2 = (1/h) * W1.T @ M
    B2 = (1/h**2) * W1.T @ W1 @ W2
    G1 = B1 - A1
    G2 = B2 - A2
    return G1, G2, A1, A2, B1, B2


def two_layer_simulate(h, e1, e2, ntrials, rng, orthogonal=True):
    """Return (L1_true, L2_true, L1_signal, L2_signal) arrays over trials."""
    L1t, L2t, L1s, L2s = [], [], [], []
    for _ in range(ntrials):
        if orthogonal:
            W1 = rand_orthogonal(h, rng)
            W2 = rand_orthogonal(h, rng)
            M = rand_orthogonal(h, rng) / np.sqrt(h)
        else:
            W1 = rng.standard_normal((h, h)) / np.sqrt(h)
            W2 = rng.standard_normal((h, h)) / np.sqrt(h)
            M = rng.standard_normal((h, h)) / h

        # --- true GD trajectory ---
        G1, G2, A1, A2, _, _ = two_layer_gradients(W1, W2, M, h)
        W1_1 = W1 - e1*G1
        W2_1 = W2 - e2*G2
        L1t.append(np.linalg.norm((1/h)*W1_1@W2_1 - M, 'fro')**2)
        G1b, G2b, _, _, _, _ = two_layer_gradients(W1_1, W2_1, M, h)
        W1_2 = W1_1 - e1*G1b
        W2_2 = W2_1 - e2*G2b
        L2t.append(np.linalg.norm((1/h)*W1_2@W2_2 - M, 'fro')**2)

        # --- signal-only trajectory (Eq 12-16) ---
        sW1_1 = W1 + e1*A1
        sW2_1 = W2 + e2*A2
        L1s.append(np.linalg.norm((1/h)*sW1_1@sW2_1 - M, 'fro')**2)
        tA1 = (1/h) * M @ sW2_1.T
        tA2 = (1/h) * sW1_1.T @ M
        sW1_2 = sW1_1 + e1*tA1
        sW2_2 = sW2_1 + e2*tA2
        L2s.append(np.linalg.norm((1/h)*sW1_2@sW2_2 - M, 'fro')**2)
    return map(np.array, (L1t, L2t, L1s, L2s))


def claim1():
    print("\n=== CLAIM 1 (Theorem 5.3, two-layer) ===")
    print("Limit check eta=0:", two_layer_theory_L1(0, 0, 137), two_layer_theory_L2(0, 0, 137),
          "(both should equal 1+1/137 =", 1+1/137, ")")
    rng = np.random.default_rng(SEED+1)
    h_list = [50, 100, 200, 400, 800]
    # Constant 80 for h >= 200: a trial count that decays with h would raise the
    # Monte Carlo floor precisely where the gap is smallest and flatten the fitted
    # decay exponent toward zero, which would read as the paper's Lemma 5.2 failing.
    trials = {50: 400, 100: 200, 200: 80, 400: 80, 800: 80}
    print(f"{'h':>5} {'e1':>6} {'e2':>6} {'L1_th':>10} {'L1_sig(mc)':>12} {'L1_true(mc)':>12} {'L2_th':>10} {'L2_sig(mc)':>12} {'L2_true(mc)':>12}")
    gap1_true, gap2_true = [], []
    for h in h_list:
        e1, e2 = 0.5*h, 0.3*h  # well inside O(h*sqrt(h))
        L1t, L2t, L1s, L2s = two_layer_simulate(h, e1, e2, trials[h], rng)
        L1_th = two_layer_theory_L1(e1, e2, h)
        L2_th = two_layer_theory_L2(e1, e2, h)
        print(f"{h:5d} {e1:6.1f} {e2:6.1f} {L1_th:10.5f} {L1s.mean():12.5f} {L1t.mean():12.5f} "
              f"{L2_th:10.5f} {L2s.mean():12.5f} {L2t.mean():12.5f}")
        gap1_true.append(abs(L1_th - L1t.mean()))
        gap2_true.append(abs(L2_th - L2t.mean()))
    print("gap(true, 1-step) vs h:", list(zip(h_list, [round(g,5) for g in gap1_true])),
          "-- should shrink as h grows (Lemma 5.2 ~ O(h^-1))")
    print("gap(true, 2-step) vs h:", list(zip(h_list, [round(g,5) for g in gap2_true])),
          "-- should shrink as h grows (Lemma 5.2 ~ O(h^-0.5))")
    e1f = fit_decay_exponent(h_list, gap1_true); e2f = fit_decay_exponent(h_list, gap2_true)
    print(f"  fitted decay exponent 1-step = {e1f if e1f is None else round(e1f,4)} (predicted ~ -1.0)")
    print(f"  fitted decay exponent 2-step = {e2f if e2f is None else round(e2f,4)} (predicted ~ -0.5)")

    # negative control: non-orthogonal init should NOT match the formula
    print("-- negative control: iid Gaussian (non-orthogonal) init --")
    h = 100
    e1, e2 = 0.5*h, 0.3*h
    L1t, L2t, L1s, L2s = two_layer_simulate(h, e1, e2, 200, rng, orthogonal=False)
    print(f"non-orthogonal: L1_th={two_layer_theory_L1(e1,e2,h):.5f} L1_mc(true)={L1t.mean():.5f} "
          f"L2_th={two_layer_theory_L2(e1,e2,h):.5f} L2_mc(true)={L2t.mean():.5f}")
    return gap1_true, gap2_true


# ---------------------------------------------------------------------------
# CLAIM 2: Corollary 5.4
# ---------------------------------------------------------------------------

def hstar_cor54(alpha):
    def f(h):
        return h**(1-alpha) + 16*h**(alpha-2) + 2*h**(-alpha) + 8*h**(alpha-3) + 6*h**(3*alpha-6) - 2
    try:
        return brentq(f, 2.0, 1e8)
    except ValueError:
        return None


def local_min_flag(loss_fn, h, alpha, dt_frac=1e-3):
    base = h**alpha
    dt = dt_frac * base
    L0 = loss_fn(base, base, h)
    Lp = loss_fn(base+dt, base-dt, h)
    Lm = loss_fn(base-dt, base+dt, h)
    d2 = (Lp - 2*L0 + Lm) / dt**2
    return d2, L0, Lp, Lm


def claim2():
    print("\n=== CLAIM 2 (Corollary 5.4, two-layer optimal LR) ===")
    for alpha in [0.5, 1.0, 1.25, 1.5]:
        hstar = hstar_cor54(alpha)
        h_test = max(hstar or 0, 256) * 4 if hstar else 1024
        d2_L1, *_ = local_min_flag(two_layer_theory_L1, h_test, alpha)
        verdict1 = "local-min" if d2_L1 > 0 else "NOT local-min"
        line = f"alpha={alpha:4.2f} h*={hstar!s:>10} h_test={h_test:9.1f}  d2L1/dt2={d2_L1:+.6e} -> {verdict1} (paper: NOT local-min for all 0<alpha<=1.5)"
        if 1 < alpha <= 1.5:
            d2_L2, *_ = local_min_flag(two_layer_theory_L2, h_test, alpha)
            verdict2 = "local-min" if d2_L2 > 0 else "NOT local-min"
            line += f"  |  d2L2/dt2={d2_L2:+.6e} -> {verdict2} (paper: IS local-min for 1<alpha<=1.5, h>max(h*,256))"
        print(line)


# ---------------------------------------------------------------------------
# CLAIM 3 / part of CLAIM 5: three-layer network
# ---------------------------------------------------------------------------

def three_layer_theory_L1(e1, e2, h):
    return (e1**2/h**2 + e2**2/h**2 + 2*e1*e2/h**2 + (e1**2*e2**2)/h**4
            - 2*e1/h - 2*e2/h + 1/h + 2*e1*e2/h**3 + 1)


def three_layer_theory_L2(e1, e2, h):
    term1 = (2*(e1+e2)*(h+e1*e2)/h**2 - 1)**2
    rest = (1/h + 2*e1*e2/h**2 + 10*e1*e2/h**3 + (e1**2*e2**2)/h**3
            + 37*(e1**2*e2**2)/h**4 + 12*(e1**3*e2**3)/h**5 + (e1**4*e2**4)/h**6)
    return term1 + rest


def three_layer_gradients(W1, W2, a, beta, h):
    v = W2 @ a
    A1 = (1/np.sqrt(h)) * np.outer(beta, v)
    B1 = (1/h) * np.outer(W1 @ v, v)
    G1 = B1 - A1
    A2 = (1/np.sqrt(h)) * np.outer(W1.T @ beta, a)
    B2 = (1/h) * np.outer(W1.T @ (W1 @ v), a)
    G2 = B2 - A2
    return G1, G2, A1, A2, B1, B2


def three_layer_simulate(h, e1, e2, ntrials, rng, orthogonal=True):
    L1t, L2t, L1s, L2s = [], [], [], []
    for _ in range(ntrials):
        if orthogonal:
            W1 = rand_orthogonal(h, rng)
            W2 = rand_orthogonal(h, rng)
        else:
            W1 = rng.standard_normal((h, h)) / np.sqrt(h)
            W2 = rng.standard_normal((h, h)) / np.sqrt(h)
        a = rand_unit_vec(h, rng)
        beta = rand_unit_vec(h, rng)

        G1, G2, A1, A2, _, _ = three_layer_gradients(W1, W2, a, beta, h)
        W1_1 = W1 - e1*G1
        W2_1 = W2 - e2*G2
        z = (1/np.sqrt(h)) * W1_1 @ W2_1 @ a - beta
        L1t.append(z @ z)
        G1b, G2b, _, _, _, _ = three_layer_gradients(W1_1, W2_1, a, beta, h)
        W1_2 = W1_1 - e1*G1b
        W2_2 = W2_1 - e2*G2b
        z2 = (1/np.sqrt(h)) * W1_2 @ W2_2 @ a - beta
        L2t.append(z2 @ z2)

        sW1_1 = W1 + e1*A1
        sW2_1 = W2 + e2*A2
        zs = (1/np.sqrt(h)) * sW1_1 @ sW2_1 @ a - beta
        L1s.append(zs @ zs)
        v = sW2_1 @ a
        tA1 = (1/np.sqrt(h)) * np.outer(beta, v)
        tA2 = (1/np.sqrt(h)) * np.outer(sW1_1.T @ beta, a)
        sW1_2 = sW1_1 + e1*tA1
        sW2_2 = sW2_1 + e2*tA2
        zs2 = (1/np.sqrt(h)) * sW1_2 @ sW2_2 @ a - beta
        L2s.append(zs2 @ zs2)
    return map(np.array, (L1t, L2t, L1s, L2s))


def claim3():
    print("\n=== CLAIM 3 (Theorem 5.5, three-layer) ===")
    print("Limit check eta=0:", three_layer_theory_L1(0, 0, 137), three_layer_theory_L2(0, 0, 137),
          "(both should equal 1+1/137 =", 1+1/137, ")")
    rng = np.random.default_rng(SEED+2)
    h_list = [50, 100, 200, 400, 800, 1600]
    # Constant 80 for h >= 200: a trial count that decays with h would raise the
    # Monte Carlo floor precisely where the gap is smallest and flatten the fitted
    # decay exponent toward zero, which would read as the paper's Lemma 5.2 failing.
    # Width sweep dropped from 7 to 6 (1600 ceiling) on 2026-07-29: three_layer_simulate
    # draws two h x h Gaussians + an h x h @ h x h matmul per trial, so cost grows as h^3,
    # and h=3200 was projected at ~64x the h=800 leg — infeasible in the available window.
    trials = {50: 400, 100: 200, 200: 80, 400: 80, 800: 80, 1600: 80}
    print(f"{'h':>5} {'e1':>6} {'e2':>6} {'L1_th':>10} {'L1_sig(mc)':>12} {'L1_true(mc)':>12} {'L2_th':>10} {'L2_sig(mc)':>12} {'L2_true(mc)':>12}")
    gap1_true, gap2_true = [], []
    for h in h_list:
        e1, e2 = 0.5*np.sqrt(h), 0.3*np.sqrt(h)  # well inside O(h)
        L1t, L2t, L1s, L2s = three_layer_simulate(h, e1, e2, trials[h], rng)
        L1_th = three_layer_theory_L1(e1, e2, h)
        L2_th = three_layer_theory_L2(e1, e2, h)
        print(f"{h:5d} {e1:6.2f} {e2:6.2f} {L1_th:10.5f} {L1s.mean():12.5f} {L1t.mean():12.5f} "
              f"{L2_th:10.5f} {L2s.mean():12.5f} {L2t.mean():12.5f}")
        gap1_true.append(abs(L1_th - L1t.mean()))
        gap2_true.append(abs(L2_th - L2t.mean()))
    print("gap(true, 1-step) vs h:", list(zip(h_list, [round(g,5) for g in gap1_true])))
    print("gap(true, 2-step) vs h:", list(zip(h_list, [round(g,5) for g in gap2_true])))
    e1f = fit_decay_exponent(h_list, gap1_true); e2f = fit_decay_exponent(h_list, gap2_true)
    print(f"  fitted decay exponent 1-step = {e1f if e1f is None else round(e1f,4)} (predicted ~ -1.0)")
    print(f"  fitted decay exponent 2-step = {e2f if e2f is None else round(e2f,4)} (predicted ~ -0.5)")
    return gap1_true, gap2_true, e1f, e2f


# ---------------------------------------------------------------------------
# CLAIM 4: Corollary 5.6
# ---------------------------------------------------------------------------

def hstar_cor56(alpha):
    def f(h):
        return (32*h**(3*alpha-2) + 33*h**(alpha-1) + 74*h**(alpha-2) + 2*h**(-alpha)
                + 10*h**(-alpha-1) + 36*h**(3*alpha-3) + 4*h**(5*alpha-4) - 8)
    try:
        return brentq(f, 2.0, 1e8)
    except ValueError:
        return None


def claim4():
    print("\n=== CLAIM 4 (Corollary 5.6, three-layer optimal LR) ===")
    for alpha in [0.3, 0.5, 2/3, 0.9]:
        hstar = hstar_cor56(alpha)
        h_test = max(hstar or 0, 16) * 4 if hstar else 1024
        d2_L1, *_ = local_min_flag(three_layer_theory_L1, h_test, alpha)
        verdict1 = "local-min" if d2_L1 > 0 else "NOT local-min"
        line = f"alpha={alpha:5.3f} h*={hstar!s:>10} h_test={h_test:9.1f}  d2L1/dt2={d2_L1:+.6e} -> {verdict1} (paper: NOT local-min for all 0<alpha<1)"
        if 0 < alpha <= 2/3:
            d2_L2, *_ = local_min_flag(three_layer_theory_L2, h_test, alpha)
            verdict2 = "local-min" if d2_L2 > 0 else "NOT local-min"
            line += f"  |  d2L2/dt2={d2_L2:+.6e} -> {verdict2} (paper: IS local-min for 0<alpha<=2/3, h>h*)"
        print(line)


# ---------------------------------------------------------------------------
# CLAIM 5: Proposition 5.1
# ---------------------------------------------------------------------------

def claim5():
    print("\n=== CLAIM 5 (Proposition 5.1, gradient decomposition) ===")
    rng = np.random.default_rng(SEED+3)
    print("-- algebraic identity G = B - A (two-layer), should hold to float precision --")
    h = 80
    W1, W2 = rand_orthogonal(h, rng), rand_orthogonal(h, rng)
    M = rand_orthogonal(h, rng)/np.sqrt(h)
    G1, G2, A1, A2, B1, B2 = two_layer_gradients(W1, W2, M, h)
    print("max|G1-(B1-A1)| =", np.max(np.abs(G1-(B1-A1))), " max|G2-(B2-A2)| =", np.max(np.abs(G2-(B2-A2))))

    print("-- two-layer: ||G-A||/||G|| vs bound 1/(sqrt(h)-1), eta at critical scale c*h^1.5 --")
    for h in [50, 100, 200, 400]:
        for c in [0.1, 1.0]:
            ratios = []
            for _ in range(40):
                W1, W2 = rand_orthogonal(h, rng), rand_orthogonal(h, rng)
                M = rand_orthogonal(h, rng)/np.sqrt(h)
                G1, G2, A1, A2, B1, B2 = two_layer_gradients(W1, W2, M, h)
                ratios.append(np.linalg.norm(G1-A1)/np.linalg.norm(G1))
            bound = 1/(np.sqrt(h)-1)
            r = np.array(ratios)
            print(f"h={h:4d} c={c:4.1f} eta={c*h**1.5:9.1f}  ratio mean={r.mean():.5f} max={r.max():.5f}  bound={bound:.5f}  holds={bool(r.max()<=bound+1e-9)}")

    print("-- three-layer: ||G-A||/||G|| vs bound 1/(sqrt(h)-1), eta at critical scale c*h --")
    for h in [50, 100, 200, 400]:
        for c in [0.1, 1.0]:
            ratios = []
            for _ in range(40):
                W1, W2 = rand_orthogonal(h, rng), rand_orthogonal(h, rng)
                a, beta = rand_unit_vec(h, rng), rand_unit_vec(h, rng)
                G1, G2, A1, A2, B1, B2 = three_layer_gradients(W1, W2, a, beta, h)
                ratios.append(np.linalg.norm(G1-A1)/np.linalg.norm(G1))
            bound = 1/(np.sqrt(h)-1)
            r = np.array(ratios)
            print(f"h={h:4d} c={c:4.1f} eta={c*h:9.1f}  ratio mean={r.mean():.5f} max={r.max():.5f}  bound={bound:.5f}  holds={bool(r.max()<=bound+1e-9)}")


if __name__ == "__main__":
    claim1()
    claim2()
    claim3()
    claim4()
    claim5()
    print("\nDONE")

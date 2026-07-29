#!/usr/bin/env python3
"""Emit EVAL.md: the node's comparable summary.

Every node in this tree runs the same run.sh over different committed code, so EVAL.md is the
only thing compared between a baseline and its children. It therefore records the QUANTITIES,
never a verdict word: verdicts are assigned by a human against the anchored claim text, and a
node that grades itself would let a scale change look like a reproduction result.
"""
import pathlib
import re

res = pathlib.Path("results.log").read_text(errors="replace") if pathlib.Path("results.log").exists() else ""
c5 = pathlib.Path("claim5b.log").read_text(errors="replace") if pathlib.Path("claim5b.log").exists() else ""

out = ["# EVAL", "", "Layer-wise learning-rate dynamics, anchored claims C1-C5. Numbers only.", ""]

# Widths swept, per claim block, from the fixed-width tables.
for m in re.finditer(r"=== (CLAIM \d+)[^=]*===(.*?)(?==== CLAIM|\Z)", res, re.S):
    name, body = m.group(1), m.group(2)
    hs = re.findall(r"^\s*(\d+)\s+[\d.]+\s+[\d.]+\s", body, re.M)
    gaps = re.findall(r"gap\(true, (\d)-step\) vs h: \[(.*?)\]", body)
    out.append(f"## {name}")
    if hs:
        out.append(f"- widths swept: {', '.join(hs)}  (n={len(hs)})")
    for step, g in gaps:
        vals = re.findall(r"np\.float64\(([-\d.e]+)\)", g)
        if vals:
            out.append(f"- gap({step}-step) worst={max(float(v) for v in vals):.3g} "
                       f"final={float(vals[-1]):.3g}")
    for a in re.findall(r"alpha=([\d.]+).*?d2L1/dt2=([-+\de.]+)", body):
        out.append(f"- alpha={a[0]}: d2L1/dt2={a[1]}")
    # CLAIM 3's fitted decay exponents, recorded alongside its gaps.
    if name == "CLAIM 3":
        for line in body.splitlines():
            mm = re.search(r"fitted decay exponent (\d)-step\s*=\s*(-?[\d.]+|None)", line)
            if mm:
                step, val = mm.group(1), mm.group(2)
                pred = "-1.0" if step == "1" else "-0.5"
                out.append(f"- fitted decay exponent {step}-step = {val} (predicted ~ {pred})")
        # Whether each gap series actually decreases at every step. A fitted slope over a
        # series that rises somewhere is a slope through Monte Carlo noise, not a decay law,
        # so record the monotonicity and the worst upward step next to the slope rather than
        # letting the slope be read on its own.
        for step in ("1", "2"):
            mm = re.search(rf"gap\(true, {step}-step\) vs h: \[(.*?)\]\n", body, re.S)
            if not mm:
                continue
            pts = re.findall(r"\((\d+),\s*np\.float64\(([\deE.+-]+)\)\)", mm.group(1))
            if len(pts) < 2:
                continue
            hs = [int(p[0]) for p in pts]
            gs = [float(p[1]) for p in pts]
            rises = [(hs[i], hs[i + 1], gs[i + 1] / gs[i])
                     for i in range(len(gs) - 1) if gs[i + 1] > gs[i]]
            if rises:
                h0, h1, r = max(rises, key=lambda x: x[2])
                out.append(f"- {step}-step gap is NOT monotone: {len(rises)} of {len(gs)-1} steps "
                           f"rise, worst h={h0} to h={h1} by {r:.2f}x, so the fitted slope above "
                           f"is a fit through the Monte Carlo floor rather than a decay law")
            else:
                out.append(f"- {step}-step gap decreases at every step "
                           f"({len(gs)} widths, {gs[0]/gs[-1]:.0f}x total)")
    out.append("")

# Claim 5's fitted decay exponents are the headline scale-sensitive number.
for label, pat in (("two-layer", r"two-layer.*?exponent\s*([-\d.]+)"),
                   ("three-layer", r"three-layer.*?exponent\s*([-\d.]+)")):
    m = re.search(pat, c5, re.S | re.I)
    if m:
        out.append(f"- claim5 {label} fitted exponent: {m.group(1)} (theory -0.5)")
for line in c5.splitlines():
    if re.search(r"holds at every h|decays at the theory exponent|negative control", line):
        out.append(f"- {line.strip()}")

out += ["", "## Provenance", "",
        "- paper: arXiv 2606.00340, anchored claims in `CLAIMS.txt`",
        "- instrument: `audit.py` + `claim5b.py`, numpy/scipy, CPU only",
        f"- results.log {len(res)} bytes, claim5b.log {len(c5)} bytes"]

pathlib.Path("EVAL.md").write_text("\n".join(out) + "\n")
print(f"EVAL.md written, {len(out)} lines")

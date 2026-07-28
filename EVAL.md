# EVAL

Layer-wise learning-rate dynamics, anchored claims C1-C5. Numbers only.

## CLAIM 1
- widths swept: 50, 100, 200, 400, 800  (n=5)
- gap(1-step) worst=0.0002 final=0
- gap(2-step) worst=0.00098 final=1e-05

## CLAIM 2
- alpha=0.50: d2L1/dt2=+0.000000e+00
- alpha=1.00: d2L1/dt2=-7.199780e-15
- alpha=1.25: d2L1/dt2=-1.172413e-13
- alpha=1.50: d2L1/dt2=-3.641530e-12

## CLAIM 3
- widths swept: 50, 100, 200, 400, 800  (n=5)
- gap(1-step) worst=0.00173 final=0.00074
- gap(2-step) worst=0.0379 final=0.0044

## CLAIM 4
- alpha=0.300: d2L1/dt2=-1.681600e-05
- alpha=0.500: d2L1/dt2=-3.121612e-07
- alpha=0.667: d2L1/dt2=-4.127386e-08
- alpha=0.900: d2L1/dt2=-9.573991e-07

## CLAIM 5

- claim5 two-layer fitted exponent: -0.5 (theory -0.5)
- claim5 three-layer fitted exponent: -0.5 (theory -0.5)
- -- negative control: the OCR-literal ||G-A||/||G|| on the same draws --
- ||B||/||G|| holds at every h, both architectures: True
- and decays at the theory exponent -0.5:            True
- negative control (literal form) is flat, not decaying: True

## Provenance

- paper: arXiv 2606.00340, anchored claims in `CLAIMS.txt`
- instrument: `audit.py` + `claim5b.py`, numpy/scipy, CPU only
- results.log 5915 bytes, claim5b.log 1587 bytes

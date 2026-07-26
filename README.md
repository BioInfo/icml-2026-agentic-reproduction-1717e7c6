# ICML 2026 Agentic Reproduction

Reproductions of anchored *theoretical* claims from ICML 2026 submissions, for the HuggingFace +
alphaXiv agentic reproduction challenge. Everything here is CPU-only numpy/scipy and runs in
minutes, so a node costs nothing to re-run.

## The baseline

`arXiv 2606.00340`, "Balancing Learning Rates Across Layers: Exact Two-Step Dynamics and Optimal
Scaling in Linear Neural Networks". Five anchored claims, verbatim in `CLAIMS.txt`.

The instrument checks each claim's closed form against Monte Carlo on the true objective, and
reports the gap as a function of width `h` rather than at a single width, because the paper's own
Lemma 5.2 predicts that gap shrinks with `h`. A single-width check cannot distinguish a correct
closed form from a wrong one.

- `audit.py` covers C1-C4.
- `claim5b.py` covers C5 and carries its negative control: the literal OCR reading of the
  suppression inequality is flat in `h` while its bound falls, which is the positive evidence that
  the literal reading is mis-transcribed rather than false.

## How this tree is meant to grow

`run.sh` is the fixed contract. It is identical on every node and must not be edited: only the
committed code differs between a parent and a child. Each node writes `EVAL.md`, the only artifact
compared across nodes.

`EVAL.md` records **quantities, never verdict words.** Verdicts (`verified` / `toy` /
`inconclusive` / `falsified`) are assigned by a human against the anchored claim text, because a
node that graded itself would let a scale change masquerade as a reproduction result.

Children scale the instrument up, which is the axis that decides whether a claim is confirmable at
all: wider `h`, more Monte Carlo draws, more `alpha` values on the constraint manifold.

## Running

    ./run.sh

Dependencies are numpy and scipy. No GPU, no network, no paid compute.

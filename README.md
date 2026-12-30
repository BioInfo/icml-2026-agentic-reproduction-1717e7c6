# ICML 2026 Agentic Reproduction

Python scripts that check the theory claims of an ICML 2026 submission against simulation. They're for
anyone who wants to re-run or extend the check, and were written for the HuggingFace + alphaXiv agentic
reproduction challenge. Everything uses numpy and scipy on a CPU and runs in minutes.

## The paper

`arXiv 2606.00340`, "Balancing Learning Rates Across Layers: Exact Two-Step Dynamics and Optimal
Scaling in Linear Neural Networks". The five claims are in `CLAIMS.txt`.

The scripts compare the formula in each claim with a Monte Carlo run of the true objective and report the gap at several widths `h`. The paper's Lemma 5.2 predicts that the gap shrinks as `h`
grows, so a check at one width can't tell a correct formula from a wrong one.

- `audit.py` covers claims 1 to 4. Its claim 5 block tests the literal OCR reading of the inequality.
- `claim5b.py` covers claim 5 and has a negative control. With the literal OCR reading, the ratio stays
  flat in `h` while its bound falls, which is the evidence that the inequality was mis-transcribed
  rather than false.

## Running

    pip install -r requirements.txt
    ./run.sh

It needs no GPU, no network and no paid compute. It writes `results.log`, `claim5b.log` and `EVAL.md`.

## Adding to it

Later versions branch off this one as child nodes. In a child node, change only the code. `run.sh` stays
the same on every node, so don't edit it.

`EVAL.md` is the file that gets compared between nodes. It only has numbers in it. A person
assigns the verdict (`verified`, `toy`, `inconclusive` or `falsified`) by reading the claim text,
because a node that graded itself could pass off a change of scale as a reproduction result.

Children make the check bigger: wider `h`, more Monte Carlo draws, and more `alpha` values. Some
claims can't be confirmed without that.

## License

MIT

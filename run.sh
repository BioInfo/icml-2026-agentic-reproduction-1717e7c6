#!/usr/bin/env bash
# The run contract for every node in this tree. Identical on every node, per orx cardinal rule 2:
# only the committed code may differ between nodes, never this command.
set -uo pipefail
python3 audit.py            2>&1 | tee results.log
python3 claim5b.py          2>&1 | tee claim5b.log
python3 make_eval.py

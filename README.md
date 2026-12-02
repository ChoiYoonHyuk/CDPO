# Certifying Classifier Decisions from Partially Oriented Graphs

The three scripts verify predictions of frozen classifiers. A certificate means that every directed graph compatible with the released fields gives the same winning class. The classifier can still be wrong about the ground-truth label.

| Script | What it computes |
| --- | --- |
| `orientation.py` | Finds reversible arcs, verifies the sharp one-hop margin for a candidate and rival class, and selects the next direction to inspect when a local margin is inconclusive. |
| `bitcoin.py` | Tests every rival class using a target's contact list and native sender and recipient counts. The hidden transfer directions enter only the subsequent check against the directed source. |
| `dirgcn.py` | Propagates lower and upper score bounds through a three-layer Dir-GCN using degrees and identified mutual contacts. A positive lower margin certifies a prediction. |

## Run the included example

Python 3.12 and NumPy 2.3.5 were used for the checks below.

```sh
python -m pip install numpy==2.3.5
python orientation.py
```

`roman_empire.json` is a four-vertex component from Roman-Empire, split 0. For target 249, the margin of class 5 over class 4 changes from **0.092691** on the supplied orientation to **−0.308118** in the worst compatible orientation. The script verifies the archived flow and its optimality certificate. It also runs the paper's triangle example: at intercept +1 the class is known immediately; at −1, inspecting AB determines it. To solve the circulation again, install `ortools==9.14.6206` and run `python orientation.py --solve`.

## Source in the evidence archive

The scripts collect the routines used for these experiments and give them standalone command-line entry points. The affine solver and certificate checks come from `prior/shared/solver/`, and the inspection rule from `targets/study.py`. The Bitcoin calculation comes from `bitcoin_features/native_rules.py` and `bitcoin_features/verify.py`. The Dir-GCN calculation uses `ogb/certify.py`, `dirgnn/bounds.py` and the input reader from `dirgnn/replay.py`.

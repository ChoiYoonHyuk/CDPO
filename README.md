# Certifying Classifier Decisions from Partially Oriented Graphs

Core code for the paper by Yoonhyuk Choi and Chong-Kwon Kim. The three scripts verify predictions of frozen classifiers. A certificate means that every directed graph compatible with the released fields gives the same winning class. The classifier can still be wrong about the ground-truth label.

| Script | What it computes |
| --- | --- |
| `orientation.py` | Finds reversible arcs, verifies the sharp one-hop margin for a candidate and rival class, and selects the next direction to inspect when a local margin is inconclusive. |
| `bitcoin.py` | Tests every rival class using a target's contact list and native sender and recipient counts. The hidden transfer directions enter only the subsequent check against the directed source. |
| `dirgcn.py` | Propagates lower and upper score bounds through a three-layer Dir-GCN using degrees and identified mutual contacts. A positive lower margin certifies a prediction. |

## Run the included example

Unzip the package and run these commands from the directory containing this README. Python 3.12 and NumPy 2.3.5 were used for the checks below.

```sh
python -m pip install numpy==2.3.5
python orientation.py
```

`roman_empire.json` is a four-vertex component from Roman-Empire, split 0. For target 249, the margin of class 5 over class 4 changes from **0.092691** on the supplied orientation to **−0.308118** in the worst compatible orientation. The script verifies the archived flow and its optimality certificate. It also runs the paper's triangle example: at intercept +1 the class is known immediately; at −1, inspecting AB determines it. To solve the circulation again, install `ortools==9.14.6206` and run `python orientation.py --solve`.

## Run the benchmark checks

Use the paper's companion `Graph_Reproducibility_Evidence.zip` for the frozen weights, inputs and recorded outputs. The commands below read the archives directly. Supply their paths if they are in another directory.

**Bitcoin.** This uses the same NumPy installation as the first example.

```sh
python bitcoin.py --evidence Graph_Reproducibility_Evidence.zip
```

Expected across ten fits: **3,450 test assignments, 1,561 certified, 1,512 matches and 49 disagreements** with the symmetric export. An entity can appear in more than one fit. The evidence archive contains the authors' processed target neighborhoods from [BitcoinTemporalGraph v3](https://doi.org/10.6084/m9.figshare.26305093.v3), by Hugo Schnoering and Michalis Vazirgiannis, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**ogbn-arxiv.** The first run below checks a three-vertex example. For the full run, download the [official OGB input archive](https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip) and allow several GB of RAM.

```sh
python -m pip install scipy==1.16.3
python dirgcn.py
python dirgcn.py --arxiv arxiv.zip --evidence Graph_Reproducibility_Evidence.zip
```

The full run recomputes the certificates from the recorded weights and checks the certified vertices and their winning classes against the archived results. On the same 48,603 test papers, seeds 124, 125 and 126 certify **41,154 (84.67%)**, **41,213 (84.80%)** and **40,792 (83.93%)**, respectively.

## Source in the evidence archive

The scripts collect the routines used for these experiments and give them standalone command-line entry points. The affine solver and certificate checks come from `prior/shared/solver/`, and the inspection rule from `targets/study.py`. The Bitcoin calculation comes from `bitcoin_features/native_rules.py` and `bitcoin_features/verify.py`. The Dir-GCN calculation uses `ogb/certify.py`, `dirgnn/bounds.py` and the input reader from `dirgnn/replay.py`.

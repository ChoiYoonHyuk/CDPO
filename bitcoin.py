"""Reproduce the published zero-read Bitcoin decisions from the ten frozen spline heads."""
import argparse
import heapq
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def smallest_prefix_sums(values, count):
    """For each prefix, sum its smallest 'count' values; infeasible prefixes cost infinity."""
    if count == 0:
        return np.zeros(len(values) + 1)
    sums = np.full(len(values) + 1, np.inf)
    heap = []
    total = 0.0
    for end, value in enumerate(values, start=1):
        if len(heap) < count:
            heapq.heappush(heap, -value)
            total += value
        elif value < -heap[0]:
            total += value + heapq.heapreplace(heap, -value)
        if len(heap) == count:
            sums[end] = total
    return sums


def minimum_role_margin(outgoing, incoming, out_degree, in_degree):
    """Minimize the neighbor margin over all roles satisfying both released degrees."""
    size = len(outgoing)
    # Start with mutual contacts. Each exclusive role removes one channel's term.
    out_only, in_only = size - in_degree, size - out_degree
    remove_in, remove_out = -incoming, -outgoing
    order = np.argsort(remove_in - remove_out, kind="stable")
    prefix = smallest_prefix_sums(remove_in[order], out_only)
    suffix = smallest_prefix_sums(remove_out[order][::-1], in_only)[::-1]
    return outgoing.sum() + incoming.sum() + (prefix + suffix).min()


def winning_class(own, neighbors, roles, weights, bias):
    """Predict for one known orientation; bit 1 means outgoing, bit 2 means incoming."""
    outgoing = (roles & 1) != 0
    incoming = (roles & 2) != 0
    out_degree, in_degree = int(outgoing.sum()), int(incoming.sum())
    features = np.r_[own,
                     neighbors[outgoing].sum(axis=0) / max(1, out_degree),
                     neighbors[incoming].sum(axis=0) / max(1, in_degree),
                     np.log1p([out_degree, in_degree])]
    return int((features @ weights + bias).argmax())


def certify(own, neighbors, out_degree, in_degree, weights, bias):
    """Return the nominated class and its certificate using only the released star."""
    size = len(neighbors)
    out_only, in_only = size - in_degree, size - out_degree
    mutual = out_degree + in_degree - size
    if min(out_only, in_only, mutual) < 0:
        raise ValueError("The directional degrees do not fit the contact roster.")
    witness = np.repeat([1, 2, 3], [out_only, in_only, mutual])
    candidate = winning_class(own, neighbors, witness, weights, bias)
    contrast = weights[:, [candidate]] - weights
    width = len(own)
    fixed = own @ contrast[:width] + bias[candidate] - bias
    fixed += np.log1p([out_degree, in_degree]) @ contrast[-2:]
    outgoing = neighbors @ contrast[width:2*width] / max(1, out_degree)
    incoming = neighbors @ contrast[2*width:3*width] / max(1, in_degree)
    for rival in range(len(bias)):
        if rival != candidate:
            margin = fixed[rival] + minimum_role_margin(
                outgoing[:, rival], incoming[:, rival], out_degree, in_degree)
            if margin <= 1e-9:
                return candidate, False
    return candidate, True


def reproduce(evidence_path):
    """Load the two original input files directly from the companion evidence archive."""
    with ZipFile(evidence_path) as evidence:
        star_data = evidence.read("prior/shared/bitcoin_audit/complete_stars.npz")
        head_data = evidence.read("bitcoin_features/decisions.npz")
    with np.load(BytesIO(star_data), allow_pickle=False) as stars:
        records = {name: stars[name] for name in stars.files}
    targets = records["target"]
    target_row = {int(identifier): row for row, identifier in enumerate(records["ids"][targets])}
    measurements = records["measurements"].astype(float)
    raw = np.column_stack((np.log1p(measurements[:, 0]), measurements[:, 1:3] / 1e6,
                           np.log1p(measurements[:, 3:5])))
    total = cleared = flagged = 0
    with np.load(BytesIO(head_data), allow_pickle=False) as model:
        for split in range(10):
            knots = model[f"knots_{split}"]
            hinge = np.maximum(raw[:, None, :] - knots[None, :, :], 0)
            features = np.column_stack((raw, hinge.reshape(len(raw), -1)))
            weights, bias = model[f"weight_{split}"], model[f"bias_{split}"]
            for archived in model[f"verdicts_{split}"]:
                row = target_row[int(archived[0])]
                vertex = targets[row]
                start, end = records["ptr"][row:row+2]
                neighbors = features[records["contacts"][start:end]]
                in_degree, out_degree = map(int, records["degree"][vertex])
                candidate, certified = certify(features[vertex], neighbors, out_degree,
                                               in_degree, weights, bias)
                symmetric = winning_class(features[vertex], neighbors,
                                          np.full(len(neighbors), 3), weights, bias)
                # Hidden directions enter only the independent check of the computed decision.
                directed = winning_class(features[vertex], neighbors, records["orientation"][start:end],
                                         weights, bias)
                if (directed, symmetric, int(certified), candidate) != tuple(archived[[2, 3, 5, 6]]):
                    raise ValueError(f"Archived verdict mismatch in split {split}, entity {archived[0]}.")
                if certified and candidate != directed:
                    raise ValueError("A certificate disagrees with the directed graph.")
                total += 1
                if certified:
                    if candidate == symmetric:
                        cleared += 1
                    else:
                        flagged += 1
    return total, cleared + flagged, cleared, flagged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path, help="path to Graph_Reproducibility_Evidence.zip")
    args = parser.parse_args()
    total, certified, cleared, flagged = reproduce(args.evidence)
    print(f"Bitcoin: {total} test assignments, {certified} certified, {cleared} cleared, {flagged} flagged.")

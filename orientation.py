"""Core routines for orientation-constrained affine decisions and inspection."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def mobile_edges(n, tails, heads):
    """Mark unread witness arcs whose endpoints are in the same strong component."""
    tails, heads = np.asarray(tails, dtype=int), np.asarray(heads, dtype=int)
    forward, backward = [[] for _ in range(n)], [[] for _ in range(n)]
    for u, v in zip(tails, heads):
        forward[u].append(v)
        backward[v].append(u)
    finish, seen = [], set()
    for start in range(n):
        stack = [(start, False)]
        while stack:
            node, finished = stack.pop()
            if finished:
                finish.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((v, False) for v in forward[node])
    labels = np.full(n, -1)
    for start in reversed(finish):
        if labels[start] >= 0:
            continue
        stack = [start]
        while stack:
            node = stack.pop()
            if labels[node] < 0:
                labels[node] = start
                stack.extend(backward[node])
    return labels[tails] == labels[heads]


def objective(case):
    """Rank the exact contrasts for one target and one rival (Proposition 4.1).

    The feasible outgoing sets are matroid bases. Ranking contrasts preserves
    their minimizing bases for this single-target objective. Rational contrasts,
    rather than rank differences, determine the gain in classifier score.
    """
    tails, heads = np.asarray(case["src"]), np.asarray(case["dst"])
    target = case["vertices"].index(case["target"])
    incident = np.flatnonzero((tails == target) | (heads == target))
    outgoing = tails[incident] == target
    if incident.tolist() != case["incident"] or outgoing.tolist() != case["outgoing"]:
        raise ValueError("The incident edges or their directions disagree with the witness.")
    contrasts = [Fraction(s) for s in case["contrast"]]
    rank_for = {v: k for k, v in enumerate(sorted(set(contrasts)))}
    ranks = [rank_for[v] for v in contrasts]
    if ranks != case["rank"] or len(ranks) != len(incident):
        raise ValueError("The ranks do not match the exact incident contrasts.")
    signs = np.where(outgoing, -1, 1)
    costs = np.zeros(len(tails), dtype=np.int64)
    costs[incident] = signs * ranks
    return costs, incident, signs, contrasts


def verify_margin(case, reversals, potential):
    """Verify flow conservation and integer dual feasibility; return the exact score change."""
    costs, incident, signs, contrasts = objective(case)
    tails, heads = np.asarray(case["src"]), np.asarray(case["dst"])
    z, pi = np.asarray(reversals), np.asarray(potential)
    if (z.shape != tails.shape or not np.all((z == 0) | (z == 1)) or
            pi.shape != (len(case["vertices"]),) or pi.dtype.kind not in "iu"):
        raise ValueError("Expected binary arc reversals and one integer potential per vertex.")
    used = z.astype(bool)
    if not np.array_equal(np.bincount(tails[used], minlength=len(pi)),
                          np.bincount(heads[used], minlength=len(pi))):
        raise ValueError("Reversals do not conserve the directed degrees.")
    reduced = costs + pi[tails] - pi[heads]
    if np.any(reduced[~used] < 0) or np.any(reduced[used] > 0):
        raise ValueError("A residual arc has negative reduced cost.")
    return sum((int(s) * v for s, v, selected in zip(signs, contrasts, used[incident])
                if selected), Fraction(0))


def solve_margin(case):
    """Recompute a unit-capacity minimum-cost circulation using OR-Tools."""
    from ortools.graph.python import min_cost_flow

    tails, heads = np.asarray(case["src"]), np.asarray(case["dst"])
    costs, _, _, _ = objective(case)
    solver = min_cost_flow.SimpleMinCostFlow()
    arcs = solver.add_arcs_with_capacity_and_unit_cost(
        tails, heads, np.ones(len(tails), dtype=np.int64), costs)
    if solver.solve() != solver.OPTIMAL:
        raise RuntimeError("The circulation solver did not return an optimum.")
    used = solver.flows(arcs).astype(bool)
    # Shortest distances from an implicit zero-cost source give dual potentials.
    u, v = np.where(used, heads, tails), np.where(used, tails, heads)
    residual = np.where(used, -costs, costs)
    pi = np.zeros(len(case["vertices"]), dtype=np.int64)
    for _ in range(len(pi)):
        updated = pi.copy()
        np.minimum.at(updated, v, pi[u] + residual)
        if np.array_equal(pi, updated):
            return verify_margin(case, used, pi)
        pi = updated
    raise ValueError("An improving cycle remains in the residual network.")


def inspect_target(node, records, quota, fixed_scores, outgoing, incoming, pairs, oracle):
    """Inspect target links until the published local margin bound clears every rival.

    records contains (link index, neighbor) rows in the target's fixed public order.
    outgoing[j] and incoming[j] give the class contributions from neighbor j.
    fixed_scores includes the bias and all fixed contributions. quota is the
    number of mobile outgoing links. oracle(e) is true for pairs[e,0] -> pairs[e,1].
    """
    ids, neighbors = np.asarray(records, dtype=int).reshape(-1, 2).T
    baseline = fixed_scores + incoming[neighbors].sum(axis=0)
    delta = outgoing[neighbors] - incoming[neighbors]
    queried = []
    while True:
        if not 0 <= quota <= len(ids):
            raise ValueError("The outgoing quota is incompatible with the unread links.")
        mean_scores = baseline.copy()
        if len(ids):
            mean_scores = mean_scores + (quota / len(ids)) * delta.sum(axis=0)
        candidate = int(np.argmax(mean_scores))
        gaps = baseline[candidate] - baseline
        contrasts = delta[:, [candidate]] - delta
        if quota:
            gaps = gaps + np.sort(contrasts, axis=0)[:quota].sum(axis=0)
        gaps = np.asarray(gaps, dtype=float)
        gaps[candidate] = np.inf
        if gaps.min() > 1e-8:
            return queried, candidate, float(gaps.min())
        if quota in (0, len(ids)):
            raise ValueError("A fixed margin is too small for the strict certificate.")
        deviations = np.abs(contrasts[:, gaps <= 1e-8] -
                            contrasts[:, gaps <= 1e-8].mean(axis=0))
        normalized = deviations / np.maximum(deviations.sum(axis=0), 1e-300)
        # Twelve-decimal rounding makes the published tie break stable across BLAS builds.
        j = int(np.argmax(np.round(normalized.max(axis=1), 12)))
        e = int(ids[j])
        queried.append(e)
        if oracle(e) == (pairs[e, 0] == node):
            baseline = baseline + delta[j]
            quota -= 1
        keep = np.arange(len(ids)) != j
        ids, delta = ids[keep], delta[keep]


def triangle():
    """Exercise Figure 1 on both compatible directed cycles."""
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    records = np.array([[0, 1], [1, 2]])
    outgoing = np.array([[0., 0.], [0., 0.], [2., 0.]])
    incoming = np.zeros_like(outgoing)
    if not mobile_edges(3, [0, 1, 2], [1, 2, 0]).all():
        raise AssertionError("Both directions of the triangle should be feasible.")
    for intercept in (1, -1):
        outcomes = []
        for ab in (True, False):
            answers = [ab, not ab, ab]
            reads, winner, _ = inspect_target(
                0, records, 1, np.array([intercept, 0.]), outgoing, incoming,
                pairs, answers.__getitem__)
            if (reads, winner) != (([], 0) if intercept == 1 else ([0], int(ab))):
                raise AssertionError("Figure 1 decision or query differs.")
            outcomes.append(("c" if winner == 0 else "r", len(reads)))
        print(f"Figure 1, intercept {intercept:+d}: (class, reads) {outcomes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", action="store_true", help="also rerun the OR-Tools solver")
    args = parser.parse_args()
    case = json.loads(Path(__file__).with_name("roman_empire.json").read_text(encoding="utf-8"))
    delta = verify_margin(case, case["reversal"], case["potential"])
    # The experiment stored its starting score margin in binary64.
    margin = case["witness_margin"] + float(delta)
    if abs(margin - case["sharp_margin"]) > 1e-13:
        raise AssertionError("The verified margin differs from the archived result.")
    print(f"Roman-Empire, target {case['target']}, classes {case['winner']} vs {case['rival']}: "
          f"witness {case['witness_margin']:.12f}, sharp margin {margin:.12f}")
    if args.solve:
        if solve_margin(case) != delta:
            raise AssertionError("Fresh and archived optimum score changes differ.")
        print("Independent circulation solve agrees with the archived certificate.")
    triangle()

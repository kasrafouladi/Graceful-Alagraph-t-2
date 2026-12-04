#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graceful labelings for the "double" structure (n/2 copies of K(2,2)):
    A = {0}
    B = {10i-1, 10i : i = 1..n/2}
    D = {1} ∪ {k-1 unknowns}
    C = n unknowns
    Q = n(k+3),  edge differences must be exactly 1..Q.

Usage:
    python find_double_general.py --n 4 --k 2
    python find_double_general.py --n-values 4,6 --k-values 2,3,4
"""
from __future__ import annotations
import argparse, csv
from itertools import combinations


def build_B(n: int) -> list[int]:
    return [10 * i + off for i in range(1, n // 2 + 1) for off in (-1, 0)]


def build_bc_edges(n: int):
    """(b_index, c_index) for n/2 copies of K(2,2)."""
    edges = []
    for j in range(n // 2):
        b1, b2 = 2 * j, 2 * j + 1
        c1, c2 = 2 * j, 2 * j + 1
        edges += [(b1, c1), (b1, c2), (b2, c1), (b2, c2)]
    return edges


def search_bc_partition(B_labels, C_labels, remaining):
    """
    Partition B_labels into n/2 unordered pairs, C_labels into n/2 unordered
    pairs, with a perfect matching between them, such that each matched pair
    yields 4 distinct BC differences in `remaining`, and globally the union
    is exactly `remaining`.  Returns list of edge-tuples.
    """
    n = len(B_labels)
    num_copies = n // 2
    target = frozenset(remaining)
    B = list(B_labels)
    C = list(C_labels)
    sols = set()

    def backtrack(used_B, used_C, used_diffs, assignment):
        if len(assignment) == num_copies:
            if used_diffs == target:
                edges = []
                for (b1, b2, c1, c2) in assignment:
                    edges += [(b1, c1), (b1, c2), (b2, c1), (b2, c2)]
                sols.add(tuple(sorted(edges)))
            return
        avail_B = sorted(b for b in B if b not in used_B)
        if not avail_B:
            return
        b1 = avail_B[0]                       # canonical: smallest unused B
        for b2 in avail_B[1:]:                # b2 > b1
            for c1 in C:
                if c1 in used_C:
                    continue
                for c2 in C:
                    if c2 in used_C or c2 <= c1:   # c2 > c1
                        continue
                    d = (abs(b1 - c1), abs(b1 - c2),
                         abs(b2 - c1), abs(b2 - c2))
                    if len(set(d)) != 4:
                        continue
                    df = frozenset(d)
                    if not df <= (target - used_diffs):
                        continue
                    new_used = used_diffs | df
                    rest = num_copies - len(assignment) - 1
                    if len(target - new_used) != 4 * rest:
                        continue
                    backtrack(used_B | {b1, b2},
                              used_C | {c1, c2},
                              new_used,
                              assignment + [(b1, b2, c1, c2)])

    backtrack(frozenset(), frozenset(), frozenset(), [])
    return list(sols)


def search(n: int, k: int, verbose=True):
    Q = n * (k + 3)
    B_labels = build_B(n)
    if max(B_labels) > Q:
        if verbose:
            print(f"  n={n}, k={k}: B-max {max(B_labels)} > Q={Q}, skip")
        return {}

    ab_diffs = set(B_labels)                      # |0 - b| = b
    if len(ab_diffs) != len(B_labels):
        return {}

    fixed = {0, 1} | set(B_labels)
    available = [v for v in range(Q + 1) if v not in fixed]

    if verbose:
        print(f"  Q={Q}, |B|={n}, |available|={len(available)}, "
              f"choose k-1={k-1} for D-extra, n={n} for C")

    solutions = {}
    for d_extra in combinations(available, k - 1):
        D_labels = [1] + list(d_extra)
        rest_avail = [v for v in available if v not in d_extra]
        for cset in combinations(rest_avail, n):
            cd = [abs(c - d) for c in cset for d in D_labels]
            cd_set = set(cd)
            if len(cd_set) != len(cd) or (cd_set & ab_diffs):
                continue
            remaining = set(range(1, Q + 1)) - ab_diffs - cd_set
            if len(remaining) != 2 * n:           # 2n BC edges
                continue
            for pairs in search_bc_partition(B_labels, cset, remaining):
                key = (tuple(sorted(d_extra)), tuple(sorted(cset)), pairs)
                if key not in solutions:
                    solutions[key] = {
                        "n": n, "k": k,
                        "B": tuple(B_labels),
                        "C": tuple(sorted(cset)),
                        "D": tuple(sorted([1] + list(d_extra))),
                        "pairs": pairs,
                    }
    return solutions


def verify(n, k, D, C, B, pairs):
    """Independent full check."""
    Q = n * (k + 3)
    labels = [0] + list(B) + list(C) + list(D)
    if len(set(labels)) != len(labels):
        return False
    if min(labels) < 0 or max(labels) > Q:
        return False
    diffs = list(B)                               # |0 - b|
    diffs += [abs(b - c) for b, c in pairs]
    diffs += [abs(c - d) for c in C for d in D]
    return sorted(diffs) == list(range(1, Q + 1))


def cycles_from_edges(pairs):
    adj = {}
    for u, v in pairs:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    seen, out = set(), []
    for s in sorted(adj):
        if s in seen:
            continue
        path, seen, cur = [s], seen | {s}, s
        while True:
            nxt = [w for w in adj[cur] if w not in seen]
            if not nxt:
                break
            cur = min(nxt)
            path.append(cur)
            seen.add(cur)
        out.append(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n-values", type=str, default=None,
                    help="comma-separated even n, e.g. '4,6'")
    ap.add_argument("--k-values", type=str, default=None,
                    help="comma-separated k, e.g. '2,3,4'")
    ap.add_argument("--csv", default="solutions_double_general.csv")
    args = ap.parse_args()

    n_list = [int(x) for x in args.n_values.split(",")] if args.n_values else [args.n]
    k_list = [int(x) for x in args.k_values.split(",")] if args.k_values else [args.k]

    rows = []
    for n in n_list:
        if n < 2 or n % 2:
            print(f"Skip n={n} (must be even >= 2)")
            continue
        for k in k_list:
            print(f"\n{'='*70}\nn={n}, k={k}, Q={n*(k+3)}")
            sols = search(n, k)
            print(f"  Solutions: {len(sols)}")
            for idx, key in enumerate(sorted(sols), 1):
                s = sols[key]
                ok = verify(n, k, s["D"], s["C"], s["B"], s["pairs"])
                print(f"  #{idx}  D={list(s['D'])}  C={list(s['C'])}  "
                      f"verified={ok}")
                for cyc in cycles_from_edges(s["pairs"]):
                    bset = set(s["B"])
                    print("      B-C cycle:",
                          " - ".join(f"{v}{'B' if v in bset else 'C'}"
                                     for v in cyc) + " - (back)")
                rows.append({
                    "n": n, "k": k, "id": idx,
                    "B": list(s["B"]), "C": list(s["C"]),
                    "D": list(s["D"]),
                    "BC_edges": [list(p) for p in s["pairs"]],
                    "verified": ok,
                })

    print(f"\n{'='*70}\nTotal: {len(rows)}")
    if rows:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["n", "k", "id", "B", "C", "D",
                        "BC_edges", "verified"])
            for r in rows:
                w.writerow([r["n"], r["k"], r["id"], r["B"], r["C"], r["D"],
                            r["BC_edges"], r["verified"]])
        print("CSV:", args.csv)


if __name__ == "__main__":
    main()

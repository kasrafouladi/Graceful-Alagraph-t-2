#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graceful-labeling checker for two explicit labelings.

The program first asks which labeling you want (or use --mode):

MODE 1 ("n2"):  G(m, 2, k)
    n = 2, so the middle part is one K(2,2) between B and C.
    E = 2(m+k)+4,  edges: all A-B, all B-C, all C-D.
        A = {0} U {E-k-2m, ..., E-k-6, E-k-4}   (step 2; A = {0} if m = 1)
        B = {E-1, E}
        C = {2, E-k-2}
        D = {1} U {E-k, ..., E-3, E-2}           (D = {1} if k = 1)

MODE 2 ("k22"): m = k = 1, n even, middle part = n/2 disjoint copies of K(2,2)
    E = 4n.  Edges: A1-(every B), D1-(every C), and K(2,2) inside each pair.
        A = {0},  D = {1}
        component i = 1..n/2:
            B_i = {8i-1, 8i},   C_i = {E-8i+2, E-8i+5}
        (i=1: B={7,8}, C={E-6,E-3};  i=n/2: B={E-1,E}, C={2,5})

Graceful means: all vertex labels are distinct integers in [0, E] and the edge
differences |f(u)-f(v)| are exactly 1, 2, ..., E (each once).

Usage
    python check_graceful_n2.py                       # asks which labeling, then parameters
    python check_graceful_n2.py --mode n2  --m 3 --k 4
    python check_graceful_n2.py --mode n2  --scan --max-m 30 --max-k 30
    python check_graceful_n2.py --mode k22 --n 8
    python check_graceful_n2.py --mode k22 --scan --max-n 60
"""
from __future__ import annotations

import argparse
from collections import Counter


# --------------------------------------------------------------------------
# Shared core
# --------------------------------------------------------------------------
def core_problems(E, all_labels, diffs):
    """Label and edge-difference checks shared by both modes."""
    problems = []
    out_of_range = [x for x in all_labels if x < 0 or x > E]
    if out_of_range:
        problems.append(f"labels outside [0,{E}]: {sorted(set(out_of_range))}")
    dup = sorted(x for x, c in Counter(all_labels).items() if c > 1)
    if dup:
        problems.append(f"repeated vertex labels: {dup}")

    if len(diffs) != E:
        problems.append(f"edge count is {len(diffs)} but E = {E}")

    cnt = Counter(diffs)
    repeated = sorted(x for x, c in cnt.items() if c > 1)
    missing = sorted(set(range(1, E + 1)) - set(diffs))
    extra = sorted(set(diffs) - set(range(1, E + 1)))
    if repeated:
        problems.append(f"repeated edge differences: {repeated}")
    if missing:
        problems.append(f"missing edge differences: {missing}")
    if extra:
        problems.append(f"differences outside 1..{E}: {extra}")
    return problems


def print_verdict(problems):
    if not problems:
        print("  RESULT: GRACEFUL")
    else:
        print("  RESULT: NOT graceful")
        for pr in problems:
            print("   -", pr)


# --------------------------------------------------------------------------
# MODE 1: G(m, 2, k)
# --------------------------------------------------------------------------
def build_labeling(m, k):
    if m < 1 or k < 1:
        raise ValueError("Require m >= 1 and k >= 1.")
    E = 2 * (m + k) + 4
    A = [0] + list(range(E - k - 2 * m, E - k - 4 + 1, 2))   # E-k-2m, ..., E-k-6, E-k-4
    B = [E - 1, E]
    C = [2, E - k - 2]
    D = [1] + list(range(E - k, E - 2 + 1))                   # E-k, ..., E-2
    return E, A, B, C, D


def check(m, k, verbose=True):
    """Return (is_graceful, report_dict) for the G(m,2,k) labeling."""
    E, A, B, C, D = build_labeling(m, k)
    problems = []
    if len(A) != m:
        problems.append(f"|A| = {len(A)} but m = {m}")
    if len(D) != k:
        problems.append(f"|D| = {len(D)} but k = {k}")

    diffs = []
    for a in A:
        for b in B:
            diffs.append(abs(a - b))
    for b in B:
        for c in C:
            diffs.append(abs(b - c))
    for c in C:
        for d in D:
            diffs.append(abs(c - d))

    problems += core_problems(E, A + B + C + D, diffs)
    graceful = not problems
    report = {
        "m": m, "k": k, "E": E, "A": A, "B": B, "C": C, "D": D,
        "differences_sorted": sorted(diffs),
        "problems": problems, "graceful": graceful,
    }
    if verbose:
        print(f"m={m}, k={k}, E={E}")
        print("  A =", A)
        print("  B =", B)
        print("  C =", C)
        print("  D =", D)
        print("  sorted differences:", sorted(diffs))
        print_verdict(problems)
    return graceful, report


# --------------------------------------------------------------------------
# MODE 2: m = k = 1, n even, n/2 copies of K(2,2)
# --------------------------------------------------------------------------
def build_labeling_k22(n):
    if n < 2 or n % 2 != 0:
        raise ValueError("Require n even and n >= 2.")
    E = 4 * n                      # n(m+k+2) with m = k = 1
    A = [0]
    D = [1]
    comps = []                     # list of (B_pair, C_pair)
    for i in range(1, n // 2 + 1):
        Bp = [8 * i - 1, 8 * i]
        Cp = [E - 8 * i + 2, E - 8 * i + 5]
        comps.append((Bp, Cp))
    return E, A, comps, D


def check_k22(n, verbose=True):
    """Return (is_graceful, report_dict) for the m=k=1, n even labeling."""
    E, A, comps, D = build_labeling_k22(n)
    allB = [x for b, _ in comps for x in b]
    allC = [x for _, c in comps for x in c]
    problems = []
    if len(comps) != n // 2:
        problems.append(f"expected {n//2} components, got {len(comps)}")
    if len(allB) != n or len(allC) != n:
        problems.append(f"|B| = {len(allB)}, |C| = {len(allC)}, expected {n}")

    diffs = []
    for a in A:                              # A-B: complete bipartite
        for b in allB:
            diffs.append(abs(a - b))
    for b_pair, c_pair in comps:             # each component is K(2,2)
        for b in b_pair:
            for c in c_pair:
                diffs.append(abs(b - c))
    for c in allC:                           # C-D: complete bipartite
        for d in D:
            diffs.append(abs(c - d))

    problems += core_problems(E, A + allB + allC + D, diffs)
    graceful = not problems
    report = {
        "n": n, "E": E, "A": A, "components": comps, "D": D,
        "differences_sorted": sorted(diffs),
        "problems": problems, "graceful": graceful,
    }
    if verbose:
        print(f"m=k=1, n={n} ({n//2} copies of K(2,2)), E={E}")
        print("  A =", A)
        for i, (b, c) in enumerate(comps, 1):
            print(f"  component {i}: B = {b}, C = {c}")
        print("  D =", D)
        print("  sorted differences:", sorted(diffs))
        print_verdict(problems)
    return graceful, report


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
def ask_mode():
    print("Which labeling do you want to check?")
    print("  1) G(m,2,k): n = 2, general m and k          [mode n2]")
    print("  2) m = k = 1, even n, n/2 copies of K(2,2)   [mode k22]")
    while True:
        ans = input("Enter 1 or 2: ").strip().lower()
        if ans in ("1", "n2"):
            return "n2"
        if ans in ("2", "k22"):
            return "k22"
        print("  Please enter 1 or 2.")


def ask_int(name, lo, even=False):
    while True:
        raw = input(f"{name} (>= {lo}{', even' if even else ''}): ").strip()
        try:
            v = int(raw)
        except ValueError:
            print("  Not an integer.")
            continue
        if v < lo or (even and v % 2 != 0):
            print("  Invalid value.")
            continue
        return v


def report_scan(bad, total, desc):
    print(f"Checked {total} cases ({desc}).")
    if not bad:
        print("All labelings are graceful.")
    else:
        print(f"{len(bad)} cases FAILED:")
        for label, probs in bad:
            print(f"  ({label}): " + "; ".join(probs))


def main():
    p = argparse.ArgumentParser(description="Check explicit graceful labelings.")
    p.add_argument("--mode", choices=["n2", "k22"],
                   help="n2: G(m,2,k).  k22: m=k=1, even n, n/2 copies of K(2,2). "
                        "If omitted, the program asks.")
    p.add_argument("--m", type=int)
    p.add_argument("--k", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--max-m", type=int, default=20)
    p.add_argument("--max-k", type=int, default=20)
    p.add_argument("--max-n", type=int, default=40)
    args = p.parse_args()

    mode = args.mode or ask_mode()

    if mode == "n2":
        if args.scan:
            bad, total = [], 0
            for m in range(1, args.max_m + 1):
                for k in range(1, args.max_k + 1):
                    total += 1
                    ok, rep = check(m, k, verbose=False)
                    if not ok:
                        bad.append((f"m={m}, k={k}", rep["problems"]))
            report_scan(bad, total, f"m<={args.max_m}, k<={args.max_k}")
            return
        m = args.m if args.m is not None else ask_int("m", 1)
        k = args.k if args.k is not None else ask_int("k", 1)
        check(m, k, verbose=True)
    else:
        if args.scan:
            bad, total = [], 0
            for n in range(2, args.max_n + 1, 2):
                total += 1
                ok, rep = check_k22(n, verbose=False)
                if not ok:
                    bad.append((f"n={n}", rep["problems"]))
            report_scan(bad, total, f"even n <= {args.max_n}")
            return
        n = args.n if args.n is not None else ask_int("n", 2, even=True)
        check_k22(n, verbose=True)


if __name__ == "__main__":
    main()

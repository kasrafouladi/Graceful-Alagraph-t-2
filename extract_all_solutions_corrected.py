#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Graceful-labeling enumerator for G(m, n, k; s_1,...,s_c)   (version 3.0)

Vertex sets
    A = {A1..Am}, B = {B1..Bn}, C = {C1..Cn}, D = {D1..Dk}

Edges
    * complete bipartite K(m,n) between A and B
    * complete bipartite K(n,k) between C and D
    * the middle part B u C is a disjoint union of c cycles C_{2 s_i}
      (each cycle is bipartite with s_i vertices of B and s_i of C):
          for every component and j = 0..s_i-1:
              B_j - C_j   and   B_j - C_(j+1 mod s_i)
      with  s_1 + ... + s_c = n  and every s_i >= 2
      (s_i = 1 would give a double edge, so it is rejected).

    q = n(m + k + 2)  for every n >= 2 and every choice of components.

The program enumerates injective vertex labels in 0..q such that the edge
differences |f(u)-f(v)| are exactly 1..q.  One representative per symmetry
family is stored in SQLite (not every raw solution), with periodic commits,
and a CSV is exported.

Symmetries used to define a "family"
    * permutations inside A and inside D (labels sorted);
    * for every component independently: the 2*s_i automorphisms preserving B/C;
    * permuting components of equal size (components sorted);
    * if m == k: the global B<->C swap together with A<->D;
    * label complement x -> q - x   (disabled when --fix-ends is active).
The family count is modulo exactly these symmetries; exceptional automorphisms
of very small graphs are not included.  No Rosa-type pruning is used, except
the optional --fix-ends restriction described below.

--fix-ends (m = k = 1 only)
    Fixes A1 = 0 and D1 = 1 (the "one gets 0, the other gets 1" assumption).
    This is NOT proved here: it is a user-supplied speed-up.  A run with it is
    exhaustive only inside that restricted search space.  Use --fix-ends off
    on small cases to compare against the unrestricted search.

--b-top T   (optional, any m, n, k; designed to be used after --fix-ends)
    Restricts every label of B to the T largest numbers {q-T+1, ..., q},
    with T >= n.  T = n forces B to be exactly {q-n+1, ..., q}.
    Like --fix-ends this is a search-space restriction, not a theorem: a run
    is exhaustive only inside it.  Label complement and (for m = k) the B<->C
    swap would leave the restricted space, so complement is disabled for the
    family key; the key is still a class invariant, and the reported families
    are the classes that contain at least one solution with B in the top T.

--d-set on   (requires --b-top n, i.e. B = {q-n+1, ..., q})
    Restricts the labels of D to the set  {1} u {q-n-k+2, ..., q-n}  (q = E):
    the label 1 together with the k-1 numbers just below the block used by B.
    That set has exactly k elements, so D is forced to equal it (which vertex
    of D gets which label is a symmetry, handled by sorting).  For k = 1 it is
    D = {1}.  Compatible with --fix-ends (D1 = 1 is then one of those labels).
    Again an unproved restriction; complement is disabled for the family key.

Usage
    python graceful_enumerator.py                  # interactive prompts
    python graceful_enumerator.py --m 1 --n 5 --k 1 --components 3,2
    python graceful_enumerator.py --m 2 --n 6 --k 2 --components all
    python graceful_enumerator.py --m 1 --n 5 --k 1 --fix-ends on --b-top n
    python graceful_enumerator.py --scan --n-min 2 --n-max 8 --max-q 30
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

VERSION = "3.0"


# --------------------------------------------------------------------------
# Components / partitions
# --------------------------------------------------------------------------
def partitions_min2(n, largest=None):
    """All partitions of n into parts >= 2, as non-increasing tuples."""
    if largest is None:
        largest = n
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest), 1, -1):
        for rest in partitions_min2(n - first, first):
            yield (first,) + rest


def parse_sizes(text, n):
    """Parse '3 2', '3,2', '3+2' into a tuple; validate against n."""
    cleaned = text.replace(",", " ").replace("+", " ").split()
    try:
        sizes = tuple(int(x) for x in cleaned)
    except ValueError:
        raise ValueError(f"Cannot parse component sizes: {text!r}")
    if not sizes:
        raise ValueError("Empty component list.")
    if any(s < 2 for s in sizes):
        raise ValueError("Every component size must be >= 2 (s=1 gives a double edge).")
    if sum(sizes) != n:
        raise ValueError(f"Component sizes sum to {sum(sizes)}, but n = {n}.")
    return tuple(sorted(sizes, reverse=True))


def size_options(n, spec):
    """spec: 'single' | 'all' | explicit list such as '3,2'."""
    spec = (spec or "single").strip().lower()
    if spec == "single":
        return [(n,)]
    if spec == "all":
        return list(partitions_min2(n))
    return [parse_sizes(spec, n)]


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------
def build_graph(m, n, k, sizes):
    """
    Vertices are integers:
        A: 0..m-1 | B: m..m+n-1 | C: m+n..m+2n-1 | D: m+2n..m+2n+k-1
    Returns (N, A_idx, B_idx, C_idx, D_idx, comps, edges, q) where
    comps = [(offset, size), ...] indexes into B/C.
    """
    if m < 1 or n < 2 or k < 1:
        raise ValueError("Require m>=1, n>=2, k>=1.")
    if sum(sizes) != n or any(s < 2 for s in sizes):
        raise ValueError("Component sizes must be >=2 and sum to n.")

    A = list(range(0, m))
    B = list(range(m, m + n))
    C = list(range(m + n, m + 2 * n))
    D = list(range(m + 2 * n, m + 2 * n + k))

    edges = [(a, b) for a in A for b in B]
    comps = []
    off = 0
    for s in sizes:
        comps.append((off, s))
        for j in range(s):
            edges.append((B[off + j], C[off + j]))
            edges.append((B[off + j], C[off + (j + 1) % s]))
        off += s
    edges.extend((c, d) for c in C for d in D)

    q = n * (m + k + 2)
    if len(edges) != q or len(set(frozenset(e) for e in edges)) != q:
        raise AssertionError("Edge construction error (multi-edge or wrong count).")
    return m + 2 * n + k, A, B, C, D, comps, edges, q


def make_order(N, adj, first):
    """Greedy order: vertices with most already-placed neighbours first."""
    degree = [len(a) for a in adj]
    order = list(first)
    placed = set(order)
    conn = [0] * N
    for v in order:
        for u in adj[v]:
            conn[u] += 1
    while len(order) < N:
        best = max((v for v in range(N) if v not in placed),
                   key=lambda v: (conn[v], degree[v], -v))
        order.append(best)
        placed.add(best)
        for u in adj[best]:
            conn[u] += 1
    return order


# --------------------------------------------------------------------------
# Symmetry handling (per component)
# --------------------------------------------------------------------------
def local_transforms(b, c, swapped):
    """
    The 2s automorphisms of one component (s = len(b)).
    swapped=False: preserve B/C.   swapped=True: interchange B/C.
    Returns lists of (newB, newC) in new-index order.
    """
    s = len(b)
    out = []
    if not swapped:
        for t in range(s):  # rotations
            out.append(([b[(j - t) % s] for j in range(s)],
                        [c[(j - t) % s] for j in range(s)]))
        for t in range(s):  # reflections
            out.append(([b[(t - j) % s] for j in range(s)],
                        [c[(t + 1 - j) % s] for j in range(s)]))
    else:
        for t in range(s):  # type I
            out.append(([c[(t - j) % s] for j in range(s)],
                        [b[(t - j) % s] for j in range(s)]))
        for t in range(s):  # type II
            out.append(([c[(j + t) % s] for j in range(s)],
                        [b[(j + t - 1) % s] for j in range(s)]))
    return out


def canonical_representative(a, comps, d, q, allow_swap, allow_complement):
    """
    a, d: label lists; comps: list of (b_list, c_list) per component.
    Returns a hashable canonical tuple (A, comps, D).
    Components can be chosen independently for the local transform, so the
    per-component minimum is the global minimum for a fixed global operation.
    """
    candidates = []
    for swap in ((False, True) if allow_swap else (False,)):
        for comp in ((False, True) if allow_complement else (False,)):
            A2, D2 = (d, a) if swap else (a, d)
            cs = comps
            if comp:
                A2 = [q - x for x in A2]
                D2 = [q - x for x in D2]
                cs = [([q - x for x in b], [q - x for x in c]) for b, c in comps]
            new_comps = []
            for b, c in cs:
                best = min((tuple(nb), tuple(nc))
                           for nb, nc in local_transforms(b, c, swap))
                new_comps.append(best)
            new_comps.sort(key=lambda t: (len(t[0]), t[0], t[1]))
            candidates.append((tuple(sorted(A2)), tuple(new_comps), tuple(sorted(D2))))
    return min(candidates)


def parity(values):
    return {"even": sum(x % 2 == 0 for x in values),
            "odd": sum(x % 2 == 1 for x in values)}


def make_payload(rep, m, n, k, q, sizes):
    a, comps, d = rep
    allB = [x for b, _ in comps for x in b]
    allC = [x for _, c in comps for x in c]
    ab = sorted(abs(x - y) for x in a for y in allB)
    bc = []
    for b, c in comps:
        s = len(b)
        for j in range(s):
            bc.append(abs(b[j] - c[j]))
            bc.append(abs(b[j] - c[(j + 1) % s]))
    bc.sort()
    cd = sorted(abs(x - y) for x in allC for y in d)
    all_diffs = ab + bc + cd
    return {
        "m": m, "n": n, "k": k, "q": q, "sizes": list(sizes),
        "labels": {"A": list(a), "B": allB, "C": allC, "D": list(d)},
        "cycles": [{"B": list(b), "C": list(c)} for b, c in comps],
        "differences": {"AB": ab, "BC": bc, "CD": cd},
        "parity": {"A": parity(a), "B": parity(allB),
                   "C": parity(allC), "D": parity(d)},
        "verified": len(all_diffs) == q and sorted(all_diffs) == list(range(1, q + 1)),
    }


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
def db_set(conn, key, value):
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def tag(m, n, k, sizes):
    return f"G_{m}_{n}_{k}_{'-'.join(map(str, sizes))}"


def database_path(out_dir, m, n, k, sizes, overwrite):
    base = out_dir / f"{tag(m, n, k, sizes)}.sqlite3"
    if overwrite:
        for suffix in ("", "-wal", "-shm", "-journal"):
            p = Path(str(base) + suffix)
            if p.exists():
                p.unlink()
        return base
    if not base.exists():
        return base
    i = 2
    while (out_dir / f"{tag(m, n, k, sizes)}_run{i}.sqlite3").exists():
        i += 1
    return out_dir / f"{tag(m, n, k, sizes)}_run{i}.sqlite3"


def export_csv(db_path, out_dir, m, n, k, sizes):
    path = out_dir / f"{tag(m, n, k, sizes)}_families.csv"
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT payload FROM families ORDER BY family_key").fetchall()
    conn.close()
    fields = [
        "family_id", "m", "n", "k", "q", "components", "A", "B", "C", "D", "cycles",
        "AB_differences", "BC_differences", "CD_differences",
        "A_even", "A_odd", "B_even", "B_odd",
        "C_even", "C_odd", "D_even", "D_odd", "verified",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for idx, (payload_text,) in enumerate(rows, 1):
            p = json.loads(payload_text)
            L, E, P = p["labels"], p["differences"], p["parity"]
            w.writerow({
                "family_id": idx, "m": p["m"], "n": p["n"], "k": p["k"], "q": p["q"],
                "components": "+".join(map(str, p["sizes"])),
                "A": json.dumps(L["A"]), "B": json.dumps(L["B"]),
                "C": json.dumps(L["C"]), "D": json.dumps(L["D"]),
                "cycles": json.dumps(p["cycles"]),
                "AB_differences": json.dumps(E["AB"]),
                "BC_differences": json.dumps(E["BC"]),
                "CD_differences": json.dumps(E["CD"]),
                "A_even": P["A"]["even"], "A_odd": P["A"]["odd"],
                "B_even": P["B"]["even"], "B_odd": P["B"]["odd"],
                "C_even": P["C"]["even"], "C_odd": P["C"]["odd"],
                "D_even": P["D"]["even"], "D_odd": P["D"]["odd"],
                "verified": p["verified"],
            })
    return path


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
def enumerate_graph(m, n, k, sizes, fix_ends, timeout, max_solutions, out_dir,
                    overwrite=False, checkpoint_every=500, b_top=None, d_special=False):
    N, A, B, C, D, comps, edges, q = build_graph(m, n, k, sizes)
    if b_top is not None and not (n <= b_top <= q + 1):
        raise ValueError(f"--b-top must satisfy n <= T <= q+1 (n={n}, q={q}, T={b_top}).")
    if d_special:
        if b_top != n:
            raise ValueError("--d-set on requires --b-top n (B = exactly the n largest labels).")
        if q - n - k + 2 < 2:
            raise ValueError("D-set {1, q-n-k+2..q-n} would overlap; graph too small.")
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(out_dir)).free
    if free < 100 * 1024 * 1024:
        raise OSError(f"Only {free/1024/1024:.1f} MB free in {out_dir}; free disk space first.")

    dbfile = database_path(out_dir, m, n, k, sizes, overwrite)
    conn = sqlite3.connect(str(dbfile))
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS families (family_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    conn.execute("DELETE FROM metadata")
    conn.execute("DELETE FROM families")
    for key, value in {
        "version": VERSION, "m": m, "n": n, "k": k, "q": q,
        "components": "+".join(map(str, sizes)), "fix_ends": fix_ends,
        "b_top": b_top if b_top is not None else "off",
        "d_special": d_special,
        "status": "RUNNING", "raw_solutions": 0,
    }.items():
        db_set(conn, key, value)
    conn.commit()

    adj = [[] for _ in range(N)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    # Optional restriction for m = k = 1:  A1 = 0, D1 = 1.
    fixed = {}
    if fix_ends:
        fixed = {A[0]: 0, D[0]: 1}
    order = make_order(N, adj, list(fixed))
    position = {v: i for i, v in enumerate(order)}
    prev_nbrs = [[u for u in adj[v] if position[u] < position[v]] for v in order]
    b_set = set(B)
    top_range = list(range(q - b_top + 1, q + 1)) if b_top is not None else None
    d_set = [1] + list(range(q - n - k + 2, q - n + 1)) if d_special else None
    d_vertices = set(D)
    domains = []
    for v in order:
        if v in fixed:
            domains.append([fixed[v]])
        elif d_set is not None and v in d_vertices:
            domains.append(d_set)
        elif top_range is not None and v in b_set:
            domains.append(top_range)
        else:
            domains.append(list(range(q + 1)))

    labels = [-1] * N
    used_labels = [False] * (q + 1)
    used_diffs = [False] * (q + 1)

    start = time.monotonic()
    raw = 0
    nodes = 0
    reason = None
    last_commit_raw = 0
    allow_swap = (m == k)
    allow_complement = not fix_ends and b_top is None and not d_special

    def checkpoint():
        nonlocal last_commit_raw
        fam_count = conn.execute("SELECT COUNT(*) FROM families").fetchone()[0]
        db_set(conn, "raw_solutions", raw)
        db_set(conn, "recursion_nodes", nodes)
        db_set(conn, "families", fam_count)
        db_set(conn, "elapsed_seconds", f"{time.monotonic()-start:.3f}")
        conn.commit()
        last_commit_raw = raw

    def record():
        nonlocal raw
        raw += 1
        a = [labels[x] for x in A]
        d = [labels[x] for x in D]
        cs = []
        for off, s in comps:
            b = [labels[B[off + j]] for j in range(s)]
            c = [labels[C[off + j]] for j in range(s)]
            cs.append((b, c))
        rep = canonical_representative(a, cs, d, q, allow_swap, allow_complement)
        payload = make_payload(rep, m, n, k, q, sizes)
        if not payload["verified"]:
            raise AssertionError("A symmetry transform produced a non-graceful representative.")
        key = json.dumps(rep, separators=(",", ":"))
        conn.execute(
            "INSERT OR IGNORE INTO families(family_key,payload) VALUES(?,?)",
            (key, json.dumps(payload, separators=(",", ":"))),
        )
        if raw - last_commit_raw >= checkpoint_every:
            checkpoint()

    def dfs(depth):
        nonlocal reason, nodes
        if reason is not None:
            return
        nodes += 1
        if nodes % 2048 == 0 and timeout > 0 and time.monotonic() - start >= timeout:
            reason = "TIMEOUT"
            return

        if depth == N:
            # All q edges closed with distinct differences in 1..q => graceful.
            record()
            if max_solutions > 0 and raw >= max_solutions:
                reason = "MAX_SOLUTIONS"
            return

        v = order[depth]
        prevs = prev_nbrs[depth]
        for value in domains[depth]:
            if used_labels[value]:
                continue
            marked = []
            okay = True
            for u in prevs:
                diff = abs(value - labels[u])
                if used_diffs[diff]:
                    okay = False
                    break
                used_diffs[diff] = True
                marked.append(diff)
            if okay:
                labels[v] = value
                used_labels[value] = True
                dfs(depth + 1)
                used_labels[value] = False
                labels[v] = -1
            for diff in marked:
                used_diffs[diff] = False
            if reason is not None:
                return

    status = "INTERRUPTED"
    try:
        dfs(0)
        status = reason or "DONE"
    except KeyboardInterrupt:
        status = "INTERRUPTED"
    except Exception:
        status = "ERROR"
        raise
    finally:
        elapsed = time.monotonic() - start
        checkpoint()
        fam_count = conn.execute("SELECT COUNT(*) FROM families").fetchone()[0]
        db_set(conn, "status", status)
        db_set(conn, "raw_solutions", raw)
        db_set(conn, "recursion_nodes", nodes)
        db_set(conn, "families", fam_count)
        db_set(conn, "elapsed_seconds", f"{elapsed:.3f}")
        conn.commit()
        conn.close()

    csvfile = export_csv(dbfile, out_dir, m, n, k, sizes)
    return {
        "m": m, "n": n, "k": k, "q": q,
        "components": "+".join(map(str, sizes)), "fix_ends": fix_ends,
        "b_top": b_top if b_top is not None else "off",
        "d_special": d_special,
        "status": status, "raw_solutions": raw, "families": fam_count,
        "recursion_nodes": nodes, "seconds": elapsed,
        "database": str(dbfile), "families_csv": str(csvfile),
    }


def write_summary(results, out_dir):
    path = out_dir / "summary.csv"
    fields = ["m", "n", "k", "q", "components", "fix_ends", "b_top", "d_special", "status", "raw_solutions",
              "families", "recursion_nodes", "seconds", "database", "families_csv"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    return path


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
def ask(prompt, default=None, cast=str, check=None):
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if raw == "" and default is not None:
            return default
        try:
            val = cast(raw)
        except ValueError:
            print("  Invalid input, try again.")
            continue
        if check is not None:
            msg = check(val)
            if msg:
                print("  " + msg)
                continue
        return val


def interactive_config():
    print("=" * 68)
    print("GRACEFUL LABELING ENUMERATOR", VERSION, "- interactive mode")
    print("=" * 68)
    m = ask("m (size of A, >=1)", 1, int, lambda x: None if x >= 1 else "Need m >= 1.")
    n = ask("n (size of B and of C, >=2)", 2, int, lambda x: None if x >= 2 else "Need n >= 2.")
    k = ask("k (size of D, >=1)", 1, int, lambda x: None if x >= 1 else "Need k >= 1.")
    print(f"q = n(m+k+2) = {n * (m + k + 2)}")
    print("Components of the middle 2-regular part (sizes s_i >= 2, sum = n).")
    print("  Enter sizes like '3 2', or 'single' for one cycle, or 'all' for every partition of n.")

    def check_spec(text):
        try:
            size_options(n, text)
        except ValueError as e:
            return str(e)
        return None

    spec = ask("components", "single", str, check_spec)
    fix = "off"
    if m == 1 and k == 1:
        ans = ask("Fix A1=0, D1=1 to speed up? (unproved assumption) y/n", "y", str).lower()
        fix = "on" if ans.startswith("y") else "off"
    print("Optional: restrict all labels of B to the T largest numbers {q-T+1..q}.")
    print("  Enter 'off', 'n' (B = exactly the n largest), or an integer T >= n.")

    def check_top(text):
        try:
            resolve_b_top(text, n)
        except ValueError as e:
            return str(e)
        return None

    b_top = ask("b-top", "off", str, check_top)
    d_set = "off"
    if resolve_b_top(b_top, n) == n:
        print("Optional: D = {1} u {q-n-k+2, ..., q-n} (needs B = the n largest).")
        ans = ask("Assign that set to D? y/n", "n", str).lower()
        d_set = "on" if ans.startswith("y") else "off"
    timeout = ask("Timeout per graph in seconds (0 = unlimited)", 600.0, float,
                  lambda x: None if x >= 0 else "Must be >= 0.")
    max_sol = ask("Raw-solution cap (0 = unlimited)", 100000, int,
                  lambda x: None if x >= 0 else "Must be >= 0.")
    out = ask("Output folder", "graceful_results", str)
    return {"m": m, "n": n, "k": k, "components": spec, "fix_ends": fix, "b_top": b_top, "d_set": d_set,
            "timeout": timeout, "max_solutions": max_sol, "out": out}


def resolve_b_top(spec, n):
    """'off'/'0' -> None; 'n' -> n; integer T -> T (must be >= n)."""
    text = str(spec).strip().lower()
    if text in ("", "off", "0", "none"):
        return None
    if text == "n":
        return n
    try:
        t = int(text)
    except ValueError:
        raise ValueError(f"--b-top must be 'off', 'n', or an integer, got {spec!r}.")
    if t < n:
        raise ValueError(f"--b-top T must be >= n (T={t}, n={n}).")
    return t


def resolve_fix_ends(mode, m, k):
    if mode == "off":
        return False
    if mode == "on":
        if not (m == 1 and k == 1):
            raise ValueError("--fix-ends on is only defined for m = k = 1.")
        return True
    return m == 1 and k == 1  # auto


def main():
    p = argparse.ArgumentParser(description="Graceful-labeling enumerator for G(m,n,k; s_1..s_c)")
    p.add_argument("--interactive", action="store_true", help="Prompt for all inputs.")
    p.add_argument("--m", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--k", type=int)
    p.add_argument("--components", default="single",
                   help="'single', 'all', or explicit sizes like '3,2' (sum must equal n).")
    p.add_argument("--fix-ends", choices=["auto", "on", "off"], default="auto",
                   help="m=k=1 only: fix A1=0, D1=1 (unproved speed-up). auto = on when m=k=1.")
    p.add_argument("--b-top", default="off",
                   help="Restrict B labels to the T largest numbers: 'off', 'n', or integer T>=n.")
    p.add_argument("--d-set", choices=["on", "off"], default="off",
                   help="With --b-top n: D gets {1} u {q-n-k+2..q-n} (unproved restriction).")
    p.add_argument("--scan", action="store_true",
                   help="Scan m in 1..m-max, k in 1..k-max, n in n-min..n-max, filtered by --max-q.")
    p.add_argument("--n-min", type=int, default=2)
    p.add_argument("--n-max", type=int, default=6)
    p.add_argument("--m-max", type=int, default=7)
    p.add_argument("--k-max", type=int, default=7)
    p.add_argument("--max-q", type=int, default=24)
    p.add_argument("--timeout", type=float, default=600,
                   help="Seconds per graph; 0 means unlimited.")
    p.add_argument("--max-solutions", type=int, default=100000,
                   help="Raw-solution cap; 0 means unlimited.")
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--out", default="graceful_results")
    p.add_argument("--overwrite", action="store_true",
                   help="Replace existing database for each graph.")
    args = p.parse_args()

    if args.interactive or len(sys.argv) == 1:
        cfg = interactive_config()
        args.m, args.n, args.k = cfg["m"], cfg["n"], cfg["k"]
        args.components = cfg["components"]
        args.fix_ends = cfg["fix_ends"]
        args.b_top = cfg["b_top"]
        args.d_set = cfg["d_set"]
        args.timeout = cfg["timeout"]
        args.max_solutions = cfg["max_solutions"]
        args.out = cfg["out"]

    if args.timeout < 0 or args.max_solutions < 0 or args.checkpoint_every < 1 or args.max_q < 1:
        p.error("Invalid timeout, max-solutions, checkpoint-every, or max-q.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []  # (m, n, k, sizes, fix_ends)
    try:
        if args.scan:
            if args.components.strip().lower() not in ("single", "all"):
                p.error("With --scan, --components must be 'single' or 'all'.")
            if args.n_min < 2:
                p.error("--n-min must be >= 2.")
            for n in range(args.n_min, args.n_max + 1):
                for m in range(1, args.m_max + 1):
                    for k in range(1, args.k_max + 1):
                        if n * (m + k + 2) > args.max_q:
                            continue
                        fe = resolve_fix_ends(args.fix_ends, m, k) if args.fix_ends != "on" \
                            else (m == 1 and k == 1)
                        for sizes in size_options(n, args.components):
                            jobs.append((m, n, k, sizes, fe))
        else:
            if args.m is None or args.n is None or args.k is None:
                p.error("Provide --m, --n, --k (or run with no arguments for interactive mode).")
            if args.m < 1 or args.k < 1 or args.n < 2:
                p.error("Require m>=1, n>=2, k>=1.")
            q = args.n * (args.m + args.k + 2)
            if args.fix_ends == "off" or not args.interactive:
                pass
            fe = resolve_fix_ends(args.fix_ends, args.m, args.k)
            for sizes in size_options(args.n, args.components):
                jobs.append((args.m, args.n, args.k, sizes, fe))
            if not args.scan and q > args.max_q and not (args.interactive or len(sys.argv) == 1):
                # In single-graph mode --max-q is only a guard when given explicitly.
                pass
    except ValueError as e:
        p.error(str(e))

    print("=" * 68)
    print("GRACEFUL LABELING ENUMERATOR", VERSION)
    print("=" * 68)
    try:
        for (m, n, k, sizes, fe) in jobs:
            bt_chk = resolve_b_top(args.b_top, n)
            if args.d_set == "on" and bt_chk != n:
                raise ValueError("--d-set on requires --b-top n (B = exactly the n largest labels).")
    except ValueError as e:
        p.error(str(e))

    print("Output:", out_dir.resolve())
    print("Graphs:", len(jobs))
    print("Timeout per graph:", "unlimited" if args.timeout == 0 else args.timeout)
    print("Raw-solution limit:", "unlimited" if args.max_solutions == 0 else args.max_solutions)
    if any(j[4] for j in jobs):
        print("NOTE: --fix-ends active for m=k=1 (A1=0, D1=1): unproved restriction.")
    if args.d_set == "on":
        print("NOTE: --d-set on: D restricted to {1} u {q-n-k+2..q-n} (unproved restriction).")
    if str(args.b_top).strip().lower() not in ("", "off", "0", "none"):
        print(f"NOTE: --b-top={args.b_top}: B labels restricted to the largest numbers (unproved restriction).")

    results = []
    for i, (m, n, k, sizes, fe) in enumerate(jobs, 1):
        q = n * (m + k + 2)
        comp_txt = "+".join(map(str, sizes))
        print("\n" + "-" * 68)
        bt = resolve_b_top(args.b_top, n)
        print(f"[{i}/{len(jobs)}] G({m},{n},{k}) components={comp_txt}, q={q}, "
              f"fix_ends={fe}, b_top={bt if bt is not None else 'off'}, d_set={args.d_set}")
        try:
            r = enumerate_graph(
                m, n, k, sizes, fe, args.timeout, args.max_solutions, out_dir,
                args.overwrite, args.checkpoint_every, bt,
                args.d_set == "on",
            )
            results.append(r)
            print("Status:", r["status"])
            print("Raw solutions:", r["raw_solutions"])
            print("Symmetry families:", r["families"])
            print("Search nodes:", r["recursion_nodes"])
            print(f"Time: {r['seconds']:.3f} seconds")
            print("Database:", r["database"])
            print("Families CSV:", r["families_csv"])
        except OSError as e:
            print("DISK/FILE ERROR:", e)
            print("Stopping.")
            break
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            print("Stopping; inspect the error before continuing.")
            break

    summary = write_summary(results, out_dir)
    print("\n" + "=" * 68)
    print("SUMMARY")
    print("=" * 68)
    for r in results:
        print(f"G({r['m']},{r['n']},{r['k']}) [{r['components']}]: {r['status']}; "
              f"raw={r['raw_solutions']}; families={r['families']}")
    print("Summary CSV:", summary.resolve())
    print("\nDONE = exhaustive (within fix_ends restriction if active); TIMEOUT = time limit; "
          "MAX_SOLUTIONS = raw-answer cap; INTERRUPTED = Ctrl+C.")
    print("Family counts are modulo the symmetries documented at the top of this file.")


if __name__ == "__main__":
    main()

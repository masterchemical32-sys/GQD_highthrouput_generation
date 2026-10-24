#!/usr/bin/env python3
"""
Filter a .smi file of SMILES by 3D planarity - resumable, hard-bounded-runtime version.

For each SMILES:
  1. Parse to an RDKit Mol (heavy atoms only - no explicit Hs added, for
     speed; these GQDs are fully-conjugated aromatic ring systems, so the
     peripheral H's don't meaningfully change the planarity verdict of the
     carbon skeleton).
  2. Generate a 3D conformer via ETKDGv3 embedding (retrying a couple of
     times with different random seeds if the first attempt fails).
  3. Quickly relax the geometry with the UFF force field (a capped number
     of iterations - not a full optimization/xTB-level relaxation, just
     enough to relax the raw embedded geometry into something physically
     reasonable).
  4. Fit a best-fit plane through all atoms and measure each atom's
     perpendicular distance from it (same idea as the is_non_planar()
     helper you started with - this rdkit build doesn't expose
     MolTransforms.ComputeBestFitPlane/DistanceToPlane as Python
     functions, so the identical eigenvector-based plane fit is
     reimplemented here in numpy).
  5. The molecule is kept ("planar") if every atom is within `threshold`
     (default 0.1 Angstrom) of the best-fit plane; otherwise it's dropped
     ("non-planar").

Resumability: every processed molecule (planar, non-planar, or any
failure) is appended to results.tsv the moment it's done:
"idx\\tstatus\\tmax_dev". This file is the single source of truth for
progress - on every run, the script reads it first, skips any index
already recorded, and only works on what's left. Safe to re-run over and
over (e.g. once per short-lived work session) without losing progress or
double-processing, regardless of whether the previous run finished, was
killed, or the whole machine restarted in between.

Timeout handling: RDKit's embedding/optimization is C code that does not
reliably respond to Python-level signals (SIGALRM) if it's stuck deep in
a native loop, and a graceful "let the current batch finish" stop can
overshoot badly for the same reason. So instead of relying on signals or
pool.terminate(), this script runs its own small supervisor: each worker
is a persistent process pulled from a shared task queue, and the
supervisor tracks, via a shared array, when each worker started its
current molecule. If a worker exceeds --per-mol-timeout, the supervisor
SIGKILLs that process outright (always effective, regardless of what
native code it's stuck in), logs that molecule as "timeout", and starts a
fresh replacement worker in its place. --time-budget is enforced the same
hard way: once the wall-clock budget is up, every worker is SIGKILLed
immediately (any in-flight molecule is simply abandoned - it was never
written to results.tsv, so it'll just be retried in the next chunk).
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import queue
import time

import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ALL_LINES = []  # populated in main() before workers are forked; inherited via copy-on-write


def _best_fit_plane(pts):
    # Same algorithm RDKit itself uses (see rdkit.Contrib.PBF.pbf.GetBestFitPlane):
    # eigen-decompose the covariance matrix of the centered points and take the
    # eigenvector of the smallest eigenvalue as the plane normal.
    origin = pts.mean(axis=0)
    diffs = pts - origin
    cov = diffs.T @ diffs / len(pts)
    vals, vecs = np.linalg.eigh(cov)
    normal = vecs[:, np.argmin(vals)]
    d = -normal.dot(origin)
    return normal, d  # plane: normal . x + d = 0 (normal is unit length)


def is_non_planar(mol, atom_ids, threshold=0.1):
    conf = mol.GetConformer()
    pts = np.array([list(conf.GetAtomPosition(idx)) for idx in atom_ids])
    normal, d = _best_fit_plane(pts)
    dists = np.abs(pts @ normal + d)
    max_dev = float(dists.max())
    return (max_dev > threshold), max_dev


def compute(smi, threshold):
    """Returns (status, max_dev). Never raises."""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "parse_fail", None

        atom_ids = [a.GetIdx() for a in mol.GetAtoms()]

        embedded = False
        for attempt in range(3):
            params = AllChem.ETKDGv3()
            params.randomSeed = 42 + attempt
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(mol, params)
            if cid >= 0:
                embedded = True
                break
        if not embedded:
            return "embed_fail", None

        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass  # fall back to the embedded (unrelaxed) geometry

        nonplanar, max_dev = is_non_planar(mol, atom_ids, threshold)
        return ("nonplanar" if nonplanar else "planar"), round(max_dev, 4)
    except Exception:
        return "error", None


def worker_loop(slot, task_queue, result_queue, start_arr, idx_arr, threshold):
    while True:
        try:
            idx = task_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if idx is None:  # sentinel
            break
        idx_arr[slot] = idx
        start_arr[slot] = time.time()
        smi = ALL_LINES[idx]
        status, max_dev = compute(smi, threshold)
        result_queue.put((idx, status, max_dev))
        idx_arr[slot] = -1
        start_arr[slot] = 0.0


def load_done_indices(results_path):
    done = set()
    if os.path.exists(results_path):
        with open(results_path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if parts and parts[0].isdigit():
                    done.add(int(parts[0]))
    return done


def write_progress(progress_path, processed, total, counts, elapsed, extra_elapsed, done):
    total_elapsed = extra_elapsed + elapsed
    rate = processed / total_elapsed if total_elapsed > 0 else 0
    remaining = (total - processed) / rate if rate > 0 else None
    with open(progress_path, "w") as fp:
        json.dump(
            {
                "processed": processed,
                "total": total,
                "counts": counts,
                "cumulative_elapsed_sec": round(total_elapsed, 1),
                "this_run_elapsed_sec": round(elapsed, 1),
                "rate_per_sec": round(rate, 3),
                "eta_sec": round(remaining, 1) if remaining is not None else None,
                "done": done,
            },
            fp,
            indent=2,
        )


def spawn_worker(slot, task_queue, result_queue, start_arr, idx_arr, threshold):
    p = mp.get_context("fork").Process(
        target=worker_loop, args=(slot, task_queue, result_queue, start_arr, idx_arr, threshold), daemon=True
    )
    p.start()
    return p


def main():
    global ALL_LINES
    ap = argparse.ArgumentParser()
    ap.add_argument("input_smi")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="only consider the first N lines of the input (for testing)")
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--per-mol-timeout", type=float, default=15, help="seconds a single molecule gets before its worker is killed and replaced")
    ap.add_argument("--time-budget", type=float, default=None, help="hard wall-clock cap (seconds) for this invocation")
    ap.add_argument("--poll-interval", type=float, default=0.3)
    args = ap.parse_args()

    with open(args.input_smi) as f:
        lines = [l.strip() for l in f if l.strip()]
    if args.limit:
        lines = lines[: args.limit]
    ALL_LINES = lines
    total = len(lines)

    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, "results.tsv")
    progress_path = os.path.join(args.out_dir, "progress.json")

    done_indices = load_done_indices(results_path)

    counts = {"planar": 0, "nonplanar": 0, "parse_fail": 0, "embed_fail": 0, "error": 0, "timeout": 0}
    extra_elapsed = 0.0
    if os.path.exists(progress_path) and done_indices:
        try:
            with open(progress_path) as fp:
                prev = json.load(fp)
            for k in counts:
                counts[k] = prev.get("counts", {}).get(k, 0)
            extra_elapsed = prev.get("cumulative_elapsed_sec", 0.0)
        except Exception:
            pass

    remaining_indices = [i for i in range(total) if i not in done_indices]
    print(f"Resuming: {len(done_indices)} already done, {len(remaining_indices)} remaining out of {total}")

    if not remaining_indices:
        write_progress(progress_path, len(done_indices), total, counts, 0.0, extra_elapsed, True)
        print("Nothing left to do - already complete.")
        return

    ctx = mp.get_context("fork")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    for i in remaining_indices:
        task_queue.put(i)

    n_workers = args.workers
    start_arr = ctx.Array(ctypes.c_double, n_workers)
    idx_arr = ctx.Array(ctypes.c_long, n_workers)
    for i in range(n_workers):
        idx_arr[i] = -1

    workers = [spawn_worker(i, task_queue, result_queue, start_arr, idx_arr, args.threshold) for i in range(n_workers)]

    t0 = time.time()
    n_new = 0
    n_to_do = len(remaining_indices)
    stopped_early = False

    with open(results_path, "a") as fres:
        try:
            while n_new < n_to_do:
                # drain any finished results
                drained_any = False
                while True:
                    try:
                        idx, status, max_dev = result_queue.get_nowait()
                    except queue.Empty:
                        break
                    counts[status] += 1
                    n_new += 1
                    drained_any = True
                    fres.write(f"{idx}\t{status}\t{max_dev if max_dev is not None else ''}\n")
                    if n_new % args.checkpoint_every == 0:
                        fres.flush()
                        write_progress(
                            progress_path, len(done_indices) + n_new, total, counts, time.time() - t0, extra_elapsed, False
                        )

                elapsed = time.time() - t0
                if args.time_budget is not None and elapsed > args.time_budget:
                    stopped_early = True
                    break

                # heartbeat check: kill and replace any worker stuck past per-mol-timeout
                now = time.time()
                for i in range(n_workers):
                    cur_idx = idx_arr[i]
                    st = start_arr[i]
                    if cur_idx != -1 and st > 0 and (now - st) > args.per_mol_timeout:
                        counts["timeout"] += 1
                        n_new += 1
                        fres.write(f"{cur_idx}\ttimeout\t\n")
                        try:
                            workers[i].terminate()
                            workers[i].join(1)
                            if workers[i].is_alive():
                                workers[i].kill()
                                workers[i].join(1)
                        except Exception:
                            pass
                        idx_arr[i] = -1
                        start_arr[i] = 0.0
                        workers[i] = spawn_worker(i, task_queue, result_queue, start_arr, idx_arr, args.threshold)

                if not drained_any:
                    time.sleep(args.poll_interval)
        finally:
            fres.flush()
            # Tell multiprocessing not to block process exit trying to flush
            # whatever's still sitting in these queues (task_queue can easily
            # have tens of thousands of unconsumed items left when we stop
            # early - without this, interpreter shutdown hangs trying to
            # write them all through the pipe to nobody).
            try:
                task_queue.cancel_join_thread()
            except Exception:
                pass
            try:
                result_queue.cancel_join_thread()
            except Exception:
                pass
            # hard stop: kill every worker outright, don't wait for anything in-flight
            for p in workers:
                try:
                    p.terminate()
                except Exception:
                    pass
            for p in workers:
                try:
                    p.join(1)
                    if p.is_alive():
                        p.kill()
                        p.join(1)
                except Exception:
                    pass

    elapsed = time.time() - t0
    processed_total = len(done_indices) + n_new
    is_done = processed_total >= total and not stopped_early
    write_progress(progress_path, processed_total, total, counts, elapsed, extra_elapsed, is_done)

    print(f"Chunk finished: +{n_new} new this run, {processed_total}/{total} total, done={is_done}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Once gqd_planarity_filter.py's results.tsv is complete (progress.json shows
"done": true), derive the final planar_gqds.smi from it: look up each
"planar"-status index's original SMILES string in the source .smi file,
in the original file order.
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_smi")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    with open(args.input_smi) as f:
        lines = [l.strip() for l in f if l.strip()]

    results_path = os.path.join(args.out_dir, "results.tsv")
    planar_idx = set()
    status_counts = {}
    with open(results_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            idx, status = int(parts[0]), parts[1]
            status_counts[status] = status_counts.get(status, 0) + 1
            if status == "planar":
                planar_idx.add(idx)

    out_path = os.path.join(args.out_dir, "planar_gqds.smi")
    n_written = 0
    with open(out_path, "w") as out:
        for i, smi in enumerate(lines):
            if i in planar_idx:
                out.write(smi + "\n")
                n_written += 1

    print(f"Wrote {n_written} planar SMILES to {out_path}")
    print("Status breakdown:", status_counts)


if __name__ == "__main__":
    main()

"""Fetch only the BBBC021 fields used in the study (MoA-annotated treatments and the DMSO fields
on the same plates), reading single TIFFs from the plate archives by HTTP range requests.

  python fetch_bbbc021.py --data /kaggle/tmp/bbbc021 [--threads 12] [--limit-plates N]

Layout written: <data>/BBBC021_v1_image.csv, BBBC021_v1_moa.csv, <data>/images/<plate>/<file>.tif
which is the layout expected by cpvfm.data.load_metadata. Re-running skips existing files.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from cpvfm.data import CHANNELS, load_metadata
from cpvfm.remote import BBBC021_BASE, fetch_plate_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit-plates", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=24, help="files per range-request stream")
    ap.add_argument("--rounds", type=int, default=5, help="retry rounds for missing files")
    args = ap.parse_args()

    root = Path(args.data)
    root.mkdir(parents=True, exist_ok=True)
    for f in ("BBBC021_v1_image.csv", "BBBC021_v1_moa.csv"):
        if not (root / f).exists():
            r = requests.get(f"{BBBC021_BASE}/{f}", timeout=120)
            r.raise_for_status()
            (root / f).write_bytes(r.content)

    meta = load_metadata(root)
    jobs = {}
    for plate, d in meta.groupby("plate"):
        jobs[plate] = [Path(p).name for c in CHANNELS for p in d[f"path_{c}"]]
    plates = sorted(jobs)[: args.limit_plates or None]
    n_files = sum(len(jobs[p]) for p in plates)
    print(f"{len(meta)} fields, {len(plates)} plates, {n_files} files", flush=True)

    # several rounds: each round fetches the files still missing, in chunks so that several
    # range-request streams run per plate; transient network errors are retried in later rounds
    t0 = time.time()
    for rnd in range(1, args.rounds + 1):
        todo = {p: [n for n in jobs[p] if not (root / "images" / p / n).exists()] for p in plates}
        todo = {p: v for p, v in todo.items() if v}
        if not todo:
            break
        n_todo = sum(len(v) for v in todo.values())
        print(f"round {rnd}: {n_todo} files on {len(todo)} plates", flush=True)
        chunks = [(p, v[i:i + args.chunk]) for p, v in todo.items() for i in range(0, len(v), args.chunk)]
        done = 0
        with ThreadPoolExecutor(args.threads) as ex:
            futs = {ex.submit(fetch_plate_files, p, names, root / "images"): (p, len(names))
                    for p, names in chunks}
            for f in as_completed(futs):
                p, n = futs[f]
                try:
                    f.result()
                    done += n
                    print(f"  {p}: +{n}  ({done}/{n_todo} files, {time.time() - t0:.0f}s)", flush=True)
                except Exception as e:  # retried in the next round
                    print(f"  {p}: FAILED {type(e).__name__}: {e}", flush=True)
        if rnd < args.rounds:
            time.sleep(10 * rnd)
    missing = [(p, n) for p in plates for n in jobs[p] if not (root / "images" / p / n).exists()]
    print(f"missing files: {len(missing)}")
    if missing:
        for p, n in missing[:5]:
            print("  e.g.", p, n)
        raise SystemExit(f"{len(missing)} files missing after {args.rounds} rounds; run again to retry")

if __name__ == "__main__":
    main()

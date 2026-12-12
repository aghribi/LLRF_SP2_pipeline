#!/usr/bin/env python3
"""
build_run_index.py: one Parquet row per run found in the LLRF data store on CC-IN2P3.

A run is a unit of stored output:
- each `cooked_data*/step_*` folder (one pipeline step of one dataset version);
- the rest of each `cooked_data*` folder (loading, preprocessing, features: top-level
  files, `batches/`, `checkpoints/`);
- `raw_data/` as a whole;
- each subfolder of the other areas (`criann_runs/`, `epics_data/`, `labels/`, `legacy/`), plus the
  area's own top-level files when there are any.

`manifests/` holds the sha256 manifests and is not indexed. A run folder may hold one
`run.<script>.json` per script that wrote into it (`write_run_record` in
utilities/reporting/manifest.py: code_branch, code_version, code_commit, slurm_job,
finished_at, input_files). The row takes the code fields of the latest record and the
input files of all of them, keyed by script. Rows also carry the nearest
`PROVENANCE.md` and the matching `manifests/<name>.sha256.json`. The key is the path.

Run on CC with the project environment:
    python pipeline/00_scripts/build_run_index.py --root "$LLRF_STORE"
    python pipeline/00_scripts/build_run_index.py --root ... --dry-run   # summary only
"""
import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_AREAS = ("criann_runs", "epics_data", "labels", "legacy")
SKIP = ("manifests", "run_index.parquet")
UNITS = {"size_bytes": "byte"}
RUN_FIELDS = ("code_branch", "code_version", "code_commit", "slurm_job")


def file_stats(paths):
    size = n = 0
    latest = None
    for p in paths:
        try:
            st = os.lstat(p)
        except OSError:
            continue
        size += st.st_size
        n += 1
        latest = max(latest or st.st_mtime, st.st_mtime)
    return size, n, datetime.fromtimestamp(latest, timezone.utc) if latest else None


def walk_files(path):
    for d, _, files in os.walk(path):  # followlinks=False: symlinked folders are not entered
        for f in files:
            yield os.path.join(d, f)


def atomic_write(path, write, mode=0o644):
    """write(fileobj) through the descriptor of a fresh O_EXCL temp file next to path, then
    rename it onto path. The temp name is never reopened: the store is group-writable."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix="." + os.path.basename(path) + ".")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def nearest_provenance(path, root):
    while os.path.commonpath([path, root]) == root:
        p = os.path.join(path, "PROVENANCE.md")
        if os.path.isfile(p):
            return os.path.relpath(p, root)
        if path == root:
            return None
        path = os.path.dirname(path)
    return None


def run_record(path, problems):
    recs = []
    for name in sorted(os.listdir(path)):
        f = os.path.join(path, name)
        if not (name.startswith("run.") and name.endswith(".json")) or os.path.islink(f) or not os.path.isfile(f):
            continue
        try:
            with open(f) as fh:
                rec = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{f}: {e}")
            continue
        if not isinstance(rec, dict):
            problems.append(f"{f}: not a JSON object")
            continue
        recs.append((str(rec.get("finished_at", "")), name[len("run."):-len(".json")], rec))
    if not recs:
        return {}
    recs.sort(key=lambda r: r[0])
    latest = recs[-1][2]
    row = {k: str(latest[k]) for k in RUN_FIELDS if isinstance(latest.get(k), (str, int))}
    inputs = {script: rec["input_files"] for _, script, rec in recs if isinstance(rec.get("input_files"), list)}
    row["input_files_json"] = json.dumps(inputs, sort_keys=True) if inputs else None
    return row


def make_row(root, path, files, area, step, problems):
    size, n, modified = file_stats(files)
    name = os.path.basename(path)
    manifest = os.path.join(root, "manifests", f"{name}.sha256.json")
    row = {
        "path": os.path.relpath(path, root), "area": area, "step": step,
        "dataset_version": area.split("_")[-1] if area.startswith("cooked_data_") else None,
        "size_bytes": size, "n_files": n, "modified_at": modified,
        "provenance_file": nearest_provenance(path, root),
        "manifest_file": os.path.relpath(manifest, root) if os.path.isfile(manifest) else None,
    }
    row.update(run_record(path, problems))
    return row


def rows(root, problems):
    for area in sorted(os.listdir(root)):
        apath = os.path.join(root, area)
        if area in SKIP or area.startswith(".") or os.path.islink(apath) or not os.path.isdir(apath):
            continue
        if area == "raw_data":
            yield make_row(root, apath, walk_files(apath), area, None, problems)
            continue
        cooked = area.startswith("cooked_data")
        if not cooked and area not in SPLIT_AREAS:
            yield make_row(root, apath, walk_files(apath), area, None, problems)
            continue
        rest = []
        for e in sorted(os.listdir(apath)):
            p = os.path.join(apath, e)
            if os.path.islink(p):
                continue
            if os.path.isdir(p) and (not cooked or e.startswith("step_")):
                yield make_row(root, p, walk_files(p), area, e, problems)
            elif os.path.isdir(p):
                rest.extend(walk_files(p))
            else:
                rest.append(p)
        if rest:
            yield make_row(root, apath, rest, area, "base" if cooked else None, problems)


def builder_version():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        git = lambda *a: subprocess.run(("git", "-C", here) + a, capture_output=True, text=True, check=True).stdout.strip()
        return {"code_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "code_version": git("describe", "--tags", "--always", "--dirty"),
                "code_commit": git("rev-parse", "HEAD")}
    except (OSError, subprocess.CalledProcessError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="data store root")
    ap.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
    args = ap.parse_args()
    root = os.path.realpath(args.root)

    problems = []
    df = pd.DataFrame(list(rows(root, problems)))
    for col in df.columns:
        if col.endswith("_at"):
            df[col] = pd.to_datetime(df[col], utc=True)
        elif col in ("size_bytes", "n_files"):
            df[col] = df[col].astype("Int64")
        else:
            df[col] = df[col].astype("string")
    df = df.sort_values("path", ignore_index=True)

    print(f"{len(df)} runs under {root} ({df['size_bytes'].sum() / 1e9:.1f} GB)")
    print(df.groupby("area", dropna=False).agg(runs=("path", "size"), GB=("size_bytes", lambda s: round(s.sum() / 1e9, 2))).to_string())
    traced = df["provenance_file"].notna()
    if "code_commit" in df:
        traced |= df["code_commit"].notna()
    print(f"runs without PROVENANCE.md or run record: {int((~traced).sum())}")
    for p in problems:
        print("unreadable:", p)
    if args.dry_run:
        return

    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {"description": "SPIRAL2 LLRF run index, one row per stored run, keyed on path relative to the store root",
            "root": root, "built_at": datetime.now(timezone.utc).isoformat(),
            "builder": json.dumps(builder_version()), "units": json.dumps(UNITS),
            "self_reported": json.dumps(list(RUN_FIELDS) + ["input_files_json"])}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **{k: v.encode() for k, v in meta.items()}})
    out = os.path.join(root, "run_index.parquet")
    atomic_write(out, lambda fh: pq.write_table(table, fh))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

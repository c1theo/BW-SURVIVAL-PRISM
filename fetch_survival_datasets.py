"""Download and 64-hex SHA-256 pin ALL 6 official right-censored survival benchmarks
for BW-SURVIVAL-PRISM (25,411 real subjects, ZERO TabPFN v2.5):
  1. SUPPORT (Katzman DeepSurv / Vanderbilt, 8,873 subjects)
  2. METABRIC (Katzman DeepSurv / Curtis et al., 1,904 subjects)
  3. GBSG (Katzman DeepSurv / Rotterdam+GBSG, 2,232 subjects)
  4. FLCHAIN (CRAN survival / Mayo Clinic, 7,874 subjects)
  5. WHAS500 (scikit-survival / Hosmer & Lemeshow, 500 subjects)
  6. NWTCO (CRAN survival / National Wilms Tumor Study, 4,028 subjects)
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import pathlib
import urllib.request

import h5py
import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "support": {
        "file": "support_train_test.h5",
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/support/support_train_test.h5",
    },
    "metabric": {
        "file": "metabric_IHC4_clinical_train_test.h5",
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/metabric/metabric_IHC4_clinical_train_test.h5",
    },
    "gbsg": {
        "file": "gbsg_cancer_train_test.h5",
        "url": "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/gbsg/gbsg_cancer_train_test.h5",
    },
    "flchain": {
        "file": "flchain.csv",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/flchain.csv",
    },
    "whas500": {
        "file": "whas500.arff",
        "url": "https://raw.githubusercontent.com/sebp/scikit-survival/master/sksurv/datasets/data/whas500.arff",
    },
    "nwtco": {
        "file": "nwtco.csv",
        "url": "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/nwtco.csv",
    },
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {"datasets": {}}
    total_rows = 0
    total_events = 0

    for name, spec in SOURCES.items():
        dst = DATA_DIR / spec["file"]
        if not dst.exists() or dst.stat().st_size < 1000:
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())

        sha = sha256_file(dst)
        nbytes = dst.stat().st_size

        # Inspect raw cohort counts
        if dst.suffix == ".h5":
            with h5py.File(dst, "r") as f:
                n_r = len(f["train"]["t"]) + len(f["test"]["t"])
                n_e = int(np.sum(f["train"]["e"][:]) + np.sum(f["test"]["e"][:]))
                d_f = int(f["train"]["x"].shape[1])
        elif name == "flchain":
            df = pd.read_csv(dst)
            n_r = len(df)
            n_e = int(df["death"].sum())
            d_f = df.shape[1] - 3
        elif name == "nwtco":
            df = pd.read_csv(dst)
            n_r = len(df)
            n_e = int(df["rel"].sum())
            d_f = df.shape[1] - 3
        elif name == "whas500":
            data, meta = arff.loadarff(dst)
            df = pd.DataFrame(data)
            ev = df["fstat"].apply(lambda v: int(v.decode() if isinstance(v, (bytes, bytearray)) else v))
            n_r = len(df)
            n_e = int(ev.sum())
            d_f = df.shape[1] - 2
        else:
            raise ValueError(name)

        total_rows += n_r
        total_events += n_e
        manifest["datasets"][name] = {
            "file": spec["file"],
            "url": spec["url"],
            "bytes": nbytes,
            "sha256": sha,
            "n_rows": int(n_r),
            "n_events": int(n_e),
            "censoring_rate": round(float(1.0 - n_e / max(n_r, 1)), 6),
            "raw_feature_cols": int(d_f),
        }
        print(
            f"[OK] {name:10s} | N={n_r:5,d} | Events={n_e:5,d} | Cens={(1.0 - n_e/n_r)*100:5.1f}% | "
            f"{nbytes:8,d} B | {sha[:16]}...",
            flush=True,
        )

    manifest["total_rows"] = int(total_rows)
    manifest["total_events"] = int(total_events)
    (DATA_DIR / "manifest_survival_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] All 6 official survival benchmarks pinned: {total_rows:,} subjects, {total_events:,} events!", flush=True)


if __name__ == "__main__":
    main()

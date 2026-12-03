#!/usr/bin/env python3
"""Fetch ARQ-CRISP 2025 Zenodo record 17336133 and print the exact downloaded file schema."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from r2s_calib.adapters.arq_crisp import download_arq_crisp_zenodo


def main() -> int:
    dataset_dir = Path("data/arq_crisp/dataset")
    download_arq_crisp_zenodo(dataset_dir)

    files = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and p.name != "README.md"
    )
    print(f"\nDownloaded {len(files)} files under {dataset_dir}:")
    for p in files[:25]:
        print(f"  - {p.relative_to(dataset_dir)} ({p.stat().st_size / 1024:.1f} KB)")
    if len(files) > 25:
        print(f"  ... ({len(files) - 25} more files)")

    sample_csv = next((p for p in files if p.suffix.lower() == ".csv"), None)
    if sample_csv is not None:
        df = pd.read_csv(sample_csv, nrows=5)
        print(f"\nSample CSV: {sample_csv.relative_to(dataset_dir)}")
        print(f"Columns ({len(df.columns)}): {list(df.columns)[:20]}")
        print(df.head(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check the compact records and unpack the benchmark work tree into a new directory."""
from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZipFile

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("benchmark"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "benchmark_records.zip"
    args.destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive:
        for record in archive.infolist():
            name = Path(record.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unexpected archive path {name}")
            dest = args.destination / name
            if dest.exists():
                raise FileExistsError(f"Existing benchmark record: {dest}")
        archive.extractall(args.destination)
    print(f"Frozen benchmark installed to {args.destination}")

if __name__ == "__main__":
    main()

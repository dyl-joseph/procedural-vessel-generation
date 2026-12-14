"""Generate a range using the pinned renderer and publish its manifest without replacing an older one."""
import argparse
import csv
import fcntl
import filecmp
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def publish_manifest(candidate, destination):
    try:
        os.link(candidate, destination)
    except FileExistsError:
        if not filecmp.cmp(candidate, destination, shallow=False):
            raise ValueError(f"Manifest differs from the existing {destination}; use a new manifest name")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("-n", type=int, default=1_000_000)
    parser.add_argument("--manifest")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--res", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--bg-variation", type=float, default=0.0)
    args = parser.parse_args()
    if args.start < 0 or args.n < 0:
        parser.error("start and count must be nonnegative")
    name = args.manifest or (f"manifest_{args.start}_{args.start + args.n}.csv" if args.start else "manifest.csv")
    if Path(name).name != name or name in (".", ".."):
        parser.error("manifest must be a filename")
    args.out.mkdir(exist_ok=True, parents=True)
    destination = args.out / name
    with (args.out / ".generation.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=args.out) as work:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            with destination.open(newline="") as f:
                rows = csv.DictReader(f)
                if rows.fieldnames is None or "index" not in rows.fieldnames:
                    parser.error(f"existing {name} has no index column")
                count = 0
                for count, row in enumerate(rows, 1):
                    if int(row["index"]) != args.start + count - 1:
                        parser.error(f"existing {name} describes another range")
                if count != args.n:
                    parser.error(f"existing {name} describes another range")
        candidate = Path(work).resolve() / "manifest.csv"
        subprocess.run([sys.executable, str(Path(__file__).with_name("generate_dataset.py")),
                        "--out", str(args.out), "--start", str(args.start), "-n", str(args.n),
                        "--workers", str(args.workers), "--quality", str(args.quality),
                        "--res", str(args.res), "--density", str(args.density),
                        "--bg-variation", str(args.bg_variation), "--manifest", str(candidate)], check=True)
        publish_manifest(candidate, destination)


if __name__ == "__main__":
    main()

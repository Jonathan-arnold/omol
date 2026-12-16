"""Download and extract OMol25 splits from Meta's public file server.

URLs are from DATASET.md in https://huggingface.co/facebook/OMol25 (OMol-0
release, 2025-05-14). No login is needed. Run on Savio's data transfer node:

    python -m omol.data.download --out $OMOL_RAW                 # train_4M + val
    python -m omol.data.download --out $OMOL_RAW --splits val    # just one

Downloads resume after interruption (HTTP Range), and each archive is
extracted into <out>/<split>/ once fully downloaded.
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = "https://dl.fbaipublicfiles.com/opencatalystproject/data/omol/250514"
SPLITS = {
    "train_4M": f"{BASE}/train_4M.tar.gz",  # 3,986,754 structures, ~19 GB
    "val": f"{BASE}/val.tar.gz",  # 2,762,021 structures, ~20 GB
}
DEFAULT_SPLITS = ["train_4M", "val"]


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch(url: str, dest: Path, chunk: int = 16 << 20) -> None:
    """Download url to dest, resuming a partial dest.part if present."""
    total = _remote_size(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"already downloaded: {dest.name} ({total / 1e9:.1f} GB)")
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > total:
        part.unlink()
        have = 0

    print(f"downloading {url}\n  -> {dest} ({total / 1e9:.1f} GB, resuming at {have / 1e9:.1f} GB)")
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    t0, last = time.time(), 0.0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
        if have and r.status != 206:
            raise RuntimeError(f"server ignored Range request (status {r.status}); delete {part} and retry")
        got = have
        while buf := r.read(chunk):
            f.write(buf)
            got += len(buf)
            now = time.time()
            if now - last > 30:
                rate = (got - have) / (now - t0) / 1e6
                print(f"  {got / 1e9:6.1f} / {total / 1e9:.1f} GB  {rate:6.1f} MB/s", flush=True)
                last = now
    if part.stat().st_size != total:
        raise RuntimeError(f"{part}: got {part.stat().st_size} bytes, expected {total}; rerun to resume")
    part.rename(dest)


def extract(archive: Path, dest: Path) -> None:
    marker = dest / ".extracted"
    if marker.exists():
        print(f"already extracted: {dest}")
        return
    tmp = dest.with_name(dest.name + ".extracting")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    print(f"extracting {archive.name} -> {dest}")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(tmp, filter="data")
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    marker.touch()
    files = sorted(p for p in dest.rglob("*") if p.is_file() and p.name != ".extracted")
    lmdbs = [p for p in files if p.suffix == ".aselmdb"]
    print(f"  {len(files)} files, {len(lmdbs)} .aselmdb; dirs containing them:")
    for d in sorted({p.parent for p in lmdbs}):
        print(f"    {d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS, choices=sorted(SPLITS))
    ap.add_argument("--delete-archives", action="store_true", help="remove .tar.gz after extraction")
    ap.add_argument("--dry-run", action="store_true", help="print sizes and exit")
    args = ap.parse_args()

    if args.dry_run:
        for s in args.splits:
            print(f"{s:10s} {_remote_size(SPLITS[s]) / 1e9:6.1f} GB  {SPLITS[s]}")
        return

    archives = args.out / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    for s in args.splits:
        tgz = archives / f"{s}.tar.gz"
        fetch(SPLITS[s], tgz)
        extract(tgz, args.out / s)
        if args.delete_archives:
            tgz.unlink()
    print("done")


if __name__ == "__main__":
    main()

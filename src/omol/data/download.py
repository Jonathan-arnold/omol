"""Download OMol25 splits from the (gated) Hugging Face repo.

The exact file names live in the gated DATASET.md, so this script does not
hard-code them. Workflow on Savio (ideally on the data transfer node):

    hf auth login                                   # once; token must have accepted the gate
    python -m omol.data.download --list             # see what files exist
    python -m omol.data.download --out $DATA/raw --include '*4M*' --include '*val*'

Any downloaded .tar / .tar.gz / .tgz archives are extracted in place.
"""

from __future__ import annotations

import argparse
import fnmatch
import tarfile
from pathlib import Path

REPO_ID = "facebook/OMol25"
REPO_TYPE = "model"  # the OMol25 files are served from the model-type repo


def list_files(repo_id: str = REPO_ID, repo_type: str = REPO_TYPE) -> list[tuple[str, int | None]]:
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    api = HfApi()
    out = []
    for entry in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True):
        if isinstance(entry, RepoFile):
            out.append((entry.path, entry.size))
    return sorted(out)


def _fmt_size(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _extract(archive: Path) -> None:
    dest = archive.parent
    marker = archive.with_name(archive.name + ".extracted")
    if marker.exists():
        print(f"already extracted: {archive.name}")
        return
    print(f"extracting {archive.name} -> {dest}")
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")
    marker.touch()


def download(out: Path, include: list[str], extract: bool = True, dry_run: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    files = list_files()
    selected = [(p, s) for p, s in files if any(fnmatch.fnmatch(p, pat) for pat in include)]
    if not selected:
        raise SystemExit(f"No files match {include}. Run with --list to see available files.")

    total = sum(s or 0 for _, s in selected)
    print(f"{len(selected)} files, {_fmt_size(total)} total:")
    for p, s in selected:
        print(f"  {_fmt_size(s):>10}  {p}")
    if dry_run:
        return

    out.mkdir(parents=True, exist_ok=True)
    for path, _ in selected:
        local = Path(hf_hub_download(REPO_ID, path, repo_type=REPO_TYPE, local_dir=out))
        if extract and local.name.endswith((".tar", ".tar.gz", ".tgz")):
            _extract(local)
    print("done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list files in the repo and exit")
    ap.add_argument("--out", type=Path, help="download directory")
    ap.add_argument("--include", action="append", default=[], help="glob on repo paths (repeatable)")
    ap.add_argument("--no-extract", action="store_true", help="do not extract tar archives")
    ap.add_argument("--dry-run", action="store_true", help="show what would be downloaded")
    args = ap.parse_args()

    if args.list:
        for p, s in list_files():
            print(f"{_fmt_size(s):>10}  {p}")
        return
    if args.out is None or not args.include:
        ap.error("--out and at least one --include are required (or use --list)")
    download(args.out, args.include, extract=not args.no_extract, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

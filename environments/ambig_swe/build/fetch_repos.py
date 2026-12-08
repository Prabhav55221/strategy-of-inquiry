"""Downloads a code snapshot (no git history) of each kept Ambig-SWE case at its base commit.

Usage:
    python environments/ambig_swe/build/fetch_repos.py [--ids django__django-14539 ...]
"""
import argparse
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA = REPO_ROOT / "data" / "ambig_swe"
CASES = DATA / "cases.json"
REPOS = DATA / "repos"


def snapshot_dir(case: dict) -> Path:
    return REPOS / f"{case['repo'].replace('/', '__')}__{case['base_commit'][:12]}"


def fetch(case: dict) -> Path:
    out = snapshot_dir(case)
    if out.exists():
        return out
    url = f"https://codeload.github.com/{case['repo']}/tar.gz/{case['base_commit']}"
    data = urllib.request.urlopen(url, timeout=300).read()
    tmp = out.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(tmp, filter="data")
    (top,) = tmp.iterdir()
    top.rename(out)
    tmp.rmdir()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()
    cases = [c for c in json.loads(CASES.read_text()) if c["keep"] and (not args.ids or c["instance_id"] in args.ids)]
    for c in cases:
        print(f"{c['instance_id']:36} -> {fetch(c)}")


if __name__ == "__main__":
    main()

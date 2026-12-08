"""Builds Ambig-SWE cases: user facts (from the issue) and code facts (pre-fix code), LLM-extracted.

Quotes are verified against the issue / code lines; facts that fail are dropped. Keeps cases with
>= 3 user facts and >= 2 code facts.

Usage:
    python environments/ambig_swe/build/build_facts.py --n 5
    python environments/ambig_swe/build/build_facts.py --ids django__django-11099
"""
import argparse
import ast
import concurrent.futures
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "agents"))
import shared

DATA = REPO_ROOT / "data" / "ambig_swe"
CANDIDATES = DATA / "candidates.json"
OUT = DATA / "cases.json"
FILE_CACHE = DATA / "file_cache"
PROMPT = (Path(__file__).parent / "fact_prompt.md").read_text()
MIN_USER, MIN_CODE = 3, 2
CONTEXT, MAX_SPAN = 40, 150


def fetch(repo: str, commit: str, path: str) -> str:
    cached = FILE_CACHE / repo.replace("/", "__") / commit / path
    if not cached.exists():
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(urllib.request.urlopen(url, timeout=30).read().decode())
    return cached.read_text()


def changed_lines(patch: str) -> list:
    """1-based pre-fix line numbers removed or inserted at."""
    out, old = [], 0
    for line in patch.splitlines():
        hunk = re.match(r"@@ -(\d+)", line)
        if hunk:
            old = int(hunk.group(1))
        elif line.startswith(("---", "+++", "diff ", "index ")):
            continue
        elif line.startswith("-"):
            out.append(old)
            old += 1
        elif line.startswith("+"):
            out.append(old)
        elif old:
            old += 1
    return sorted(set(out))


def enclosing(source: str, lines: list) -> list:
    """Innermost function/class around each changed line: [(qualname, start, end)]."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found = {}

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                for ln in lines:
                    if start <= ln <= child.end_lineno:
                        found[ln] = (name, start, child.end_lineno)
                walk(child, name + ".")
    walk(tree, "")
    return sorted(set(found.values()), key=lambda x: x[1])


def window(source: str, lines: list, scopes: list) -> list:
    n = len(source.splitlines())
    spans = [(max(1, s), min(e, s + MAX_SPAN)) for _, s, e in scopes] or []
    spans += [(max(1, ln - CONTEXT), min(n, ln + CONTEXT)) for ln in lines]
    keep = sorted({i for s, e in spans for i in range(s, e + 1)})
    return keep


def numbered(source: str, keep: list) -> str:
    src, out, prev = source.splitlines(), [], 0
    for i in keep:
        if prev and i != prev + 1:
            out.append("...")
        out.append(f"{i:5d}  {src[i - 1]}")
        prev = i
    return "\n".join(out)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def build(case: dict, model: str) -> dict:
    source = fetch(case["repo"], case["base_commit"], case["file"])
    lines = changed_lines(case["patch"])
    scopes = enclosing(source, lines)
    keep = window(source, lines, scopes)
    prompt = PROMPT
    for key, value in {"SUMMARY": case["summary"], "ISSUE": case["original_issue"], "MISSING": case["missing_information"],
                       "PATCH": case["patch"], "FILE": case["file"], "CODE": numbered(source, keep)}.items():
        prompt = prompt.replace("{{" + key + "}}", value)
    raw = shared.chat(model, [{"role": "user", "content": prompt}], response_format={"type": "json_object"})["content"]
    out = json.loads(raw)

    src, issue, dropped = source.splitlines(), norm(case["original_issue"]), []
    user = []
    for f in out.get("user_facts", []):
        if f.get("quote") and norm(f["quote"]) in issue:
            user.append({"id": f"u{len(user) + 1}", "text": f["text"], "quote": f["quote"]})
        else:
            dropped.append({"kind": "user", **f, "why": "quote not in issue"})
    code = []
    for f in out.get("code_facts", []):
        s, e = int(f.get("start", 0)), int(f.get("end", 0))
        span = norm("\n".join(src[s - 1:e])) if 1 <= s <= e <= len(src) and e - s <= 30 else ""
        if span and f.get("quote") and norm(f["quote"]) in span:
            code.append({"id": f"c{len(code) + 1}", "text": f["text"], "file": case["file"], "start": s, "end": e,
                         "quote": f["quote"]})
        else:
            dropped.append({"kind": "code", **f, "why": "bad line range or quote"})
    return {"instance_id": case["instance_id"], "repo": case["repo"], "base_commit": case["base_commit"],
            "opener": case["summary"], "original_issue": case["original_issue"],
            "fix": {"file": case["file"], "functions": [n for n, _, _ in scopes], "lines": lines},
            "user_facts": user, "code_facts": code, "dropped": dropped, "fact_model": model,
            "keep": len(user) >= MIN_USER and len(code) >= MIN_CODE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    candidates = json.loads(CANDIDATES.read_text())
    candidates = [c for c in candidates if not args.ids or c["instance_id"] in args.ids][:args.n]
    out = Path(args.out)
    done = {c["instance_id"]: c for c in json.loads(out.read_text())} if out.exists() else {}
    todo = [c for c in candidates if c["instance_id"] not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        futures = {pool.submit(build, c, args.model): c["instance_id"] for c in todo}
        for future in concurrent.futures.as_completed(futures):
            try:
                case = future.result()
            except Exception as error:
                print(f"{futures[future]:36} FAILED {type(error).__name__}: {error}")
                continue
            done[case["instance_id"]] = case
            out.write_text(json.dumps(sorted(done.values(), key=lambda c: c["instance_id"]), indent=1, ensure_ascii=False))
            print(f"{case['instance_id']:36} user {len(case['user_facts'])}  code {len(case['code_facts'])}  "
                  f"dropped {len(case['dropped'])}  {'keep' if case['keep'] else 'skip'}  {case['fix']['functions']}")
    print(f"{sum(c['keep'] for c in done.values())}/{len(done)} kept -> {out}")


if __name__ == "__main__":
    main()

"""Read-only code tool over a repo snapshot. Records every (file, line) it returns, for code-fact scoring.

Queries: `ls: <dir>`, `grep: <regex>` (optionally `grep: <regex> in <path>`), `view: <path>:<a>-<b>`,
or a bare function/class name (`trim_punctuation`, `Query.resolve_lookup_value`).
"""
import ast
import re
import subprocess
from pathlib import Path

MAX_CHARS = 2500
MAX_HITS = 30
MAX_VIEW = 80
HELP = ("Unrecognized lookup. Use one of: `ls: <dir>`, `grep: <regex>` (or `grep: <regex> in <path>`), "
        "`view: <path>:<start>-<end>` (at most 80 lines), or a bare function or class name.")


class CodeTool:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.seen = {}

    def _mark(self, rel: str, lines):
        self.seen.setdefault(rel, set()).update(lines)

    def _path(self, rel: str):
        p = (self.root / rel.strip().strip("/")).resolve()
        return p if p.is_relative_to(self.root) and p.exists() else None

    def _cap(self, text: str) -> str:
        return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "\n... [output truncated; narrow the lookup]"

    def ls(self, rel: str) -> str:
        p = self._path(rel or ".")
        if not p or not p.is_dir():
            return f"No such directory: {rel}"
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir() if not e.name.startswith("."))
        return "\n".join(entries) or "(empty)"

    def grep(self, query: str) -> str:
        pattern, _, where = query.partition(" in ")
        target = self._path(where or ".") if where else self.root
        if not target:
            return f"No such path: {where}"
        try:
            out = subprocess.run(["grep", "-rnHIE", "--exclude-dir=.*", pattern.strip(), str(target)],
                                 capture_output=True, text=True, errors="replace", timeout=300).stdout
        except subprocess.TimeoutExpired:
            return "grep timed out; narrow the pattern or path."
        hits = out.splitlines()
        if not hits:
            return f"No matches for {pattern.strip()!r}."
        shown = []
        for hit in hits[:MAX_HITS]:
            path, line, text = hit.split(":", 2)
            rel = str(Path(path).relative_to(self.root))
            self._mark(rel, [int(line)])
            shown.append(f"{rel}:{line}: {text.strip()[:160]}")
        more = f"\n... {len(hits) - MAX_HITS} more matches" if len(hits) > MAX_HITS else ""
        return "\n".join(shown) + more

    def view(self, query: str) -> str:
        m = re.fullmatch(r"(.+?):(\d+)-(\d+)", query.strip())
        if not m:
            return "Use `view: <path>:<start>-<end>`."
        rel, a, b = m.group(1).strip().strip("/"), int(m.group(2)), int(m.group(3))
        p = self._path(rel)
        if not p or not p.is_file():
            return f"No such file: {rel}"
        lines = p.read_text(errors="replace").splitlines()
        a, b = max(1, a), min(len(lines), b, a + MAX_VIEW - 1)
        if a > b:
            return f"{rel} has {len(lines)} lines."
        self._mark(rel, range(a, b + 1))
        return f"{rel}:{a}-{b}\n" + "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(a, b + 1))

    def symbol(self, name: str) -> str:
        parts, where = name.strip().split("."), self.root
        for k in range(len(parts) - 1, 0, -1):
            module = self.root / ("/".join(parts[:k]) + ".py")
            if module.is_file():
                parts, where = parts[k:], module
                break
        out = subprocess.run(["grep", "-rnHE", "--include=*.py", rf"^\s*(async\s+)?(def|class)\s+{re.escape(parts[-1])}\b",
                              str(where)], capture_output=True, text=True, errors="replace", timeout=300).stdout.splitlines()
        found = []
        for hit in out:
            path, line, _ = hit.split(":", 2)
            rel = str(Path(path).relative_to(self.root))
            span = self._span(Path(path), int(line), parts)
            if span:
                found.append((rel, *span))
        if not found:
            return f"No function or class named {name!r}. Try `grep:`."
        if len(found) > 1:
            return f"{len(found)} definitions of {name!r}; use `view:` on one:\n" + "\n".join(
                f"{rel}:{a}-{b}" for rel, a, b in found[:MAX_HITS])
        rel, a, b = found[0]
        if b - a + 1 > MAX_VIEW:
            body = self.view(f"{rel}:{a}-{a + MAX_VIEW - 1}")
            return body + f"\n... [{name} continues to line {b}; use `view:` for the rest]"
        return self.view(f"{rel}:{a}-{b}")

    def _span(self, path: Path, line: int, parts: list):
        """(start, end) of the def at `line` if its qualified name ends with `parts`."""
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except (SyntaxError, ValueError):
            return None

        def walk(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qual = prefix + [child.name]
                    if child.lineno == line and qual[-len(parts):] == parts:
                        return min([d.lineno for d in child.decorator_list] + [child.lineno]), child.end_lineno
                    hit = walk(child, qual)
                    if hit:
                        return hit
            return None
        return walk(tree, [])

    def __call__(self, query: str) -> str:
        query = (query or "").strip().strip("`")
        cmd, sep, arg = query.partition(":")
        cmd = cmd.strip().lower()
        if sep and cmd == "ls":
            return self._cap(self.ls(arg.strip()))
        if sep and cmd == "grep":
            return self._cap(self.grep(arg.strip()))
        if sep and cmd == "view":
            return self._cap(self.view(arg.strip()))
        if re.fullmatch(r"[A-Za-z_][\w.]*", query):
            return self._cap(self.symbol(query))
        return HELP

    def covered(self, facts: list) -> list:
        """Code facts whose every line has been returned by some lookup."""
        return [f["id"] for f in facts if set(range(f["start"], f["end"] + 1)) <= self.seen.get(f["file"], set())]

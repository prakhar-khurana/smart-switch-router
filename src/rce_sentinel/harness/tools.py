"""Workspace tools: the same small set for every model, sandboxed to one folder.

Definitions are frozen text. Provider caches and Claude's thinking blocks both break when a
tool description changes mid-session, so nothing here depends on the model or the state.
"""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from typing import Any

from rce_sentinel.harness.secrets import MARK, restores_a_mark

MAX_OUTPUT = 30_000       # characters a model sees from one call
MAX_STORED = 400_000      # characters kept for recall
MAX_FILE = 2_000_000
MAX_TREE = 20_000         # files watched for changes; larger folders are not watched
Tree = dict[str, list[int]]   # path: [size, mtime_ns]
OFF_LIMITS = {".git", ".rce-sentinel"}   # repository internals; session logs and state
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
             ".rce-sentinel", ".pytest_cache", ".ruff_cache"}
SECRET_FILE = re.compile(r"(^|/)(\.env(\.(?!example|sample)[^/]*)?|[^/]*\.(pem|key|p12|pfx)|"
                         r"id_(rsa|dsa|ecdsa|ed25519)|credentials(\.json)?|\.netrc|\.npmrc|"
                         r"service-account[^/]*\.json)$", re.I)


def _tool(name: str, description: str, required: list[str], **props: Any) -> dict[str, Any]:
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}


def _s(description: str, **more: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **more}


TOOLS = [
    _tool("read_file", "Read a text file. Lines come back numbered as 'N| text'.", ["path"],
          path=_s("Path inside the workspace"),
          offset={"type": "integer", "description": "First line, from 1"},
          limit={"type": "integer", "description": "Number of lines"}),
    _tool("list_files", "List workspace files, optionally matching a glob.", [],
          glob=_s("For example src/**/*.py")),
    _tool("search", "Search file contents with an extended regular expression.", ["pattern"],
          pattern=_s("Regular expression"), glob=_s("Only files matching this glob")),
    _tool("write_file", "Create a file or replace its whole content.", ["path", "content"],
          path=_s("Path inside the workspace"), content=_s("Full file content")),
    _tool("edit_file", "Replace exact text in a file. old must occur once unless all is true.",
          ["path", "old", "new"], path=_s("Path inside the workspace"),
          old=_s("Exact text to replace, without line numbers"), new=_s("Replacement"),
          all={"type": "boolean", "description": "Replace every occurrence"}),
    _tool("bash", "Run a shell command in the workspace.", ["command"],
          command=_s("The command"),
          timeout={"type": "integer", "description": "Seconds before it is stopped"}),
    _tool("note", "Record a decision, plan or open issue so any later model keeps to it. "
          "resolved closes the open issues. ruled_out records an approach that was tried and "
          "given up, with the reason.", ["kind", "text"],
          kind=_s("What it is", enum=["decision", "plan", "issue", "resolved", "ruled_out"]),
          text=_s("One sentence")),
    _tool("recall", "Get back earlier context in full: by id (m12), or search it by text.",
          [], id=_s("Message id such as m12"), query=_s("Text to find"),
          offset={"type": "integer", "description": "First character, for long items"}),
]
SCHEMAS = {t["name"]: t["parameters"] for t in TOOLS}
RISK = {"write_file": "write", "edit_file": "write", "bash": "exec"}


class ToolError(Exception):
    pass


@dataclass
class Result:
    text: str                     # what the model reads
    ok: bool = True
    full: str = ""                # untruncated output, when longer
    diff: str = ""
    undo: dict[str, Any] | None = None   # {"path", "before", "after": digest}
    touched: list[str] = field(default_factory=list)   # files a command changed


def check_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Arguments with simple types repaired; small models often quote numbers."""
    if name not in SCHEMAS:
        raise ToolError(f"unknown tool {name!r}; tools: {', '.join(SCHEMAS)}")
    props, out = SCHEMAS[name]["properties"], {}
    for key, val in args.items():
        if key not in props or val is None:
            continue
        want = props[key]["type"]
        if want == "integer" and not isinstance(val, int):
            if not str(val).strip().lstrip("-").isdigit():
                raise ToolError(f"{key} must be an integer")
            val = int(str(val))
        elif want == "boolean" and not isinstance(val, bool):
            val = str(val).lower() in ("true", "1", "yes")
        elif want == "string" and not isinstance(val, str):
            raise ToolError(f"{key} must be a string")
        if "enum" in props[key] and val not in props[key]["enum"]:
            raise ToolError(f"{key} must be one of {', '.join(props[key]['enum'])}")
        out[key] = val
    if missing := [k for k in SCHEMAS[name]["required"] if k not in out]:
        raise ToolError(f"missing argument(s): {', '.join(missing)}")
    return out


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    """Head and tail with a marker between: errors usually sit at the end."""
    if len(text) <= limit:
        return text
    head, tail = limit * 2 // 3, limit // 3
    return (f"{text[:head]}\n[... {len(text) - head - tail} characters left out ...]\n"
            f"{text[-tail:]}")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unified(path: str, before: str, after: str) -> str:
    rows = difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{path}",
                                f"b/{path}", lineterm="")
    return clip("\n".join(rows), 60_000)


def tree_diff(old: Tree, new: Tree) -> list[str]:
    """Paths added, removed or changed between two snapshots."""
    return sorted(p for p in old.keys() | new.keys() if old.get(p) != new.get(p))


class Workspace:
    def __init__(self, root: Path, *, timeout: int = 120, drop_env: set[str] | None = None):
        self.root = root.resolve()
        self.timeout = timeout
        self.drop_env = drop_env or set()

    # --- paths -------------------------------------------------------------------------
    def path(self, rel: str) -> Path:
        target = (self.root / rel).resolve()   # follows symlinks, so they cannot escape
        if not target.is_relative_to(self.root):
            raise ToolError(f"{rel} is outside the workspace")
        if hit := OFF_LIMITS & set(target.relative_to(self.root).parts):
            raise ToolError(f"the {min(hit)} folder is off limits to file tools")
        return target

    def name(self, target: Path) -> str:
        return target.relative_to(self.root).as_posix()

    def risk(self, name: str, args: dict[str, Any]) -> str:
        """read, write, exec, or secret (always needs approval)."""
        if name in ("read_file", "write_file", "edit_file"):
            rel = str(args.get("path", ""))
            if SECRET_FILE.search(rel) or SECRET_FILE.search(self.path(rel).as_posix()):
                return "secret"
        return RISK.get(name, "read")

    def _names(self) -> list[str]:
        """Tracked and untracked files git does not ignore; a plain walk outside git."""
        try:
            got = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"],
                                 cwd=self.root, capture_output=True, timeout=20, check=True)
            names = [n for n in got.stdout.decode(errors="replace").split("\0") if n]
        except (subprocess.SubprocessError, OSError):
            names = []
            for base, dirs, found in os.walk(self.root):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                names += [(Path(base) / f).relative_to(self.root).as_posix() for f in found]
        return sorted(n for n in set(names) if not SKIP_DIRS & set(n.split("/")))

    def snapshot(self) -> Tree | None:
        """Size and time of every file, to see what a command or someone else changed."""
        names = self._names()
        if len(names) > MAX_TREE:
            return None
        out: Tree = {}
        for n in names:
            try:
                st = os.stat(os.path.join(self.root, n))
            except OSError:
                continue
            if S_ISREG(st.st_mode):
                out[n] = [st.st_size, st.st_mtime_ns]
        return out

    def files(self, glob: str = "") -> list[str]:
        names = [n for n in self._names() if (self.root / n).is_file()]
        if glob:
            flat = glob.replace("**/", "*")
            names = [n for n in names if fnmatch.fnmatch(n, glob) or fnmatch.fnmatch(n, flat)
                     or ("/" not in glob and fnmatch.fnmatch(n.rsplit("/", 1)[-1], glob))]
        return names

    def text_of(self, target: Path, rel: str, *, exact: bool = False) -> str:
        if not target.is_file():
            raise ToolError(f"no such file: {rel}")
        if target.stat().st_size > MAX_FILE:
            raise ToolError(f"{rel} is larger than {MAX_FILE} bytes; use bash to sample it")
        raw = target.read_bytes()
        if b"\0" in raw[:8000]:
            raise ToolError(f"{rel} is a binary file")
        try:
            return raw.decode()
        except UnicodeDecodeError as exc:
            if exact:   # writing it back would change bytes nobody asked to change
                raise ToolError(f"{rel} is not UTF-8; change it with bash") from exc
            return raw.decode(errors="replace")

    # --- changes -----------------------------------------------------------------------
    def change(self, name: str, args: dict[str, Any]) -> tuple[Path, str | None, str]:
        """(target, content before or None, content after) without touching the disk."""
        target = self.path(args["path"])
        if target.is_dir():
            raise ToolError(f"{args['path']} is a folder")
        before = self.text_of(target, args["path"], exact=True) if target.exists() else None
        if name == "write_file":
            return target, before, self._unmarked(before, args["content"])
        if before is None:
            raise ToolError(f"no such file: {args['path']}")
        n = before.count(args["old"]) if args["old"] else 0
        if n == 0 and MARK in args["old"]:
            raise ToolError("old text contains a removal mark; the file holds the real secret "
                            "there. Pick old text that leaves that value out")
        if n == 0:
            raise ToolError("old text not found; read the file and copy it exactly")
        if n > 1 and not args.get("all"):
            raise ToolError(f"old text occurs {n} times; add context or set all")
        return target, before, self._unmarked(before, before.replace(args["old"], args["new"]))

    @staticmethod
    def _unmarked(before: str | None, after: str) -> str:
        if restores_a_mark(before, after):
            raise ToolError("this would write a removal mark where a real secret belongs. "
                            "Leave that line as it is, or read the value from the environment")
        return after

    def preview(self, name: str, args: dict[str, Any]) -> str:
        """The diff a write would make, for the approval card."""
        if name not in ("write_file", "edit_file"):
            return ""
        target, before, after = self.change(name, args)
        return unified(self.name(target), before or "", after)

    # --- run ---------------------------------------------------------------------------
    def run(self, name: str, args: dict[str, Any], cancel: threading.Event) -> Result:
        return getattr(self, f"_{name}")(args, cancel)   # type: ignore[no-any-return]

    def _read_file(self, a: dict[str, Any], _: threading.Event) -> Result:
        lines = self.text_of(self.path(a["path"]), a["path"]).splitlines()
        first = max(a.get("offset", 1), 1)
        part = lines[first - 1:first - 1 + a["limit"]] if "limit" in a else lines[first - 1:]
        body = "\n".join(f"{i}| {t}" for i, t in enumerate(part, first))
        if len(part) < len(lines):
            body += f"\n[lines {first}-{first + len(part) - 1} of {len(lines)}]"
        return Result(body or "(empty file)")

    def _list_files(self, a: dict[str, Any], _: threading.Event) -> Result:
        names = self.files(a.get("glob", ""))
        more = f"\n[{len(names) - 400} more; narrow the glob]" if len(names) > 400 else ""
        return Result("\n".join(names[:400]) + more or "(no files)")

    def _search(self, a: dict[str, Any], _: threading.Event) -> Result:
        names = [n for n in self.files(a.get("glob", "")) if not SECRET_FILE.search(n)]
        out: list[str] = []
        for i in range(0, len(names), 500):
            try:
                got = subprocess.run(["grep", "-nHIE", "-e", a["pattern"], "--",
                                      *names[i:i + 500]], cwd=self.root, capture_output=True,
                                     text=True, errors="replace", timeout=20, check=False)
            except subprocess.TimeoutExpired as exc:
                raise ToolError("search took over 20 s; use a simpler pattern") from exc
            if got.returncode > 1:
                raise ToolError(f"bad pattern: {got.stderr.strip()[:200]}")
            out += got.stdout.splitlines()
            if len(out) > 200:
                break
        more = "\n[more matches left out; narrow the pattern]" if len(out) > 200 else ""
        return Result("\n".join(r[:400] for r in out[:200]) + more or "(no matches)")

    def _write(self, name: str, a: dict[str, Any]) -> Result:
        target, before, after = self.change(name, a)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = after.encode(errors="replace")
        target.write_bytes(data)
        rel = self.name(target)
        verb = "created" if before is None else "updated"
        return Result(f"{verb} {rel} ({after.count(chr(10)) + 1} lines)",
                      diff=unified(rel, before or "", after),
                      undo={"path": rel, "before": before, "after": digest(data)})

    def restore(self, edits: list[dict[str, Any]], *, apply: bool
                ) -> tuple[list[str], list[str]]:
        """Take edits back: (files to restore, files changed by something else since).

        Nothing is written while any file is in the second list.
        """
        first: dict[str, str | None] = {}
        last: dict[str, str] = {}
        for e in edits:
            first.setdefault(e["path"], e["before"])
            last[e["path"]] = e.get("after", "")
        todo: list[tuple[Path, str | None]] = []
        clash: list[str] = []
        for rel, before in first.items():
            target = self.path(rel)
            now = target.read_bytes() if target.is_file() else None
            if now == (None if before is None else before.encode()):
                continue
            if now is None or digest(now) != last[rel]:
                clash.append(rel)
            else:
                todo.append((target, before))
        if apply and not clash:
            for target, before in todo:
                if before is None:
                    target.unlink()
                else:
                    target.write_bytes(before.encode())
        return [self.name(t) for t, _ in todo], clash

    def _write_file(self, a: dict[str, Any], _: threading.Event) -> Result:
        return self._write("write_file", a)

    def _edit_file(self, a: dict[str, Any], _: threading.Event) -> Result:
        return self._write("edit_file", a)

    def _bash(self, a: dict[str, Any], cancel: threading.Event) -> Result:
        limit = min(max(a.get("timeout", self.timeout), 1), 1800)
        env = {k: v for k, v in os.environ.items() if k not in self.drop_env}
        tree = self.snapshot()
        proc = subprocess.Popen(["bash", "-c", a["command"]], cwd=self.root, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True)
        chunks: list[bytes] = []
        assert proc.stdout

        def drain() -> None:
            size = 0
            while data := proc.stdout.read1(65536):   # type: ignore[union-attr]
                if size < MAX_STORED:   # keep reading, so the command never blocks
                    chunks.append(data)
                size += len(data)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        end, why = time.monotonic() + limit, ""
        while proc.poll() is None and not why:
            if cancel.is_set():
                why = "stopped by the user"
            elif time.monotonic() > end:
                why = f"stopped after {limit} s"
            else:
                time.sleep(0.02)
        if why:
            _kill(proc)
        reader.join(1.0)   # a background child may still hold the pipe
        out = b"".join(chunks).decode(errors="replace").rstrip()
        status = why or f"exit code {proc.returncode}"
        full = f"{out}\n[{status}]".lstrip()
        after = self.snapshot() if tree is not None else None
        touched = tree_diff(tree, after) if tree is not None and after is not None else []
        return Result(clip(full), ok=proc.returncode == 0 and not why,
                      full=full if len(full) > MAX_OUTPUT else "", touched=touched[:200])


def _kill(proc: subprocess.Popen[bytes]) -> None:
    """Stop the command and everything it started."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(1.0)
        except subprocess.TimeoutExpired:
            continue

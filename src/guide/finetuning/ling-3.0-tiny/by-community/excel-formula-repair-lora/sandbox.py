"""Isolated, Linux-first HyperFormula sandbox for deterministic Excel formula evaluation."""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
from time import perf_counter

from openpyxl.formula.tokenizer import Tokenizer, TokenizerError
from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter
from openpyxl.utils.datetime import to_excel

HERE = Path(__file__).resolve().parent
MAX_ROWS, MAX_COLS, MAX_CELLS, MAX_RECTANGLE = 10000, 512, 100000, 400000
NUMERIC = re.compile(r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?\Z")
A1 = re.compile(r"[A-Za-z]{1,3}[1-9]\d{0,6}\Z")
NETWORK_FUNCS = {
    "WEBSERVICE", "HYPERLINK", "RTD", "DDE", "CALL", "REGISTER.ID", "EXEC",
    "EVALUATE", "INDIRECT", "IMAGE", "STOCKHISTORY", "PY", "SQL.REQUEST",
    "FILTERXML", "ENCODEURL",
}
VOLATILE_FUNCS = {"RAND", "RANDBETWEEN", "RANDARRAY", "TODAY", "NOW"}


class InputIssue(ValueError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class ExecutionResult:
    status: str
    value: object = None
    error_type: str | None = None
    elapsed_ms: float = 0.0
    engine_ms: float | None = None
    table_loaded: bool = False
    detail: str = ""
    unsupported: tuple = ()
    engine: str = "HyperFormula 3.5.0"

    def as_dict(self) -> dict:
        return asdict(self)


def excel_formula(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InputIssue("invalid_formula", "Empty or non-text formula")
    s = text.strip()
    return s if s.startswith("=") else "=" + s


def bounded_address(addr: str) -> tuple[int, int]:
    if not isinstance(addr, str) or not A1.fullmatch(addr):
        raise InputIssue("load_error", f"Invalid A1 address: {addr!r}")
    row, col = coordinate_to_tuple(addr.upper())
    if row > MAX_ROWS or col > MAX_COLS:
        raise InputIssue("resource_limit", f"Address exceeds grid bounds: {addr}")
    return row, col


def function_calls(text: str) -> list[str]:
    try:
        tokens = Tokenizer(excel_formula(text)).items
        return [
            t.value[:-1].upper().removeprefix("_XLFN.").removeprefix("_XLWS.")
            for t in tokens
            if t.type == "FUNC" and t.subtype == "OPEN"
        ]
    except (TokenizerError, IndexError, ValueError):
        masked = re.sub(r'"(?:[^"]|"")*"', '""', str(text))
        return [m.upper() for m in re.findall(r"(?i)\b([a-z_][a-z0-9_.]*)\s*\(", masked)]


def _parse_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in {"1", "0", "true", "false"}:
        return v.strip().lower() in {"1", "true"}
    raise InputIssue("load_error", f"Unrecognized boolean value: {v!r}")


def load_table(context: dict) -> dict[str, dict[str, list]]:
    """Normalize a FoRep/JSON table object into typed {sheet: {A1: [type, value]}} maps."""
    if not isinstance(context, dict) or not isinstance(context.get("sheets"), dict):
        raise InputIssue("load_error", "Expected a workbook dict with 'sheets'")
    sheets = context["sheets"]
    names = context.get("sheetNames", list(sheets))
    if not names or len(names) > 32 or len(names) != len(sheets) or set(names) != set(sheets):
        raise InputIssue("load_error", "Invalid sheet manifest")
    out: dict[str, dict[str, list]] = {}
    total = 0
    for name in names:
        if not isinstance(name, str) or not name or len(name) > 31 or any(c in name for c in r"[]:*?/\\"):
            raise InputIssue("load_error", "Invalid worksheet name")
        cells = sheets[name]["cells"]
        total += len(cells)
        if total > MAX_CELLS:
            raise InputIssue("resource_limit", "Too many cells")
        out[name] = {}
        high_r = high_c = 0
        for addr, cell in cells.items():
            r, c = bounded_address(addr)
            high_r, high_c = max(high_r, r), max(high_c, c)
            t, v = (cell["t"], cell.get("v"))
            if "f" in cell:
                t, v = "f", cell["f"]
            if t in ("z", "nan") or v is None:
                continue
            if t == "n":
                if str(v).lower() == "nan":
                    continue
                v = float(v)
                if not math.isfinite(v):
                    raise InputIssue("load_error", "Non-finite numeric cell")
            elif t == "d":
                dt = datetime.fromisoformat(str(v))
                if dt.tzinfo is not None:
                    dt = dt.replace(tzinfo=None)
                t, v = "n", to_excel(dt)
            elif t == "f":
                v = excel_formula(v)
            elif t == "b":
                v = _parse_bool(v)
            elif t == "e":
                s = str(v)
                if not s.startswith("#"):
                    raise InputIssue("load_error", f"Unrecognized error cell literal: {v!r}")
                t, v = "e", s
            elif t in ("s", "str", "inlineStr"):
                t, v = "s", str(v)
            else:
                raise InputIssue("unsupported_workbook", f"Unknown cell type {t}")
            out[name][addr.upper()] = [t, v]
        if high_r * high_c > MAX_RECTANGLE:
            raise InputIssue("resource_limit", "Worksheet bounding box too large")
    return out


def target_parts(target: str, names) -> tuple[str, int, int]:
    """Resolve 'A1' or 'Sheet!A1' (including quoted names) to (sheet_name, 0-based row, col)."""
    if not isinstance(target, str):
        raise InputIssue("invalid_target", "Expected A1 or Sheet!A1")
    if "!" in target:
        sheet_raw, addr = target.rsplit("!", 1)
        if sheet_raw.startswith("'") and sheet_raw.endswith("'"):
            sheet_raw = sheet_raw[1:-1].replace("''", "'")
        sheet = next((n for n in names if n.casefold() == sheet_raw.casefold()), None)
    else:
        sheet, addr = next(iter(names)), target
    if sheet is None:
        raise InputIssue("invalid_target", "Unknown target worksheet")
    r, c = bounded_address(addr.replace("$", "").upper())
    return sheet, r - 1, c - 1


def _portable_spelling(text: str) -> str:
    if "_xlfn." not in text.lower() and "_xlws." not in text.lower():
        return text
    try:
        tokens = Tokenizer(text)
        for tok in tokens.items:
            if tok.type == "FUNC" and tok.subtype == "OPEN":
                tok.value = re.sub(r"^(?:_xlfn\.|_xlws\.)+", "", tok.value, flags=re.I)
        return tokens.render()
    except (ValueError, IndexError, TokenizerError) as exc:
        raise InputIssue("unsupported", "Cannot decode OOXML function namespace") from exc


def _inspect_formula(text: str) -> set[str]:
    if len(text) > 8192:
        raise InputIssue("resource_limit", "Formula exceeds Excel length limit")
    tokens = set(function_calls(text))
    code = re.sub(r'"(?:[^"]|"")*"', '""', text)
    if any(ch in code for ch in ("[", "]", "|", "\\", "://")):
        raise InputIssue("blocked", "External, structured, or DDE reference")
    blocked = tokens & NETWORK_FUNCS
    if blocked or any(f.startswith(("CUBE", "_XLL.", "_XLUDF.")) for f in tokens):
        raise InputIssue("blocked", "External/dynamic function: " + ", ".join(sorted(blocked or tokens)))
    if tokens & VOLATILE_FUNCS:
        raise InputIssue("unsupported", "Volatile formula is ineligible for deterministic scoring")
    if re.search(r"(?i)(?:\$?[A-Z]{1,3}:\$?[A-Z]{1,3}|\$?\d+:\$?\d+)\b", code) and (
        tokens & {"ROWS", "COLUMNS", "COUNTBLANK", "ROW", "COLUMN", "SEQUENCE"}
    ):
        raise InputIssue("unsupported", "Whole-axis dimensions differ in bounded grid")
    if "FILTER" in tokens and tokens & {"IFNA", "ISNA", "ERROR.TYPE"}:
        raise InputIssue("unsupported", "Empty FILTER error differs between Excel and HyperFormula")
    return tokens


@lru_cache(maxsize=4)
def node_permission_flag(node: str) -> str:
    """Choose --permission (Node 22.13–22.x or >=23.5) vs --experimental-permission (Node 20.0–22.12 / 23.0–23.4)."""
    try:
        out = subprocess.check_output([node, "-v"], text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise InputIssue("engine_unavailable", f"Failed to probe Node.js version: {exc}") from exc
    m = re.match(r"^v?(\d+)\.(\d+)", out)
    if not m:
        raise InputIssue("engine_unavailable", f"Unrecognized Node.js version string: {out!r}")
    ver = (int(m.group(1)), int(m.group(2)))
    if ver >= (23, 5) or ((22, 13) <= ver < (23, 0)):
        return "--permission"
    if ver >= (20, 0):
        return "--experimental-permission"
    raise InputIssue("engine_unavailable", f"Node.js >= 20 is required (found {out})")


def _node_cmd() -> tuple[list[str], dict[str, str]]:
    node = shutil.which("node")
    if not node:
        raise InputIssue("engine_unavailable", "Node.js 20+ (22.13+ recommended) is required")
    worker = HERE / "hf_worker.cjs"
    candidates = [HERE, HERE / "node_modules", HERE.parent / "node_modules"]
    allow: list[str] = []
    for p in candidates:
        for variant in (p, p.resolve()):
            s = str(variant)
            if s not in allow:
                allow.append(s)
    for entry in os.environ.get("NODE_PATH", "").split(os.pathsep):
        if entry:
            s = str(Path(entry).resolve())
            if s not in allow:
                allow.append(s)
    flags = [node_permission_flag(node), *(f"--allow-fs-read={p}" for p in allow)]
    cmd = [node, *flags, "--max-old-space-size=192", str(worker)]
    keep = {"PATH", "NODE_PATH", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    return cmd, env


def _prepare_request(table_context: dict, target_cell: str, formula: str) -> bytes:
    table = load_table(table_context)
    sheet, row, col = target_parts(target_cell, table)
    table[sheet].pop(f"{get_column_letter(col + 1)}{row + 1}", None)
    cleaned = _portable_spelling(excel_formula(formula))
    cand_calls = _inspect_formula(cleaned)
    table_calls: set[str] = set()
    for cells in table.values():
        for pair in cells.values():
            if pair[0] == "f":
                pair[1] = _portable_spelling(pair[1])
                table_calls |= _inspect_formula(pair[1])
    data = json.dumps(
        dict(table=table, sheet=sheet, row=row, col=col, formula=cleaned,
             calls=sorted(cand_calls | table_calls), candidate_calls=sorted(cand_calls)),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    if len(data) > 16 * 1024 * 1024:
        raise InputIssue("resource_limit", "Evaluation payload exceeds 16 MiB")
    return data


class _DaemonWorker:
    def __init__(self, max_calls: int = 500):
        self.max_calls, self.proc, self.calls = max_calls, None, 0
        self._lock = threading.Lock()
        self._stderr: collections.deque[bytes] = collections.deque(maxlen=16)

    def _start(self) -> None:
        self.close()
        cmd, env = _node_cmd()
        self._stderr = collections.deque(maxlen=16)
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
        )
        with self._lock:
            self.proc = proc
            self.calls = 0
        threading.Thread(target=self._drain, args=(proc.stderr, self._stderr), daemon=True).start()

    @staticmethod
    def _drain(stream, buf: collections.deque[bytes]) -> None:
        try:
            while chunk := stream.read(512):
                buf.append(chunk)
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        with self._lock:
            proc = self.proc
            self.proc, self.calls = None, 0
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s:
                    try:
                        s.close()
                    except OSError:
                        pass

    def eval_bytes(self, payload: bytes, deadline: float) -> dict:
        if deadline <= perf_counter():
            raise TimeoutError("Execution deadline exceeded")
        if self.proc is None or self.proc.poll() is not None or self.calls >= self.max_calls:
            self._start()
        rem = deadline - perf_counter()
        if rem <= 0:
            raise TimeoutError("Execution deadline exceeded")
        proc, box = self.proc, []

        def _io():
            try:
                proc.stdin.write(payload + b"\n")
                proc.stdin.flush()
                box.append(("ok", proc.stdout.readline()))
            except Exception as exc:
                box.append(("err", exc))

        t = threading.Thread(target=_io, daemon=True)
        t.start()
        t.join(rem)
        if t.is_alive():
            self.close()
            t.join(timeout=0.5)
            raise TimeoutError("Execution deadline exceeded")
        if not box or box[0][0] == "err" or not box[0][1]:
            stderr = b"".join(self._stderr).decode("utf-8", "replace")[-450:]
            self.close()
            raise InputIssue("engine_unavailable" if "MODULE_NOT_FOUND" in stderr else "engine_error", stderr or "Worker exited")
        try:
            decoded = json.loads(box[0][1])
        except json.JSONDecodeError as exc:
            self.close()
            raise InputIssue("engine_error", f"Malformed worker JSON: {exc}") from exc
        self.calls += 1
        return decoded


class FormulaExecutorPool:
    """Thread-safe pool of sandboxed Node.js HyperFormula workers."""

    def __init__(self, workers: int = 4, max_calls_per_worker: int = 500):
        self._pool = [_DaemonWorker(max_calls_per_worker) for _ in range(max(1, int(workers)))]
        self._queue: queue.Queue[_DaemonWorker] = queue.Queue()
        for w in self._pool:
            self._queue.put(w)
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> FormulaExecutorPool:
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for w in self._pool:
            w.close()

    def execute(self, table_context: dict, target_cell: str, formula: str, *, timeout: float = 8.0) -> ExecutionResult:
        with self._lock:
            if self._closed:
                raise RuntimeError("FormulaExecutorPool is closed")
        start = perf_counter()
        deadline = start + timeout
        loaded = False
        try:
            payload = _prepare_request(table_context, target_cell, formula)
            loaded = True
            rem = deadline - perf_counter()
            if rem <= 0:
                raise TimeoutError("Execution deadline exceeded")
            worker = self._queue.get(timeout=rem)
            try:
                if self._closed:
                    worker.close()
                    raise RuntimeError("FormulaExecutorPool is closed")
                decoded = worker.eval_bytes(payload, deadline=deadline)
            finally:
                if self._closed:
                    worker.close()
                self._queue.put(worker)
            res = ExecutionResult(**decoded, table_loaded=True)
        except RuntimeError:
            raise
        except (TimeoutError, queue.Empty, subprocess.TimeoutExpired):
            res = ExecutionResult("timeout", table_loaded=loaded, detail="Wall-clock deadline exceeded")
        except InputIssue as exc:
            res = ExecutionResult(exc.status, table_loaded=loaded, detail=str(exc))
        except Exception as exc:
            res = ExecutionResult("engine_error" if loaded else "load_error", table_loaded=loaded, detail=str(exc))
        res.elapsed_ms = round((perf_counter() - start) * 1000, 3)
        return res


def execute_formula(table_context: dict, target_cell: str, formula: str, *, timeout: float = 8.0) -> ExecutionResult:
    with FormulaExecutorPool(workers=1) as pool:
        return pool.execute(table_context, target_cell, formula, timeout=timeout)

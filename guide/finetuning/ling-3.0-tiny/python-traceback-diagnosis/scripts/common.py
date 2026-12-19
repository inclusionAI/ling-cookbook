#!/usr/bin/env python3
"""Shared schema, prompts, JSON parser, sandbox runner, metrics, and Ling-3.0-tiny patches."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical 10 Python Exception Types & 20 Fine-Grained Root Causes
# ---------------------------------------------------------------------------

EXCEPTION_TO_ROOT_CAUSES: dict[str, tuple[str, str]] = {
    "KeyError": (
        "missing_dict_key",
        "wrong_key_name",
    ),
    "IndexError": (
        "off_by_one_index",
        "empty_sequence_access",
    ),
    "TypeError": (
        "none_type_operation",
        "incompatible_operand_types",
    ),
    "ValueError": (
        "invalid_type_conversion",
        "invalid_unpack_or_domain",
    ),
    "AttributeError": (
        "none_attribute_access",
        "wrong_attribute_name",
    ),
    "ZeroDivisionError": (
        "empty_denominator_length",
        "zero_divisor_unchecked",
    ),
    "UnboundLocalError": (
        "missing_branch_initialization",
        "local_shadowing_before_assignment",
    ),
    "NameError": (
        "typo_identifier",
        "undefined_variable_in_scope",
    ),
    "RecursionError": (
        "missing_base_case",
        "non_converging_recursive_step",
    ),
    "AssertionError": (
        "inverted_invariant_condition",
        "incorrect_boundary_assertion",
    ),
}

EXCEPTION_TYPES: tuple[str, ...] = tuple(EXCEPTION_TO_ROOT_CAUSES.keys())
ROOT_CAUSES: tuple[str, ...] = tuple(
    rc for pair in EXCEPTION_TO_ROOT_CAUSES.values() for rc in pair
)
ROOT_CAUSE_TO_EXCEPTION: dict[str, str] = {
    rc: exc
    for exc, pair in EXCEPTION_TO_ROOT_CAUSES.items()
    for rc in pair
}
REQUIRED_JSON_KEYS: tuple[str, ...] = (
    "exception_type",
    "root_cause",
    "faulty_line",
    "fixed_line",
    "explanation",
)

SYSTEM_PROMPT = """You are a precise Python traceback diagnostics and minimal-patch assistant.
Given numbered Python source code and its runtime traceback, diagnose the root cause and output a single-line fix.

Allowed exception_type -> root_cause taxonomy (choose one exact pair):
- KeyError: missing_dict_key | wrong_key_name
- IndexError: off_by_one_index | empty_sequence_access
- TypeError: none_type_operation | incompatible_operand_types
- ValueError: invalid_type_conversion | invalid_unpack_or_domain
- AttributeError: none_attribute_access | wrong_attribute_name
- ZeroDivisionError: empty_denominator_length | zero_divisor_unchecked
- UnboundLocalError: missing_branch_initialization | local_shadowing_before_assignment
- NameError: typo_identifier | undefined_variable_in_scope
- RecursionError: missing_base_case | non_converging_recursive_step
- AssertionError: inverted_invariant_condition | incorrect_boundary_assertion

Output rules:
- Output ONLY one valid JSON object with exact keys: exception_type, root_cause, faulty_line, fixed_line, explanation.
- Do NOT output markdown code fences, prose, or extra keys.
- faulty_line must be the 1-based integer line number in the numbered source code where the minimal fix applies.
- fixed_line must be the single replacement Python line preserving the original leading indentation.
- explanation must be one concise technical sentence (<= 160 characters)."""


# ---------------------------------------------------------------------------
# Prompt Formatting & Chat Template Helpers
# ---------------------------------------------------------------------------

def number_code_lines(code: str) -> str:
    """Render 1-based line numbers matching Python traceback line numbers."""
    lines = code.rstrip("\n").splitlines()
    width = max(2, len(str(len(lines))))
    return "\n".join(f"{idx:>{width}}: {line}" for idx, line in enumerate(lines, start=1))


def format_user_prompt(buggy_code: str, traceback_text: str) -> str:
    """Build deterministic user message combining numbered code and real traceback."""
    numbered = number_code_lines(buggy_code)
    tb_clean = traceback_text.strip()
    return (
        "Diagnose the Python runtime error and generate a minimal single-line fix.\n\n"
        "### Numbered Source Code\n"
        f"```python\n{numbered}\n```\n\n"
        "### Runtime Traceback\n"
        f"```text\n{tb_clean}\n```"
    )


def build_expected_json(
    exception_type: str,
    root_cause: str,
    faulty_line: int,
    fixed_line: str,
    explanation: str,
) -> dict[str, Any]:
    """Build canonical target dictionary in deterministic key order."""
    return {
        "exception_type": exception_type,
        "root_cause": root_cause,
        "faulty_line": int(faulty_line),
        "fixed_line": fixed_line,
        "explanation": explanation.strip(),
    }


def serialize_expected_json(obj: dict[str, Any]) -> str:
    """Serialize target JSON compactly with deterministic key order."""
    ordered = {k: obj[k] for k in REQUIRED_JSON_KEYS}
    return json.dumps(ordered, ensure_ascii=False)


def build_messages(
    buggy_code: str,
    traceback_text: str,
    expected: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Construct OpenAI/ChatML-style messages list for Chat JSONL."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(buggy_code, traceback_text)},
    ]
    if expected is not None:
        msgs.append({"role": "assistant", "content": serialize_expected_json(expected)})
    return msgs


def render_ling_chat_prompt(
    messages: list[dict[str, str]],
    tokenizer: Any | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render messages with Ling-3.0-tiny native <role> template (thinking disabled)."""
    if tokenizer is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    # Exact offline fallback mirroring inclusionAI/Ling-3.0-tiny chat_template.jinja
    parts: list[str] = []
    if messages and messages[0]["role"] == "system":
        sys_content = messages[0]["content"]
        if "detailed thinking on" in sys_content or "detailed thinking off" in sys_content:
            parts.append(f"<role>SYSTEM</role>{sys_content}<|role_end|>")
        else:
            parts.append(f"<role>SYSTEM</role>{sys_content}\ndetailed thinking off<|role_end|>")
        rest = messages[1:]
    else:
        parts.append("<role>SYSTEM</role>detailed thinking off<|role_end|>")
        rest = messages

    for msg in rest:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            parts.append(f"<role>HUMAN</role>{content}<|role_end|>")
        elif role == "assistant":
            parts.append(f"<role>ASSISTANT</role>\n<think></think>{content}<|role_end|>")
        elif role == "system":
            parts.append(f"<role>SYSTEM</role>{content}<|role_end|>")

    if add_generation_prompt:
        parts.append("<role>ASSISTANT</role>\n<think></think>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# JSON Extraction & Schema Validation
# ---------------------------------------------------------------------------

def extract_json_prediction(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse model output into (dict_or_none, is_strict_json).

    is_strict_json is True iff the entire stripped output is a single valid JSON object
    with no markdown fences or surrounding prose.
    """
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed, True
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            val, _ = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(val, dict):
            return val, False
    return None, False


def validate_prediction_schema(
    obj: Any,
    max_line: int | None = None,
) -> tuple[bool, list[str]]:
    """Validate that a parsed prediction dictionary adheres strictly to the 5-key schema."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return False, ["output is not a JSON object"]

    keys = set(obj.keys())
    expected_keys = set(REQUIRED_JSON_KEYS)
    missing = expected_keys - keys
    extra = keys - expected_keys
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"unexpected keys: {sorted(extra)}")

    exc = obj.get("exception_type")
    if not isinstance(exc, str) or exc not in EXCEPTION_TO_ROOT_CAUSES:
        errors.append(f"invalid exception_type: {exc!r}")

    rc = obj.get("root_cause")
    if not isinstance(rc, str) or rc not in ROOT_CAUSE_TO_EXCEPTION:
        errors.append(f"invalid root_cause: {rc!r}")
    elif isinstance(exc, str) and exc in EXCEPTION_TO_ROOT_CAUSES:
        if ROOT_CAUSE_TO_EXCEPTION[rc] != exc:
            errors.append(
                f"root_cause {rc!r} does not belong to exception_type {exc!r}"
            )

    line_no = obj.get("faulty_line")
    if not isinstance(line_no, int) or isinstance(line_no, bool) or line_no < 1:
        errors.append(f"invalid faulty_line: {line_no!r}")
    elif max_line is not None and line_no > max_line:
        errors.append(f"faulty_line {line_no} exceeds source length {max_line}")

    fixed = obj.get("fixed_line")
    if not isinstance(fixed, str) or not fixed.strip():
        errors.append("fixed_line must be a non-empty string")
    elif "\n" in fixed or "\r" in fixed:
        errors.append("fixed_line must be a single line without newlines")

    expl = obj.get("explanation")
    if not isinstance(expl, str) or not expl.strip():
        errors.append("explanation must be a non-empty string")
    elif len(expl.strip()) > 300:
        errors.append(f"explanation too long ({len(expl.strip())} > 300 chars)")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Patch Application & Isolated Subprocess Sandbox
# ---------------------------------------------------------------------------

@dataclass
class SandboxResult:
    passed: bool
    returncode: int
    exception_type: str | None
    stdout: str
    stderr: str
    traceback_text: str
    timed_out: bool = False


def normalize_traceback(stderr_text: str, tmpdir: str) -> str:
    """Strip temporary filesystem paths from Python tracebacks for reproducibility."""
    text = stderr_text.replace("\r\n", "\n").strip()
    norm_dir = tmpdir.replace("\\", "/")
    # Replace both backslash and forward-slash variants (case-insensitive on Windows)
    for prefix in {
        tmpdir + os.sep,
        tmpdir + "/",
        norm_dir + "/",
        os.path.realpath(tmpdir) + os.sep,
        os.path.realpath(tmpdir).replace("\\", "/") + "/",
    }:
        pattern = re.compile(re.escape(prefix), re.IGNORECASE)
        text = pattern.sub("", text)
    # Remove noisy caret/tilde underline decoration if overly wide? Keep authentic Python 3.12 tracebacks!
    # Normalize any accidental Windows separator inside snippet path
    text = text.replace('File "\\snippet.py"', 'File "snippet.py"')
    return text


def extract_exception_type_from_stderr(stderr_text: str) -> str | None:
    """Extract the final Python exception class name from a traceback stderr string."""
    lines = [ln.strip() for ln in stderr_text.strip().splitlines() if ln.strip()]
    for line in reversed(lines):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?::.*)?$", line)
        if m:
            return m.group(1).split(".")[-1]
    return None


def apply_single_line_patch(
    buggy_code: str,
    faulty_line: int,
    fixed_line: str,
) -> tuple[str | None, str | None]:
    """Replace 1-based line `faulty_line` in `buggy_code` with `fixed_line` and syntax-check."""
    if not isinstance(faulty_line, int) or isinstance(faulty_line, bool):
        return None, "faulty_line is not an integer"
    if not isinstance(fixed_line, str) or "\n" in fixed_line or "\r" in fixed_line:
        return None, "fixed_line must be a single-line string"
    lines = buggy_code.rstrip("\n").splitlines()
    if faulty_line < 1 or faulty_line > len(lines):
        return None, f"faulty_line {faulty_line} out of range 1..{len(lines)}"
    patched_lines = list(lines)
    patched_lines[faulty_line - 1] = fixed_line
    patched_code = "\n".join(patched_lines) + "\n"
    try:
        ast.parse(patched_code)
    except SyntaxError as exc:
        return None, f"SyntaxError after patch: {exc.msg} (line {exc.lineno})"
    return patched_code, None


def run_in_sandbox(
    source_code: str,
    harness_code: str,
    timeout_sec: float = 3.0,
    python_executable: str | None = None,
) -> SandboxResult:
    """Execute `source_code` as `snippet.py` driven by `harness_code` in an isolated subprocess."""
    py_exe = python_executable or sys.executable
    with tempfile.TemporaryDirectory(prefix="tb2fix_sbx_") as tmpdir:
        snippet_path = Path(tmpdir) / "snippet.py"
        driver_path = Path(tmpdir) / "run_test.py"
        snippet_path.write_text(source_code.rstrip("\n") + "\n", encoding="utf-8")
        # Driver inserts tmpdir at sys.path[0] so `-I` isolated mode can import `snippet` cleanly
        driver_body = (
            "import sys\n"
            f"sys.path.insert(0, {tmpdir!r})\n"
            "import snippet\n"
            "from snippet import *\n"
            + harness_code.rstrip("\n")
            + "\n"
        )
        driver_path.write_text(driver_body, encoding="utf-8")

        env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        # Preserve minimal OS variables required on Windows to launch python cleanly
        for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH"):
            if key in os.environ:
                env[key] = os.environ[key]

        try:
            proc = subprocess.run(
                [py_exe, "-I", "-S", str(driver_path)],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            tb_norm = normalize_traceback(proc.stderr, tmpdir)
            exc_type = extract_exception_type_from_stderr(tb_norm)
            return SandboxResult(
                passed=(proc.returncode == 0),
                returncode=proc.returncode,
                exception_type=exc_type,
                stdout=proc.stdout,
                stderr=proc.stderr,
                traceback_text=tb_norm,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            stderr_str = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxResult(
                passed=False,
                returncode=-1,
                exception_type="TimeoutError",
                stdout="",
                stderr=stderr_str,
                traceback_text="TimeoutError: sandbox execution exceeded time limit",
                timed_out=True,
            )


# ---------------------------------------------------------------------------
# Anonymized AST Fingerprint (Zero-Leakage Verification)
# ---------------------------------------------------------------------------

class _ASTAnonymizer(ast.NodeTransformer):
    """Strip identifier names, docstrings, and literal values to obtain pure AST structure."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="VAR", ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        return ast.copy_location(ast.arg(arg="ARG", annotation=None), node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        body = list(node.body)
        # Drop leading docstring if present
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body = body[1:]
        node.name = "FUNC"
        node.returns = None
        node.body = body
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = "ATTR"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        kind = type(node.value).__name__
        return ast.copy_location(ast.Constant(value=f"CONST_{kind}"), node)


def anonymized_ast_signature(code: str) -> str:
    """Return a canonical structural AST dump with all identifiers/constants anonymized."""
    tree = ast.parse(code)
    # Keep only function/class definitions (strip top-level metadata/helper comments/aliases)
    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    stripped = ast.Module(body=defs, type_ignores=[])
    anon = _ASTAnonymizer().visit(stripped)
    ast.fix_missing_locations(anon)
    return ast.dump(anon, include_attributes=False)


# ---------------------------------------------------------------------------
# Pure-Python Classification Metrics
# ---------------------------------------------------------------------------

def compute_macro_f1(
    y_true: list[str],
    y_pred: list[str | None],
    labels: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Compute exact Macro-F1 and per-class Precision/Recall/F1 without external deps."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return {
        "macro_f1": round(macro_f1, 4),
        "num_active_classes": len(f1_scores),
        "per_class": per_class,
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Ling-3.0-tiny GPU Helpers & Fast LM Head Patch (Lazy Torch Import)
# ---------------------------------------------------------------------------

def detect_optimal_compute_dtype(preferred: str = "auto"):
    """Select bfloat16 on Ampere/Ada+ (SM>=8.0) and float16 on Turing (Kaggle T4 SM75)."""
    import torch

    if preferred == "bf16":
        return torch.bfloat16
    if preferred == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16
        return torch.float16
    return torch.float32


def patch_ling3_fast_lm_head(model: Any) -> bool:
    """Patch BailingMoeV3ForCausalLM.forward to eliminate 157K-vocab logits VRAM spike.

    - Training (labels != None): projects `lm_head` ONLY on supervised (`shift_labels != -100`)
      tokens, preserving exact cross-entropy loss & gradients while cutting logits VRAM
      from ~3-5 GB down to <0.15 GB on Kaggle T4 (16GB).
    - Inference (`labels is None` and `not self.training`): slices `hidden_states[:, -1:, :]`
      before `lm_head`, saving >99% prefill logits VRAM for Kaggle T4 eval and 8GB local demos.
    """
    import torch.nn.functional as F
    from transformers.modeling_outputs import CausalLMOutputWithPast

    target = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        target = model.base_model.model
    if target.__class__.__name__ != "BailingMoeV3ForCausalLM":
        return False
    if getattr(target, "_fast_lm_head_patched", False):
        return True

    orig_forward = target.forward

    def _fast_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        return_dict=None,
        num_items_in_batch=None,
        **kwargs,
    ):
        if getattr(self, "num_nextn_predict_layers", 0) > 0:
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                output_router_logits=output_router_logits,
                return_dict=return_dict,
                **kwargs,
            )

        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else self.config.output_router_logits
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]
        loss = None
        logits = None

        if labels is not None:
            shift_hidden = hidden_states[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous().to(hidden_states.device)
            active_mask = shift_labels != -100
            num_active = int(active_mask.sum().item())
            if num_active > 0:
                active_hidden = shift_hidden[active_mask]
                active_labels = shift_labels[active_mask]
                active_logits = self.lm_head(active_hidden.to(self.lm_head.weight.dtype)).float()
                if num_items_in_batch is not None:
                    loss = (
                        F.cross_entropy(active_logits, active_labels, reduction="sum")
                        / num_items_in_batch
                    )
                else:
                    loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
                logits = active_logits[:1].unsqueeze(0).detach()
            else:
                dummy_logits = self.lm_head(
                    hidden_states[:, :1, :].to(self.lm_head.weight.dtype)
                ).float()
                loss = dummy_logits.sum() * 0.0
                logits = dummy_logits.detach()
        elif not self.training:
            logits_to_keep = kwargs.get("logits_to_keep", 1)
            if (
                isinstance(logits_to_keep, int)
                and logits_to_keep > 0
                and hidden_states.shape[1] > logits_to_keep
            ):
                hidden_states = hidden_states[:, -logits_to_keep:, :]
            logits = self.lm_head(hidden_states.to(self.lm_head.weight.dtype)).float()
        else:
            logits = self.lm_head(hidden_states.to(self.lm_head.weight.dtype)).float()

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    target.forward = types.MethodType(_fast_forward, target)
    target._fast_lm_head_patched = True
    return True

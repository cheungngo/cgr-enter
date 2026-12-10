"""M6/Enter-Q static AST guard forbidding silent zero-imputation, BAR_INCREMENT mutation, and untyped promotion strings.

Supports both `.py` files and `.ipynb` notebooks (stripping `%`/`!` magic lines) plus inline
allowlist comments `# enter: allow-zero-fill reason=<...>`.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

_ALLOW_RE = re.compile(r"#\s*enter:\s*allow-zero-fill\s+reason=\S+", re.IGNORECASE)
_UNTYPED_PROMO_RE = re.compile(r"\bH1\s*(?:->|→)\s*H3\b", re.IGNORECASE)


@dataclass(frozen=True)
class ASTViolation:
    line: int
    code: str
    detail: str
    cell_index: Optional[int] = None


def _is_zero_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_literal(node.operand)
    return False


def _dict_has_zero_value(node: ast.AST) -> bool:
    if isinstance(node, ast.Dict):
        return any(v is not None and _is_zero_literal(v) for v in node.values)
    return False


def _is_nan_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "nan":
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
        if node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).lower() == "nan":
            return True
    return False


def _targets_bar_increment(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id == "BAR_INCREMENT":
            return True
        if isinstance(n, ast.Attribute) and n.attr == "BAR_INCREMENT":
            return True
    return False


def _has_allow_comment(lines: List[str], lineno: int) -> bool:
    if 1 <= lineno <= len(lines):
        return bool(_ALLOW_RE.search(lines[lineno - 1]))
    return False


def lint_python_source(source: str, cell_index: Optional[int] = None) -> List[ASTViolation]:
    """Inspect Python source code for Enter-Q violations."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [
            ASTViolation(
                line=exc.lineno or 1,
                code="SYNTAX_ERROR",
                detail=f"Failed to parse Python source: {exc.msg}",
                cell_index=cell_index,
            )
        ]

    violations: List[ASTViolation] = []

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)

        # 1. BAR_INCREMENT reassignment (Assign, AugAssign, AnnAssign, setattr)
        if isinstance(node, ast.AugAssign) and _targets_bar_increment(node.target):
            violations.append(
                ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "Augmented assignment to BAR_INCREMENT is forbidden.", cell_index)
            )
        elif isinstance(node, ast.Assign):
            if any(_targets_bar_increment(t) for t in node.targets):
                is_zero = _is_zero_literal(node.value)
                if not is_zero:
                    violations.append(
                        ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "BAR_INCREMENT must remain locked at 0.", cell_index)
                    )
        elif isinstance(node, ast.AnnAssign) and _targets_bar_increment(node.target):
            if node.value is not None and not _is_zero_literal(node.value):
                violations.append(
                    ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "Annotated assignment to BAR_INCREMENT != 0 is forbidden.", cell_index)
                )

        # 2. Subscript assignment x[np.isnan(x)] = 0
        if isinstance(node, ast.Assign) and _is_zero_literal(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript):
                    for sub in ast.walk(tgt.slice):
                        if isinstance(sub, ast.Attribute) and sub.attr == "isnan":
                            if not _has_allow_comment(lines, lineno):
                                violations.append(
                                    ASTViolation(lineno, "BANNED_NAN_SUBSCRIPT_ZERO", "x[np.isnan(x)] = 0 violates bot_MISS != 0.0.", cell_index)
                                )
                            break

        # 3. Call checks
        if isinstance(node, ast.Call):
            func = node.func
            # setattr(obj, "BAR_INCREMENT", ...)
            if isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                    violations.append(
                        ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "setattr on BAR_INCREMENT is forbidden.", cell_index)
                    )

            if isinstance(func, ast.Attribute):
                attr = func.attr
                if attr in ("fillna", "fill_null"):
                    has_zero = any(_is_zero_literal(a) or _dict_has_zero_value(a) for a in node.args)
                    has_zero = has_zero or any(
                        kw.arg == "value" and (_is_zero_literal(kw.value) or _dict_has_zero_value(kw.value))
                        for kw in node.keywords
                    )
                    if has_zero and not _has_allow_comment(lines, lineno):
                        violations.append(
                            ASTViolation(lineno, "BANNED_FILLNA_ZERO", f"{attr}(0) violates bot_MISS != 0.0.", cell_index)
                        )
                elif attr == "nan_to_num":
                    if not _has_allow_comment(lines, lineno):
                        violations.append(
                            ASTViolation(lineno, "BANNED_NAN_TO_NUM", "nan_to_num silently converts NaN to 0.0.", cell_index)
                        )
                elif attr == "replace" and len(node.args) >= 2:
                    if _is_nan_expr(node.args[0]) and _is_zero_literal(node.args[1]):
                        if not _has_allow_comment(lines, lineno):
                            violations.append(
                                ASTViolation(lineno, "BANNED_REPLACE_NAN_ZERO", "replace(np.nan, 0) violates bot_MISS != 0.0.", cell_index)
                            )
                elif attr == "where" and len(node.args) >= 3:
                    cond_has_isnan = any(
                        isinstance(sub, ast.Attribute) and sub.attr == "isnan"
                        for sub in ast.walk(node.args[0])
                    )
                    if cond_has_isnan and _is_zero_literal(node.args[1]):
                        if not _has_allow_comment(lines, lineno):
                            violations.append(
                                ASTViolation(lineno, "BANNED_WHERE_NAN_ZERO", "np.where(np.isnan(x), 0, x) violates bot_MISS != 0.0.", cell_index)
                            )

        # 4. Untyped promotion string literal check (e.g. "H1 -> H3")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _UNTYPED_PROMO_RE.search(node.value):
                violations.append(
                    ASTViolation(lineno, "BANNED_UNTYPED_PROMOTION", "Untyped H1-to-H3 promotion string forbidden (BAR_INCREMENT=0).", cell_index)
                )

    violations.sort(key=lambda v: (v.cell_index or -1, v.line, v.code))
    return violations


def _strip_notebook_magics(cell_source: str) -> str:
    cleaned = []
    for line in cell_source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append(f"# magic stripped: {stripped}")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def lint_file(path: Union[str, Path]) -> List[ASTViolation]:
    """Lint a `.py` file or `.ipynb` Jupyter notebook."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".ipynb":
        try:
            nb = json.loads(text)
        except json.JSONDecodeError as exc:
            return [ASTViolation(1, "SYNTAX_ERROR", f"Invalid notebook JSON: {exc}")]
        all_viols: List[ASTViolation] = []
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = cell.get("source", "")
                if isinstance(src, list):
                    src = "".join(src)
                all_viols.extend(lint_python_source(_strip_notebook_magics(src), cell_index=idx))
        return all_viols
    return lint_python_source(text)

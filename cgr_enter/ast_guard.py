"""M6/Enter-Q static AST guard (v4.0.0) covering .py and .ipynb files (fixes §1.7).

Catches:
- BAR_INCREMENT mutation (Assign, AugAssign, AnnAssign, Attribute, setattr)
- fillna(0) / fill_null(0) / fill_nan(0) / replace(np.nan, 0) / nan_to_num (attr or bare)
- np.where with isnan/isna/isfinite masking to 0 in either branch
- x[np.isnan(x)] = 0, np.nansum, dict.get(k, 0), `x or 0` fallback
- Untyped promotion strings
- Multi-line allowlist `# enter: allow-zero-fill reason=<...>`
- Correct cell_index sort key (-1 if None else cell_index) and %% cell magic skipping.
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


def _has_allow_comment(lines: List[str], node: ast.AST) -> bool:
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start) or start
    for ln in range(max(1, start), min(len(lines), end) + 1):
        if _ALLOW_RE.search(lines[ln - 1]):
            return True
    return False


def _has_missing_predicate(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in ("isnan", "isna", "isnull", "isfinite"):
            return True
        if isinstance(sub, ast.Name) and sub.id in ("isnan", "isna", "isfinite"):
            return True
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

        # 1. BAR_INCREMENT mutation
        if isinstance(node, ast.AugAssign) and _targets_bar_increment(node.target):
            violations.append(
                ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "Augmented assignment to BAR_INCREMENT forbidden.", cell_index)
            )
        elif isinstance(node, ast.Assign):
            if any(_targets_bar_increment(t) for t in node.targets) and not _is_zero_literal(node.value):
                violations.append(
                    ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "BAR_INCREMENT must remain locked at 0.", cell_index)
                )
        elif isinstance(node, ast.AnnAssign) and _targets_bar_increment(node.target):
            if node.value is not None and not _is_zero_literal(node.value):
                violations.append(
                    ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "Annotated assignment to BAR_INCREMENT != 0 forbidden.", cell_index)
                )

        # 2. Subscript assignment x[np.isnan(x)] = 0
        if isinstance(node, ast.Assign) and _is_zero_literal(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript) and _has_missing_predicate(tgt.slice):
                    if not _has_allow_comment(lines, node):
                        violations.append(
                            ASTViolation(lineno, "BANNED_NAN_SUBSCRIPT_ZERO", "Subscript zero-fill on NaN/isna mask violates bot_MISS != 0.", cell_index)
                        )

        # 3. `x or 0` fallback
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if any(_is_zero_literal(v) for v in node.values[1:]):
                if not _has_allow_comment(lines, node):
                    violations.append(
                        ASTViolation(lineno, "BANNED_OR_ZERO_FALLBACK", "`x or 0` silently coerces falsy/missing to 0.", cell_index)
                    )

        # 4. Call checks
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id == "setattr" and len(node.args) >= 2:
                    if isinstance(node.args[1], ast.Constant) and node.args[1].value == "BAR_INCREMENT":
                        violations.append(
                            ASTViolation(lineno, "BANNED_BAR_INCREMENT_MUTATION", "setattr on BAR_INCREMENT forbidden.", cell_index)
                        )
                elif func.id == "nan_to_num" and not _has_allow_comment(lines, node):
                    violations.append(
                        ASTViolation(lineno, "BANNED_NAN_TO_NUM", "Bare nan_to_num silently converts NaN to 0.0.", cell_index)
                    )
                elif func.id == "nansum" and not _has_allow_comment(lines, node):
                    violations.append(
                        ASTViolation(lineno, "BANNED_NANSUM", "Bare nansum treats missing values as 0.", cell_index)
                    )

            if isinstance(func, ast.Attribute):
                attr = func.attr
                if attr in ("fillna", "fill_null", "fill_nan"):
                    has_zero = any(_is_zero_literal(a) or _dict_has_zero_value(a) for a in node.args)
                    has_zero = has_zero or any(
                        kw.arg == "value" and (_is_zero_literal(kw.value) or _dict_has_zero_value(kw.value))
                        for kw in node.keywords
                    )
                    if has_zero and not _has_allow_comment(lines, node):
                        violations.append(
                            ASTViolation(lineno, "BANNED_FILLNA_ZERO", f"{attr}(0) violates bot_MISS != 0.0.", cell_index)
                        )
                elif attr == "nan_to_num" and not _has_allow_comment(lines, node):
                    violations.append(
                        ASTViolation(lineno, "BANNED_NAN_TO_NUM", "nan_to_num silently converts NaN to 0.0.", cell_index)
                    )
                elif attr == "nansum" and not _has_allow_comment(lines, node):
                    violations.append(
                        ASTViolation(lineno, "BANNED_NANSUM", "np.nansum treats missing values as 0.", cell_index)
                    )
                elif attr == "get" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                    if not _has_allow_comment(lines, node):
                        violations.append(
                            ASTViolation(lineno, "BANNED_GET_DEFAULT_ZERO", ".get(k, 0) silently converts missing key to 0.", cell_index)
                        )
                elif attr == "replace" and len(node.args) >= 2:
                    if _is_nan_expr(node.args[0]) and _is_zero_literal(node.args[1]):
                        if not _has_allow_comment(lines, node):
                            violations.append(
                                ASTViolation(lineno, "BANNED_REPLACE_NAN_ZERO", "replace(np.nan, 0) violates bot_MISS != 0.0.", cell_index)
                            )
                elif attr == "where" and len(node.args) >= 3:
                    if _has_missing_predicate(node.args[0]) and (
                        _is_zero_literal(node.args[1]) or _is_zero_literal(node.args[2])
                    ):
                        if not _has_allow_comment(lines, node):
                            violations.append(
                                ASTViolation(lineno, "BANNED_WHERE_NAN_ZERO", "np.where on missingness mask fills 0.", cell_index)
                            )

        # 5. Untyped promotion string literal check
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _UNTYPED_PROMO_RE.search(node.value):
                violations.append(
                    ASTViolation(lineno, "BANNED_UNTYPED_PROMOTION", "Untyped H1-to-H3 promotion string forbidden (BAR_INCREMENT=0).", cell_index)
                )

    # Fix cell_index sort key: cell 0 must stay distinct from non-notebook None (-1)
    violations.sort(key=lambda v: (-1 if v.cell_index is None else v.cell_index, v.line, v.code))
    return violations


def _strip_notebook_magics(cell_source: str) -> str:
    raw_lines = cell_source.splitlines()
    if raw_lines and raw_lines[0].lstrip().startswith("%%"):
        # Skip non-Python cell magic body cleanly
        return f"# cell magic skipped: {raw_lines[0].lstrip()}"
    cleaned = []
    for line in raw_lines:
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
        all_viols.sort(key=lambda v: (-1 if v.cell_index is None else v.cell_index, v.line, v.code))
        return all_viols
    return lint_python_source(text)

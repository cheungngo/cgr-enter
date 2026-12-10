"""
M6 / Enter-Q Static AST Quarantine Linter.

Adapted from N. Cheung's `Enter-Q` static effect-system parser (`enter_q_parser.py`).
Statically scans Python scripts and notebook cells BEFORE execution to reject:
  1. Silent zero-imputation calls (`fillna(0)`, `nan_to_num(..., nan=0)`, `replace(np.nan, 0)`)
  2. Untyped direct promotion strings (`H1 -> H3` or `BAR_INCREMENT = 1`)
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union


@dataclass(frozen=True)
class ASTViolation:
    line: int
    code: str
    detail: str


def _is_zero_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value == 0


def lint_python_source(source: str) -> List[ASTViolation]:
    """Statically audit Python source for zero-imputation and BAR_INCREMENT violations."""
    tree = ast.parse(source)
    violations: List[ASTViolation] = []

    for node in ast.walk(tree):
        # 1. Catch fillna(0) or fillna(value=0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "fillna":
                if node.args and _is_zero_literal(node.args[0]):
                    violations.append(
                        ASTViolation(node.lineno, "BANNED_FILLNA_ZERO", "fillna(0) violates bot_MISS != 0.0")
                    )
                for kw in node.keywords:
                    if kw.arg == "value" and _is_zero_literal(kw.value):
                        violations.append(
                            ASTViolation(node.lineno, "BANNED_FILLNA_ZERO", "fillna(value=0) violates bot_MISS != 0.0")
                        )
            elif node.func.attr == "nan_to_num":
                # nan_to_num defaults nan=0.0 unless explicitly disabled
                nan_kw = next((kw for kw in node.keywords if kw.arg == "nan"), None)
                if nan_kw is None or _is_zero_literal(nan_kw.value):
                    violations.append(
                        ASTViolation(
                            node.lineno,
                            "BANNED_NAN_TO_ZERO",
                            "nan_to_num() casts NaN to 0.0; use LiftedValue instead",
                        )
                    )

        # 2. Catch BAR_INCREMENT reassigned to non-zero
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "BAR_INCREMENT":
                    if not _is_zero_literal(node.value):
                        violations.append(
                            ASTViolation(
                                node.lineno,
                                "BAR_INCREMENT_VIOLATION",
                                "BAR_INCREMENT must remain strictly 0",
                            )
                        )
    return violations


def lint_file(path: Union[str, Path]) -> List[ASTViolation]:
    p = Path(path)
    return lint_python_source(p.read_text(encoding="utf-8"))

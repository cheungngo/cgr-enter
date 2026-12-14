"""Display-layer numeric formatting and static HTML research evidence reports (v6.0.0).

All numerical kernels in ``cgr_enter`` return full IEEE-754 precision. Rounding and
scientific notation belong strictly in this presentation layer.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from cgr_enter._version import SCHEMA_VERSION, __version__
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue


def format_estimate(value: Union[float, LiftedValue, None], digits: int = 4) -> str:
    """Format a point estimate or ``LiftedValue`` for human-readable display."""
    if isinstance(value, LiftedValue):
        if value.is_missing or value.value is None:
            reasons = ",".join(sorted(r.value for r in value.reasons))
            return f"MISS({reasons})"
        value = float(value.value)
    if value is None or not math.isfinite(float(value)):
        return "MISS(non_finite)"
    return f"{float(value):.{digits}f}"


def format_probability(p: Union[float, LiftedValue, None], log_p: Optional[float] = None, digits: int = 3) -> str:
    """Format a probability / p-value using log10 scale when ordinary precision underflows."""
    if isinstance(p, LiftedValue):
        if p.is_missing or p.value is None:
            reasons = ",".join(sorted(r.value for r in p.reasons))
            return f"MISS({reasons})"
        p = float(p.value)
    if log_p is not None and math.isfinite(log_p) and (p is None or p == 0.0 or p < 1e-300):
        log10_p = float(log_p) / math.log(10.0)
        return f"10^({log10_p:.2f}) [log_p={log_p:.2f}]"
    if p is None or not math.isfinite(float(p)):
        return "MISS(non_finite)"
    pf = float(p)
    if pf == 0.0:
        return "<1e-300"
    if pf < 1e-3:
        return f"{pf:.{digits}e}"
    return f"{pf:.{digits}f}"


def format_confidence_interval(
    lo: Union[float, LiftedValue, None],
    hi: Union[float, LiftedValue, None],
    digits: int = 4,
) -> str:
    return f"[{format_estimate(lo, digits)}, {format_estimate(hi, digits)}]"


def format_effect_size(
    estimate: Union[float, LiftedValue, None],
    se: Union[float, LiftedValue, None],
    digits: int = 4,
) -> str:
    return f"{format_estimate(estimate, digits)} +/- {format_estimate(se, digits)}"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def render_evidence_report_html(
    *,
    title: str,
    study_id: str,
    summary_metrics: Mapping[str, Any],
    evidence_rows: Sequence[Mapping[str, Any]] = (),
    spatial_summary: Optional[Mapping[str, Any]] = None,
    perturbation_rows: Sequence[Mapping[str, Any]] = (),
    provenance: Optional[Mapping[str, Any]] = None,
    known_limitations: Sequence[str] = (),
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a self-contained static HTML research evidence report (Panels A-J, §61)."""
    metric_cards = "".join(
        f"<div class='card'><div class='k'>{_esc(k)}</div><div class='v'>{_esc(v)}</div></div>"
        for k, v in summary_metrics.items()
    )

    ev_rows_html = ""
    for row in evidence_rows:
        ev_rows_html += (
            "<tr>"
            f"<td>{_esc(row.get('subject', '-'))}</td>"
            f"<td>{_esc(row.get('tier', '-'))}</td>"
            f"<td>{_esc(row.get('status', '-'))}</td>"
            f"<td>{_esc(row.get('reason', '-'))}</td>"
            "</tr>"
        )
    if not ev_rows_html:
        ev_rows_html = "<tr><td colspan='4'>No evidence promotion rows supplied.</td></tr>"

    pert_rows_html = ""
    for row in perturbation_rows:
        pert_rows_html += (
            "<tr>"
            f"<td>{_esc(row.get('compound', '-'))}</td>"
            f"<td>{_esc(format_estimate(row.get('efficacy_restore_z')))}</td>"
            f"<td>{_esc(format_estimate(row.get('net_guarded_score')))}</td>"
            f"<td>{_esc(row.get('pareto_optimal', False))}</td>"
            f"<td>{_esc(row.get('analysis_scope', 'COMPUTATIONAL_SIGNATURE_SCREEN_ONLY'))}</td>"
            "</tr>"
        )
    if not pert_rows_html:
        pert_rows_html = "<tr><td colspan='5'>No perturbation screening rows supplied.</td></tr>"

    spatial_html = (
        "".join(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>" for k, v in spatial_summary.items())
        if spatial_summary
        else "<li>No spatial inference summary supplied.</li>"
    )
    prov_html = (
        "".join(f"<li><strong>{_esc(k)}:</strong> <code>{_esc(v)}</code></li>" for k, v in provenance.items())
        if provenance
        else f"<li><strong>cgr_enter_version:</strong> <code>{_esc(__version__)}</code></li>"
    )
    lim_items = list(known_limitations) or [
        "Computational screening and statistical association do not establish clinical efficacy or causal mechanism (BAR_INCREMENT = 0).",
        "All missingness is propagated explicitly (MISS != 0.0) without silent zero-fill.",
    ]
    lim_html = "".join(f"<li>{_esc(item)}</li>" for item in lim_items)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc(title)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem auto; max-width: 1080px; color: #1b2430; line-height: 1.5; }}
header {{ border-bottom: 2px solid #0f4c81; padding-bottom: 0.75rem; margin-bottom: 1.5rem; }}
h1 {{ margin: 0 0 0.25rem 0; font-size: 1.75rem; color: #0f4c81; }}
.meta {{ color: #4b5563; font-size: 0.9rem; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; margin: 1rem 0 1.5rem; }}
.card {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 0.75rem; background: #f9fafb; }}
.card .k {{ font-size: 0.78rem; text-transform: uppercase; color: #4b5563; }}
.card .v {{ font-size: 1.15rem; font-weight: 600; margin-top: 0.2rem; }}
table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 1.5rem; font-size: 0.9rem; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.45rem 0.6rem; text-align: left; }}
th {{ background: #eef2f7; }}
section {{ margin-bottom: 1.5rem; }}
.banner {{ background: #fff7ed; border-left: 4px solid #c2410c; padding: 0.75rem 1rem; margin: 1rem 0; font-size: 0.9rem; }}
</style>
</head>
<body>
<header>
  <h1>{_esc(title)}</h1>
  <div class="meta">Study ID: <strong>{_esc(study_id)}</strong> | cgr-enter v{_esc(__version__)} | Schema v{_esc(SCHEMA_VERSION)} | BAR_INCREMENT={BAR_INCREMENT}</div>
</header>
<div class="banner"><strong>Epistemic Scope Notice:</strong> Association &ne; Colocalization &ne; Causal Mechanism &ne; Clinical Efficacy. Missingness is never zero-filled (&perp;<sub>MISS</sub> &ne; 0.0).</div>
<section><h2>Executive Summary</h2><div class="grid">{metric_cards}</div></section>
<section><h2>Evidence Governance &amp; Promotion Ledger</h2>
<table><thead><tr><th>Subject</th><th>Tier</th><th>Status</th><th>Reason</th></tr></thead><tbody>{ev_rows_html}</tbody></table>
</section>
<section><h2>Spatial &amp; Clustered Inference Diagnostics</h2><ul>{spatial_html}</ul></section>
<section><h2>Computational Perturbation Screening</h2>
<table><thead><tr><th>Compound</th><th>Reversal Z</th><th>Net Guarded Score</th><th>Pareto Optimal</th><th>Scope</th></tr></thead><tbody>{pert_rows_html}</tbody></table>
</section>
<section><h2>Provenance &amp; Environment</h2><ul>{prov_html}</ul></section>
<section><h2>Known Limitations &amp; Non-Claims</h2><ul>{lim_html}</ul></section>
</body>
</html>
"""
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8")
    return doc

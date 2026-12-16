"""Section 15: ENTER Scientific Companion static HTML report generator (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
import html
from pathlib import Path
from typing import Any, Mapping, Sequence

from cgr_enter._version import SCHEMA_VERSION, __version__
from cgr_enter.lifted import BAR_INCREMENT


@dataclass(frozen=True)
class CompanionReportSections:
    """Structured sections for the ENTER Scientific Companion static HTML portal."""

    study_id: str
    title: str = "ENTER Scientific Companion"
    overview: Mapping[str, Any] | None = None
    genetic_evidence: Sequence[Mapping[str, Any]] = ()
    measurement_validity: Sequence[Mapping[str, Any]] = ()
    donor_inference: Sequence[Mapping[str, Any]] = ()
    spatial_evidence: Sequence[Mapping[str, Any]] = ()
    contradictions: Sequence[Mapping[str, Any]] = ()
    provenance: Mapping[str, Any] | None = None
    open_problems: Sequence[str] = ()


def _render_kv_table(mapping: Mapping[str, Any] | None, empty_msg: str) -> str:
    if mapping is None or len(mapping) == 0:
        return f"<p class='muted'>{html.escape(empty_msg)}</p>"
    rows: list[str] = []
    for k, v in mapping.items():
        rows.append(
            f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        )
    return "<table><tbody>" + "".join(rows) + "</tbody></table>"


def _render_records_table(records: Sequence[Mapping[str, Any]], empty_msg: str) -> str:
    if len(records) == 0:
        return f"<p class='muted'>{html.escape(empty_msg)}</p>"
    cols: list[str] = []
    seen: set[str] = set()
    for rec in records:
        for k in rec.keys():
            ks = str(k)
            if ks not in seen:
                seen.add(ks)
                cols.append(ks)
    head = "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead>"
    body_rows: list[str] = []
    for rec in records:
        cells = "".join(
            f"<td>{html.escape(str(rec[c])) if c in rec else ''}</td>"
            for c in cols
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table>{head}<tbody>{''.join(body_rows)}</tbody></table>"


def render_companion_report_html(
    sections: CompanionReportSections,
    *,
    output_path: str | Path | None = None,
) -> str:
    """Render the static HTML ENTER Scientific Companion report (Section 15).

    Includes all eight required panels:
    Overview, Genetic Evidence, Measurement Validity, Donor-Aware Inference,
    Spatial Evidence, Contradictions, Provenance, and Open Problems.
    """
    open_probs_html = (
        "<ul>"
        + "".join(f"<li>{html.escape(p)}</li>" for p in sections.open_problems)
        + "</ul>"
        if len(sections.open_problems) > 0
        else "<p class='muted'>No unresolved open problems recorded.</p>"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(sections.title)} — {html.escape(sections.study_id)}</title>
<style>
  :root {{
    --bg: #f8f9fb; --fg: #18202c; --muted: #5a6577;
    --card: #ffffff; --border: #dde3ec; --accent: #1d4ed8;
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: var(--bg); color: var(--fg); margin: 0; line-height: 1.5; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 1.25rem 2rem; }}
  header h1 {{ margin: 0; font-size: 1.4rem; }}
  header .meta {{ font-size: 0.85rem; color: #cbd5e1; margin-top: 0.25rem; }}
  nav {{ background: var(--card); border-bottom: 1px solid var(--border);
         padding: 0.6rem 2rem; display: flex; flex-wrap: wrap; gap: 1rem; }}
  nav a {{ color: var(--accent); text-decoration: none; font-weight: 600; font-size: 0.9rem; }}
  main {{ max-width: 1100px; margin: 1.5rem auto; padding: 0 1.5rem 3rem; }}
  section {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px;
             padding: 1.25rem 1.5rem; margin-bottom: 1.25rem; }}
  h2 {{ margin-top: 0; font-size: 1.15rem; border-bottom: 1px solid var(--border); padding-bottom: 0.4rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ border: 1px solid var(--border); padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .muted {{ color: var(--muted); font-style: italic; }}
  .lock-banner {{ background: #eff6ff; border-left: 4px solid var(--accent);
                  padding: 0.6rem 1rem; margin-bottom: 1.25rem; font-size: 0.88rem; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(sections.title)}</h1>
  <div class="meta">Study: {html.escape(sections.study_id)} | cgr-enter v{html.escape(__version__)} | Schema ENTER-SIS-2.0 ({html.escape(SCHEMA_VERSION)}) | BAR_INCREMENT = {BAR_INCREMENT}</div>
</header>
<nav>
  <a href="#overview">Overview</a>
  <a href="#genetic-evidence">Genetic Evidence</a>
  <a href="#measurement-validity">Measurement Validity</a>
  <a href="#donor-inference">Donor-Aware Inference</a>
  <a href="#spatial-evidence">Spatial Evidence</a>
  <a href="#contradictions">Contradictions</a>
  <a href="#provenance">Provenance</a>
  <a href="#open-problems">Open Problems</a>
</nav>
<main>
  <div class="lock-banner">
    <strong>Epistemic Governance Lock:</strong> BAR_INCREMENT = {BAR_INCREMENT}. Computational association,
    spatial proximity, and transcriptional coexpression do not automatically promote to functional mechanism or clinical efficacy.
  </div>
  <section id="overview">
    <h2>Overview</h2>
    {_render_kv_table(sections.overview, "No overview metadata provided.")}
  </section>
  <section id="genetic-evidence">
    <h2>Genetic Evidence</h2>
    {_render_records_table(sections.genetic_evidence, "No genetic evidence records provided.")}
  </section>
  <section id="measurement-validity">
    <h2>Measurement Validity</h2>
    {_render_records_table(sections.measurement_validity, "No measurement validity audits provided.")}
  </section>
  <section id="donor-inference">
    <h2>Donor-Aware Inference</h2>
    {_render_records_table(sections.donor_inference, "No donor-aware inference records provided.")}
  </section>
  <section id="spatial-evidence">
    <h2>Spatial Evidence</h2>
    {_render_records_table(sections.spatial_evidence, "No spatial evidence records provided.")}
  </section>
  <section id="contradictions">
    <h2>Contradictions</h2>
    {_render_records_table(sections.contradictions, "No cross-modal contradictions detected.")}
  </section>
  <section id="provenance">
    <h2>Provenance</h2>
    {_render_kv_table(sections.provenance, "No provenance metadata provided.")}
  </section>
  <section id="open-problems">
    <h2>Open Problems</h2>
    {open_probs_html}
  </section>
</main>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc

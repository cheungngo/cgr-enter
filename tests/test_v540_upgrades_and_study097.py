"""Unit tests for cgr-enter v5.4.0 upgrades, live stack scoring, and Study 097 preset."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

import cgr_enter
from cgr_enter.colab_compat import bootstrap_colab_study
from cgr_enter.perturbation import score_cgr_v2_live_stacks
from cgr_enter.presets.study_097 import STUDY_097_LOCI, STUDY_097_METABOLIC_SAFE_STACK
from cgr_enter.spatial import pivot_visium_spatiallibd_donor_contrast


def test_version_540() -> None:
    assert cgr_enter.__version__ == "8.0.0"


def test_score_cgr_v2_live_stacks_composite_provenance() -> None:
    res = score_cgr_v2_live_stacks(
        pillar_aliases={"Memantine": ["memantine"], "Sulforaphane": ["sulforaphane"]},
        cns_records=[{"pert_name": "memantine", "cell_line": "NPC", "score": -3.8}],
        hepatic_records=[{"pert_name": "memantine", "cell_line": "HEPG2", "score": -1.1}],
        stack_definitions={"CGR_v2_MetabolicSafe_Stack": ["Memantine", "Sulforaphane"]},
        benchmark_profiles={"Memantine": (-2.0, -0.5), "Sulforaphane": (-3.0, -1.5), "CGR_v2_MetabolicSafe_Stack": (-4.0, -1.6)},
    )
    by_ag = {r["agent"]: r for r in res["agents"]}
    assert by_ag["Memantine"]["provenance"] == "LIVE_SIGCOM_L1000"
    assert by_ag["Sulforaphane"]["provenance"] == "BENCHMARK_FALLBACK"
    st = res["stacks"][0]
    assert st["provenance"] == "LIVE_SIGCOM_COMPOSITE(1/2)"
    assert math.isclose(st["cns_efficacy_z"], -3.8)


def test_visium_pivot_and_bootstrap_colab_study(tmp_path: Path) -> None:
    rows = [
        {"BrNum": "Br1", "spatialLIBD": "Layer2", "score": 2.4},
        {"BrNum": "Br1", "spatialLIBD": "Layer5", "score": 0.4},
    ]
    piv = pivot_visium_spatiallibd_donor_contrast(rows)
    assert piv["n_donors"] == 1
    assert np.allclose(piv["delta_lam"], [2.0])

    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "cache.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    boot = bootstrap_colab_study(study_id="097_SCZ_epi", drive_root=tmp_path)
    assert boot["bar_increment"] == 0
    assert boot["n_discovered_files"] == 1
    assert len(STUDY_097_LOCI) == 6
    assert "CGR_v2_MetabolicSafe_Stack" in STUDY_097_METABOLIC_SAFE_STACK

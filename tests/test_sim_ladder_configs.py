"""Every plant-ladder config loads under the current schema: ``config/sim_ladder`` (iiwa) and the COMAU rungs in
the private assets submodule (``assets/robots/comau_nj110/ladder``, ``assets/robots/comau_n220/ladder``)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elastic_sim.dataset_config import load_config  # noqa: E402

PUBLIC = sorted((ROOT / "config" / "sim_ladder").glob("*.yaml"))
NJ110 = sorted((ROOT / "assets" / "robots" / "comau_nj110" / "ladder").glob("nj110_*.yaml"))
N220 = sorted((ROOT / "assets" / "robots" / "comau_n220" / "ladder").glob("n220_*.yaml"))
LADDER = PUBLIC + NJ110 + N220


def test_the_ladder_is_there():
    assert len(PUBLIC) == 13
    assert len(NJ110) == 21
    assert len(N220) == 3


def test_no_comau_rung_in_this_repository():
    # COMAU-derived numbers: they live in the private assets repository only
    assert [p.stem[:5] for p in PUBLIC] == ["iiwa_"] * len(PUBLIC)


@pytest.mark.parametrize("path", LADDER, ids=lambda p: p.stem)
def test_rung_loads(path, monkeypatch):
    monkeypatch.delenv("ELASTIC_SIM_ASSET_DIRS", raising=False)
    config = load_config(path)
    if path.stem.startswith(("nj110_", "n220_")) or path.stem == "iiwa_R7":
        assert config.controller.allow_feedforward

from __future__ import annotations

from pathlib import Path

import pytest

from data_roots import DATA

#: The cycle these tests read, fixed: they check its records (line numbers, the 2603 cycle stamp, the KRDU R05LY
#: chart of that cycle), not the cycle in force (`data_roots.CIFP_ROOT`).
CIFP_ROOT = DATA / "CIFP" / "CIFP_260319"

from airport_data.faa_fix_lookup import (
    decode_cifp_coordinate,
    faacifp_path,
    lookup_local_cifp_fix,
)




def test_decode_cifp_coordinate() -> None:
    assert decode_cifp_coordinate("N36030596") == pytest.approx(36.0516556)
    assert decode_cifp_coordinate("W078500425") == pytest.approx(-78.8345139)


def test_lookup_local_cifp_fix_resolves_duham() -> None:
    result = lookup_local_cifp_fix("DUHAM", faacifp_path(CIFP_ROOT))

    assert result is not None
    assert result.ident == "DUHAM"
    assert result.lat == pytest.approx(36.0516556)
    assert result.lon == pytest.approx(-78.8345139)
    assert result.source == "local-cifp"


def test_lookup_local_cifp_fix_resolves_kasle() -> None:
    result = lookup_local_cifp_fix("KASLE", faacifp_path(CIFP_ROOT))

    assert result is not None
    assert result.ident == "KASLE"
    assert result.lat == pytest.approx(35.905925)
    assert result.lon == pytest.approx(-78.8204556)

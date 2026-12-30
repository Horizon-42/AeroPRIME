"""A held-out airport's committed deal of its days into parts (`data_pipe/scenes/held_out_split.py`, outline D158)."""

from __future__ import annotations

import pytest

from scenes.held_out_split import HALF_YEARS, HeldOutSplit, deal_held_out, half_year, pinned_held_out_split


def test_the_deal_gives_each_part_a_share_of_each_half_year_and_refuses_an_unknown_day():
    days = [f"2026-08-{d:02d}" for d in range(1, 10)] + [f"2027-01-{d:02d}" for d in range(1, 7)]
    deal = deal_held_out("KHLD", days, 1337, 3)
    assert [len(d) for d in deal.parts.values()] == [5, 5, 5] and deal.listed == frozenset(days)
    for part in deal.parts.values():
        assert sorted(half_year(d) for d in part) == sorted([HALF_YEARS[0]] * 3 + [HALF_YEARS[1]] * 2)
    assert deal == deal_held_out("KHLD", reversed(days), 1337, 3) != deal_held_out("KHLD", days, 7, 3)
    assert HeldOutSplit.from_dict(deal.to_dict()) == deal
    with pytest.raises(KeyError, match="2026-08-10 is not in KHLD's held-out split"):
        deal.part_of("2026-08-10")
    other = deal.to_dict()
    other["parts"]["part_1"], other["parts"]["part_2"] = other["parts"]["part_2"], other["parts"]["part_1"]
    with pytest.raises(ValueError, match="not what its day list and seed deal"):
        HeldOutSplit.from_dict(other)


def test_kaus_s_committed_deal_is_what_its_days_and_seed_deal():
    deal = pinned_held_out_split("KAUS")
    assert {name: len(days) for name, days in deal.parts.items()} == {"part_1": 33, "part_2": 32, "part_3": 32}

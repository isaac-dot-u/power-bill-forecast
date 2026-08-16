import numpy as np
import pytest

from src.optimiser.schedule_optimiser import Appliance, find_cheapest_window, recommend_schedule


def test_finds_the_actual_cheapest_window():
    prices = np.array([10, 10, 1, 1, 10, 10, 10, 10.0])
    appliance = Appliance("Test", duration_minutes=60, earliest_slot=0, latest_slot=7)  # 2 slots
    rec = find_cheapest_window(prices, appliance)
    assert rec.start_slot == 2
    assert rec.end_slot == 3


def test_respects_earliest_and_latest_bounds():
    prices = np.array([1, 1, 1, 1, 10, 10, 10, 10.0])  # cheapest is at the start
    appliance = Appliance("Test", duration_minutes=60, earliest_slot=4, latest_slot=7)
    rec = find_cheapest_window(prices, appliance)
    assert rec.start_slot >= 4  # must ignore the cheap-but-disallowed early slots


def test_raises_when_no_window_fits():
    prices = np.array([1.0, 2.0, 3.0])
    appliance = Appliance("Test", duration_minutes=120, earliest_slot=0, latest_slot=1)  # 4 slots needed, only 2 allowed
    with pytest.raises(ValueError):
        find_cheapest_window(prices, appliance)


def test_multi_appliance_schedule_does_not_overlap():
    prices = np.full(48, 10.0)
    prices[10:14] = 1.0  # one clearly cheap window
    dishwasher = Appliance("Dishwasher", duration_minutes=60, latest_slot=47)  # 2 slots
    ev = Appliance("EV", duration_minutes=90, latest_slot=47)  # 3 slots

    schedule = recommend_schedule(prices, [dishwasher, ev])
    ranges = [set(range(r.start_slot, r.end_slot + 1)) for r in schedule]
    assert ranges[0].isdisjoint(ranges[1]), "Appliances must not be scheduled on overlapping slots"

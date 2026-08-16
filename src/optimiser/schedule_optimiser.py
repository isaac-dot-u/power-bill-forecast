"""
Turns a 48-slot price forecast into concrete "run it now/then" recommendations.

This is the layer that converts a forecasting model into an actual decision —
the part that's easy to skip in a portfolio project but is exactly what a
hirer wants to see: can you go from "here's my MAE" to "here's what I'd
actually do with this"?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLOT_MINUTES = 30


@dataclass
class Appliance:
    name: str
    duration_minutes: int
    earliest_slot: int = 0   # inclusive, 0 = start of forecast window
    latest_slot: int = 47    # inclusive, last slot the appliance may still be running in

    @property
    def duration_slots(self) -> int:
        return max(1, round(self.duration_minutes / SLOT_MINUTES))


@dataclass
class ScheduleRecommendation:
    appliance: str
    start_slot: int
    end_slot: int
    avg_price_p_per_kwh: float
    estimated_cost_p: float  # assumes 1 kWh average draw; scale externally for real appliance wattage


def find_cheapest_window(prices: np.ndarray, appliance: Appliance) -> ScheduleRecommendation:
    """Sliding-window search for the cheapest contiguous run of slots long
    enough to cover the appliance's duration, within its allowed time range."""
    n = appliance.duration_slots
    window_start_range = range(appliance.earliest_slot, appliance.latest_slot - n + 2)
    if not window_start_range:
        raise ValueError(f"No valid window fits '{appliance.name}' in the allowed range.")

    best_start, best_cost = None, np.inf
    for start in window_start_range:
        window = prices[start:start + n]
        cost = window.sum()
        if cost < best_cost:
            best_cost, best_start = cost, start

    avg_price = best_cost / n
    return ScheduleRecommendation(
        appliance=appliance.name,
        start_slot=best_start,
        end_slot=best_start + n - 1,
        avg_price_p_per_kwh=round(float(avg_price), 3),
        estimated_cost_p=round(float(best_cost) * (SLOT_MINUTES / 60), 3),  # p/kWh * hours -> pence for 1kWh load
    )


def recommend_schedule(prices: np.ndarray, appliances: list[Appliance]) -> list[ScheduleRecommendation]:
    """Greedy scheduler: place the most price-sensitive (longest / most
    constrained) appliances first, then progressively block out used slots so
    two appliances don't get told to run simultaneously if that's undesired.
    For independent appliances (e.g. dishwasher + EV charger on separate
    circuits) you can just call find_cheapest_window per appliance instead.
    """
    remaining = prices.copy()
    recs = []
    # Longest-duration-first tends to minimize total cost in greedy scheduling.
    for appliance in sorted(appliances, key=lambda a: -a.duration_slots):
        rec = find_cheapest_window(remaining, appliance)
        recs.append(rec)
        remaining[rec.start_slot:rec.end_slot + 1] = np.inf  # block this window out for the next appliance
    return sorted(recs, key=lambda r: r.start_slot)


def slot_to_clock(slot: int) -> str:
    hours, minutes = divmod(slot * SLOT_MINUTES, 60)
    return f"{hours:02d}:{minutes:02d}"

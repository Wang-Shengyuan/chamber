"""Mind2Act PR1 virtual circuit (Tier 2): the rheostat's resistance from its carriage.

The resistance between the left terminal and the wiper grows linearly along the guide
bar (100.0 ohm per metre: 0-40 ohm over 0.4 m). Only Chamber's `HookWorldView` is used.
"""

OHM_PER_M = 100.0
TARGET_OHM = 28.5
TOLERANCE_OHM = 0.15


def _measure(sim):
    carriage = sim.state.joint("carriage")
    ohm = 0.0 if carriage is None else round(OHM_PER_M * carriage, 4)
    sim.set_metric("resistance_ohm", ohm)
    sim.set_flag("resistance_in_range", abs(ohm - TARGET_OHM) <= TOLERANCE_OHM)


def on_reset(sim):
    _measure(sim)


def on_step(sim):
    _measure(sim)

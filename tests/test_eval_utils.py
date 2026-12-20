"""DTS error grid zones from the published boundaries."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils import dts_zones  # noqa: E402


def test_dts_zones_at_known_points():
    ref = [100, 100, 50, 50, 50, 50, 50, 300, 300]
    pred = [100, 600, 59, 61, 87, 125, 180, 200, 40]
    assert list(dts_zones(ref, pred)) == list('AEABCDEBE')


def test_dts_zones_on_a_boundary_stay_in_the_inner_zone():
    # At ref = 50 the upper A/B boundary is pred = 60: points on the line are A.
    assert list(dts_zones([50, 50], [60, 60.01])) == ['A', 'B']


def test_dts_zones_get_worse_away_from_the_diagonal():
    ref = np.full(200, 150.0)
    order = 'ABCDE'
    for pred in (np.linspace(150, 600, 200), np.linspace(150, 0, 200)):
        zones = [order.index(z) for z in dts_zones(ref, pred)]
        assert zones[0] == 0
        assert all(b >= a for a, b in zip(zones, zones[1:]))

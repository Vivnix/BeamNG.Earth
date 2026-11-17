"""plbuildings: Poland's building style (PL-1): on where the borders say "PL", off by BNE_PL_BUILDINGS=off, without
border data or outside Poland, and everywhere else the plans are exactly what they were."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import buildings as bld  # noqa: E402
import plbuildings as pl  # noqa: E402

WARSAW, ANIN, WAWER = (52.23, 21.01), (52.233, 21.173), (52.24, 21.18)
SLUBICE, FRANKFURT = (52.348, 14.553), (52.342, 14.545)
BERLIN, PRAGUE, VILNIUS, MUNICH = (52.52, 13.405), (50.08, 14.43), (54.69, 25.28), (48.14, 11.58)


class Borders:
    """countrybounds.bundled() stand-in: the Oder (lon 14.55 at this latitude) and Poland's box."""
    asked = 0

    def at(self, lat, lon):
        Borders.asked += 1
        if 14.55 <= lon <= 24.2 and 49.0 <= lat <= 54.8:
            return "PL"
        if 5.9 <= lon < 14.55 and 47.3 <= lat <= 55.0:
            return "DE"
        return "CZ" if lat < 51 else "LT" if lon > 24.2 else None


class Absent:
    def at(self, lat, lon):
        return None


def borders(idx=None):
    return mock.patch("countrybounds.bundled", return_value=idx or Borders())


def slots(spec):
    return [repr(getattr(spec, k)) for k in spec.__slots__]


class GateTest(unittest.TestCase):
    def test_poland_only(self):
        with borders():
            for p in (WARSAW, ANIN, WAWER, SLUBICE):
                self.assertTrue(pl.active(*p), p)
            for p in (FRANKFURT, BERLIN, PRAGUE, VILNIUS, MUNICH, (39.29, -76.61)):
                self.assertFalse(pl.active(*p), p)

    def test_switch_off(self):
        with borders(), mock.patch.object(pl, "ON", False):
            self.assertFalse(pl.active(*WARSAW))
            self.assertEqual(bld.region_style(*WARSAW).name, "europe_north")

    def test_env_switch(self):
        import importlib
        import os
        try:
            for val, on in (("off", False), ("0", False), ("on", True), ("", True)):
                with mock.patch.dict(os.environ, {"BNE_PL_BUILDINGS": val}):
                    self.assertEqual(importlib.reload(pl).ON, on, val)
            with mock.patch.dict(os.environ):
                os.environ.pop("BNE_PL_BUILDINGS", None)
                self.assertTrue(importlib.reload(pl).ON, "on by default")
        finally:
            importlib.reload(pl)

    def test_no_border_data_is_inactive(self):
        with borders(Absent()):
            self.assertFalse(pl.active(*WARSAW))
            self.assertEqual(bld.region_style(*WARSAW).name, "europe_north")
        with mock.patch("countrybounds.bundled", side_effect=OSError("gone")):
            self.assertFalse(pl.active(*WARSAW))

    def test_outside_the_box_asks_nothing(self):
        with borders():
            Borders.asked = 0
            for p in (BERLIN[:1] + (3.0,), (40.0, 21.0), VILNIUS, (None, 21.0), (52.0, None)):
                self.assertFalse(pl.active(*p))
            self.assertEqual(Borders.asked, 0)


class KeyTest(unittest.TestCase):
    """The cache keys of buildings drawn in Poland name the border data (a tile built without it is built again)."""

    def frame(self, p):
        import geodesy
        return geodesy.EnuFrame(*p)

    def test_away_from_poland_nothing_added(self):
        box = (-600.0, -600.0, 600.0, 600.0)
        with borders():
            for p in (BERLIN, VILNIUS, MUNICH, (39.29, -76.61)):     # (Prague is inside BOX: keyed, as near Germany)
                self.assertEqual(pl.cache_parts(self.frame(p), box), (), p)

    def test_switch_off_nothing_added(self):
        with borders(), mock.patch.object(pl, "ON", False):
            self.assertEqual(pl.cache_parts(self.frame(WARSAW), (-600.0, -600.0, 600.0, 600.0)), ())

    def test_absent_differs_from_present(self):
        box = (-600.0, -600.0, 600.0, 600.0)
        sigs = {}
        for name, idx in (("present", Borders()), ("absent", __import__("countrybounds").Absent())):
            with borders(idx), mock.patch("countrybounds.signature", return_value="sig"):
                sigs[name] = pl.cache_parts(self.frame(WARSAW), box)
        self.assertEqual(sigs["present"], ("sig",))
        self.assertEqual(sigs["absent"], ("sig:absent",))
        with borders(), mock.patch("countrybounds.signature", return_value="sig"):
            self.assertEqual(pl.cache_parts(self.frame(WARSAW), box), sigs["present"])

    def test_block_worker_keys(self):
        import blockworker
        box = (-600.0, -600.0, 600.0, 600.0)
        with borders():
            self.assertEqual(blockworker._pl_key(self.frame(BERLIN), box), ())
            self.assertEqual(len(blockworker._pl_key(self.frame(WARSAW), box)), 1)


class StyleTest(unittest.TestCase):
    def test_region_style(self):
        with borders():
            for p in (WARSAW, ANIN, WAWER, SLUBICE):
                self.assertEqual(bld.region_style(*p).name, "pl", p)
            self.assertEqual(bld.region_style(*FRANKFURT).name, "europe_north")
            self.assertEqual(bld.region_style(*BERLIN).name, "europe_north")
            self.assertEqual(bld.region_style(*PRAGUE).name, "europe_north")
            self.assertEqual(bld.region_style(*VILNIUS).name, "europe_north")
            self.assertEqual(bld.region_style(None, None).name, "us_east")

    def test_values(self):
        s = bld.STYLES["pl"]
        self.assertAlmostEqual(s.brick, 0.12)
        self.assertEqual(s.pitch, 38.0)
        self.assertAlmostEqual(s.hipped, 0.45)
        self.assertAlmostEqual(s.flat, 0.1)
        self.assertAlmostEqual(s.attached, 0.6)
        self.assertEqual((s.barn_red, s.porch, s.stone, s.wood), (0.0, 0.0, 0.0, False))
        mats = {m for m, _ in s.roofs}
        self.assertTrue(mats <= {bld.ROOF_TILES, bld.ROOF_SLATE, bld.ROOF_METAL}, "no fish scale, no dark courses")
        for m, tints in s.roofs:
            for t in tints:
                self.assertIn(f"{m}|{t}", bld.LOOKS)
        for t in bld.REGION_FACADE_TINTS["pl"]:
            self.assertIn(t, bld.LOOKS)
        self.assertEqual(bld.FLOOR_M, 3.0)

    def test_gas_stations_keep_the_europe_set(self):
        import gasstations
        with borders():
            self.assertEqual(gasstations.style_of(*WARSAW), "europe")


class PlanTest(unittest.TestCase):
    def plans(self, p, n=120):
        rng = np.random.default_rng(7)
        out = []
        for i in range(n):
            w, l = rng.uniform(7, 11), rng.uniform(9, 14)
            ring = np.array([[0, 0], [w, 0], [w, l], [0, l]], float) + rng.uniform(-900, 900, 2)
            out.append(slots(bld.plan(ring, {"class": "house", "seed_id": i}, lat=p[0], lon=p[1])))
        return out

    def test_other_countries_unchanged(self):
        for p in (FRANKFURT, BERLIN, PRAGUE, VILNIUS, MUNICH, (39.29, -76.61)):
            with borders(), mock.patch.object(pl, "ON", True):
                on = self.plans(p)
            with borders(), mock.patch.object(pl, "ON", False):
                off = self.plans(p)
            self.assertEqual(on, off, p)

    def test_poland_changes(self):
        with borders():
            on = self.plans(WARSAW)
        with borders(), mock.patch.object(pl, "ON", False):
            off = self.plans(WARSAW)
        self.assertNotEqual(on, off)
        with borders():
            roofs = {r[bld.Spec.__slots__.index("roof_mat")] for r in self.plans(ANIN, 300)}
        self.assertFalse(any("slate_round" in r or "slate_dark" in r for r in roofs), roofs)


if __name__ == "__main__":
    unittest.main()

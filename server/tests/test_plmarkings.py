"""Poland's junction paint from the map's nodes (plmarkings.py; Dz.U. 2019 poz. 2311, załącznik nr 2): P-12, P-13, P-14
and P-10, and the AI as before."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import furniture  # noqa: E402
import plmarkings  # noqa: E402
import roads  # noqa: E402
import roundabouts  # noqa: E402
import secrossings  # noqa: E402

NONE = np.zeros((0, 2))         # the map's traffic signals: none mapped


def road(fid, cls, pts, width):
    return fid, roads.Spec(width, "paved", True, cls, False), np.c_[np.array(pts, np.float64), np.zeros(len(pts))], 0.0


# a T: the tertiary through road (8 m) along x, the residential side road (6 m) north from (0, 0); traffic coming in
# on the side road heads south and keeps to its west half (x < 0); the through road's edge at y = 4.0
TEE = [road("w", "tertiary", ((-100.0, 0.0), (0.0, 0.0)), 8.0), road("e", "tertiary", ((0.0, 0.0), (100.0, 0.0)), 8.0),
       road("n", "residential", ((0.0, 0.0), (0.0, 100.0)), 6.0)]


def nodes(priority=(), crossings=(), stop_lines=()):
    return {"crossings": list(crossings), "stop_lines": np.array(stop_lines, np.float64).reshape(-1, 2),
            "priority": np.array(priority, np.float64).reshape(-1, 3)}


def paint(found, signals=NONE, rs=TEE):
    return plmarkings.paint(rs, found, signals)


class WantedTest(unittest.TestCase):
    def test_poland_reads_the_maps_nodes(self):
        self.assertTrue(secrossings.wanted("PL"))
        self.assertTrue(secrossings.wanted("pl"))


class P12Test(unittest.TestCase):
    """P-12 at a mapped stop sign (B-20): solid, 0.50 m wide, on the edge of the priority road (4.2.3)."""
    def test_solid_half_metre_on_the_priority_roads_edge(self):
        walks, marks, _, cuts = paint(nodes([(0.5, 10.0, 1.0)]))
        self.assertEqual(marks, [])
        (line,) = walks
        self.assertIs(line["stop"], True)
        self.assertEqual(line["w"], 0.50)
        self.assertAlmostEqual(line["a"][1], 4.25, msg="its near side on the edge (y = 4.0)")
        self.assertAlmostEqual(line["b"][1], 4.25)
        self.assertTrue(line["a"][0] < 0 and line["b"][0] < 0, "across the lane coming in")
        self.assertAlmostEqual(abs(line["a"][0] - line["b"][0]), 2.5)
        self.assertEqual(list(cuts), ["n"])
        self.assertAlmostEqual(cuts["n"][0][2], 4.25, msg="the road's lines end at it")

    def test_two_metres_before_a_crossing(self):
        walks, _, _, cuts = paint(nodes([(0.5, 20.0, 1.0)], [(0.0, 8.0, secrossings.M15)]))
        line = next(w for w in walks if w.get("stop"))
        self.assertAlmostEqual(line["a"][1], 12.0, msg="P-10 to y = 10.0, 2.0 m on (4.1)")
        self.assertAlmostEqual(cuts["n"][0][2], 12.0)

    def test_the_maps_own_stop_line(self):
        walks, _, _, _ = paint(nodes([(0.5, 10.0, 1.0)], stop_lines=[(-1.5, 9.0)]))
        self.assertAlmostEqual(walks[0]["a"][1], 9.0)


class P13Test(unittest.TestCase):
    """P-13 at a mapped give-way sign (A-7) and a roundabout's entries: triangles on a 0.50 m base, 0.70 m high,
    0.25 m apart, pointing at the drivers, on the edge of the priority road (4.2.4)."""
    def test_triangles(self):
        walks, teeth, _, cuts = paint(nodes([(0.5, 10.0, 0.0)]))
        self.assertEqual(walks, [], "no stop line")
        self.assertEqual(len(teeth), 3, "2.5 m of lane: three teeth at 0.75 m")
        for t in teeth:
            self.assertEqual(t.shape, (3, 3))
            self.assertAlmostEqual(t[0, 1], 4.0, msg="the base on the edge")
            self.assertAlmostEqual(t[1, 1], 4.0)
            self.assertAlmostEqual(abs(t[0, 0] - t[1, 0]), 0.50, msg="0.50 m base")
            self.assertAlmostEqual(t[2, 1] - t[0, 1], 0.70, msg="0.70 m high, the apex toward the driver")
        mids = sorted(float(t[:2, 0].mean()) for t in teeth)
        np.testing.assert_allclose(np.diff(mids), 0.75, err_msg="0.25 m between the bases")
        self.assertTrue((np.concatenate(teeth)[:, 0] < 0).all(), "across the lane coming in")
        self.assertAlmostEqual(cuts["n"][0][2], 4.7, msg="the road's lines end at the tips")

    def test_two_metres_before_a_crossing(self):
        _, teeth, _, _ = paint(nodes([(0.5, 20.0, 0.0)], [(0.0, 8.0, secrossings.M15)]))
        self.assertAlmostEqual(float(np.concatenate(teeth)[:, 1].min()), 12.0)

    def test_every_roundabout_entry(self):
        from test_roundabouts import ring_with_entries
        rs = ring_with_entries()
        _, teeth, _, cuts = paint(nodes(), rs=rs)
        self.assertEqual(set(cuts), {"e0", "e1", "e2"}, "the entries, not the ring")
        self.assertTrue(teeth and all(t.shape == (3, 3) for t in teeth))
        self.assertTrue(all(abs(np.linalg.norm(t[0, :2] - t[1, :2]) - 0.50) < 1e-6 for t in teeth))

    def test_roundabout_entries_without_the_maps_nodes(self):
        from test_roundabouts import ring_with_entries
        teeth, cuts = roundabouts.entry_marks(ring_with_entries(), None, "PL", None, [])
        self.assertTrue(teeth and all(np.asarray(t).shape == (3, 3) for t in teeth), "P-13, not dashes")
        self.assertEqual(set(cuts), {"e0", "e1", "e2"})


class P14Test(unittest.TestCase):
    """P-14 at mapped signals: rectangles 0.75 m along the line, 0.50 m deep, 0.25 m apart, on each arm coming in
    (4.2.5), at least 2.0 m before a crossing (7.6.2.4)."""
    def test_rectangles_on_every_arm(self):
        walks, rects, _, cuts = paint(nodes([(0.5, 10.0, 1.0)]), signals=np.array([[0.0, 0.0]]))
        self.assertEqual(walks, [], "P-14, not P-12, at signals")
        self.assertEqual(set(cuts), {"w", "e", "n"})
        self.assertEqual(len(rects), 3 + 3 + 2)
        side = [q for q in rects if q[:, 1].min() > 4.0]       # (the side road's)
        self.assertEqual(len(side), 2)
        for q in side:
            self.assertEqual(q.shape, (4, 3))
            self.assertAlmostEqual(float(np.ptp(q[:, 0])), 0.75, msg="0.75 m along the line")
            self.assertAlmostEqual(float(np.ptp(q[:, 1])), 0.50, msg="0.50 m deep")
            self.assertAlmostEqual(float(q[:, 1].mean()), 5.0, msg="stop_lines' spot, 1.0 m from the edge")
        xs = sorted((float(q[:, 0].min()), float(q[:, 0].max())) for q in side)
        self.assertAlmostEqual(xs[1][0] - xs[0][1], 0.25, msg="0.25 m apart")

    def test_two_metres_before_any_crossing(self):
        _, rects, _, cuts = paint(nodes([], [(0.3, 15.0, secrossings.M15)]), signals=np.array([[0.0, 0.0]]))
        side = [q for q in rects if q[:, 1].min() > 4.0]
        self.assertAlmostEqual(float(np.concatenate(side)[:, 1].mean()), 19.0, msg="P-10 to y = 17.0, 2.0 m on")
        self.assertAlmostEqual(cuts["n"][0][2], 19.0)


class NothingMappedTest(unittest.TestCase):
    def test_an_equal_junction_has_no_line(self):
        self.assertEqual(paint(nodes()), ([], [], {}, {}))

    def test_guessed_signals_have_no_paint(self):
        big = [road("w", "primary", ((-100.0, 0.0), (0.0, 0.0)), 8.0), road("e", "primary", ((0.0, 0.0), (100.0, 0.0)), 8.0),
               road("n", "secondary", ((0.0, 0.0), (0.0, 100.0)), 6.0)]
        self.assertEqual(paint(nodes([(0.5, 10.0, 1.0)]), signals=None, rs=big)[:2], ([], []))

    def test_a_sign_far_up_the_road_is_not_this_junctions(self):
        self.assertEqual(paint(nodes([(0.5, 60.0, 1.0)]))[:2], ([], []))


class P10Test(unittest.TestCase):
    """P-10: stripes 0.50 m wide and 0.50 m apart (the zebra texture's repeat), 4.0 m long (the crossing's width,
    4.2.1), kerb to kerb."""
    def test_four_metres_of_half_metre_stripes(self):
        walks, marks, ramps, _ = paint(nodes([], [(50.0, 1.0, secrossings.M15)]))
        (cw,) = walks
        self.assertEqual(cw["w"], plmarkings.P10_L)
        self.assertEqual(cw["w"], 4.0)
        np.testing.assert_allclose(cw["a"], [50.0, 4.0, 0.0])
        np.testing.assert_allclose(cw["b"], [50.0, -4.0, 0.0])
        self.assertEqual(secrossings.M15_LOOK["tl"], 4.0, "four 0.50 m stripes and gaps to the texture's 4.0 m")
        self.assertEqual(set(ramps), {("e", 1), ("e", -1)}, "the lowered kerbs")
        self.assertEqual(marks, [])

    def bare_on(self, cls, bare):
        rs = [road("s", cls, ((0.0, 0.0), (100.0, 0.0)), 6.0)]
        found = nodes([], [(50.0, 1.0, secrossings.M15)])
        found["bare"] = [(50.0, 1.0)] if bare else []
        return plmarkings.paint(rs, found, NONE)

    def test_bare_crossing_on_service_road_is_not_painted(self):
        walks, _, ramps, _ = self.bare_on("service", True)
        self.assertEqual([w for w in walks if w.get("paint", True)], [])
        self.assertEqual(set(ramps), {("s", 1), ("s", -1)}, "the lowered kerbs stay")

    def test_bare_crossing_on_residential_is_painted(self):
        walks, _, _, _ = self.bare_on("residential", True)
        self.assertEqual(len(walks), 1)

    def test_tagged_zebra_on_service_road_is_painted(self):
        walks, _, _, _ = self.bare_on("service", False)
        self.assertEqual(len(walks), 1)

    def test_sweden_keeps_its_own(self):
        walks, _, _ = secrossings.place(TEE, nodes([], [(50.0, 1.0, secrossings.M15)]))
        self.assertEqual(walks[0]["w"], 3.0)


class TileTest(unittest.TestCase):
    """Through build_tile in Poland: the map's paint, the guesses gone."""
    def tile(self, found, signals=NONE):
        import test_roads as tr
        feats = tr.features([[(-300, 2), (100, 2)], [(100, 2), (600, 2)], [(100, 2), (100, 300)]],
                            ["tertiary", "tertiary", "tertiary"])            # (split at the junction, as Overture's)
        urban = lambda la, lo: np.ones(np.shape(la), bool)      # noqa: E731
        return roads.build_tile(tr.FRAME, 0, 0, [feats], lambda a, b: np.zeros(np.shape(a)),
                                urban, walks=[], country="PL", mph=False, signals=signals, nodes=found)

    def test_no_paint_the_map_does_not_have(self):
        ch = self.tile(nodes())
        self.assertFalse([c for c in ch if c["m"] == "crossing_white"])
        self.assertFalse([c for c in ch if c["m"] == "line_white" and c.get("w") in (0.45, 0.50)])
        self.assertFalse([c for c in ch if c.get("poly") and c["m"] == "line_white" and len(c["poly"]) in (3, 4)])

    def test_p10_and_p12_and_the_lines_end_at_them(self):
        # (the map's stop line 18 m up the side road: its centre line, which starts 6 m up, ends there)
        ch = self.tile(nodes([(100.5, 30.0, 1.0)], [(60.0, 2.0, secrossings.M15)], [(98.0, 20.0)]))
        zebra = [c for c in ch if c["m"] == "crossing_white"]
        self.assertEqual(len(zebra), 1)
        self.assertEqual((zebra[0]["tl"], zebra[0]["w"]), (4.0, 4.0))
        stop = [c for c in ch if c.get("n") and c["m"] == "line_white" and c.get("w") == 0.5]
        self.assertEqual(len(stop), 1)
        y = float(np.mean(np.array(stop[0]["n"])[:, 1]))
        self.assertAlmostEqual(y, 20.0, 1)
        lines = [c for c in ch if c.get("n") and c["m"] == "line_white" and c.get("w", 0) < 0.3]
        side = 0
        for c in lines:
            p = np.array(c["n"])
            if abs(p[:, 0] - 100.0).max() < 5.0 and np.ptp(p[:, 1]) > np.ptp(p[:, 0]):     # (the side road's own lines)
                side += 1
                self.assertGreaterEqual(p[:, 1].min(), y - 0.01, c)
            xs = p[:, 0]
            if abs(p[:, 1] - 2.0).max() < 5.0 and np.ptp(p[:, 0]) > np.ptp(p[:, 1]):      # (the through road's)
                self.assertTrue(xs.max() <= 58.1 or xs.min() >= 61.9, c)
        self.assertTrue(side)

    def test_p13_and_p14_are_polygons(self):
        tri = [c for c in self.tile(nodes([(100.5, 30.0, 0.0)])) if c.get("poly") and c["m"] == "line_white"]
        self.assertTrue(tri and all(len(c["poly"]) == 3 for c in tri))
        rect = [c for c in self.tile(nodes(), signals=np.array([[100.0, 2.0]])) if c.get("poly") and c["m"] == "line_white"]
        self.assertTrue(rect and all(len(c["poly"]) == 4 for c in rect))

    def test_no_nodes_keeps_the_guess(self):
        for c in self.tile(None):
            if c["m"] == "crossing_white":
                self.assertEqual(c["tl"], 4.8)


class AiTest(unittest.TestCase):
    """The AI as before in Poland: the map's signs read now change its junctions nowhere (navgraph, junction_controls)."""
    def test_junction_controls_ignore_the_signs(self):
        arms = [(fid, spec, (pts[1, :2] - pts[0, :2]) / np.linalg.norm(pts[1, :2] - pts[0, :2]) if fid != "w"
                 else np.array([-1.0, 0.0]), np.zeros(3), fid != "w", 100.0) for fid, spec, pts, _ in TEE]
        rows = np.array([[0.5, 10.0, 0.0], [10.0, 0.5, 1.0]])
        for signals in (NONE, np.array([[0.0, 0.0]]), None):
            want = furniture.junction_controls(arms, None, signals=signals, country="PL")
            got = furniture.junction_controls(arms, None, signals=signals, country="PL", priority=rows)
            self.assertEqual([(a[0], w) for a, w in got], [(a[0], w) for a, w in want])

    def test_the_road_graph_is_the_same(self):
        import navgraph
        import test_navgraph as tn
        import test_roads as tr
        lines, classes, con = tn.junction({"w": "tertiary", "e": "tertiary", "n": "residential", "s": "residential"})
        rows = np.array([[0.5, 10.0, 1.0], [-0.5, -10.0, 0.0], [10.0, 0.5, 0.0]])
        for signals in (NONE, None):
            g = []
            for priority in (None, rows):
                f = tr.features(lines, classes)
                f.rules["connectors"] = tr.rules(list(con))
                g.append(navgraph.build(tr.FRAME, [f], tr.flat, (0.0, 0.0), tn.town, signals=signals, country="PL",
                                        priority=priority))
            self.assertEqual(g[0], g[1])


if __name__ == "__main__":
    unittest.main()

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
        self.assertAlmostEqual(line["a"][1] - line["w"] / 2, 12.0, msg="P-10 to y = 10.0, its near side 2.0 m on (4.1)")
        self.assertAlmostEqual(cuts["n"][0][2], 12.25)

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
        self.assertAlmostEqual(float(np.concatenate(side)[:, 1].min()), 19.0, msg="P-10 to y = 17.0, 2.0 m on")
        self.assertAlmostEqual(cuts["n"][0][2], 19.25)


def one_way(fid, cls, pts, width):
    """A one-way road, its traffic along pts."""
    return fid, roads.Spec(width, "paved", True, cls, True, dir=1), \
        np.c_[np.array(pts, np.float64), np.zeros(len(pts))], 0.0


def cut_at(cuts, fid, at):
    """The m along of fid's line cut at the junction point at, None if none."""
    got = [c[2] for c in cuts.get(fid, []) if np.hypot(*(np.asarray(c[0][:2]) - at)) < 1e-6]
    return got[0] if got else None


class RoundaboutEntryTest(unittest.TestCase):
    """A roundabout's entry with a crossing has P-14 at least 2.0 m before it and no P-13 (4.2.5, 7.6.2; P-13 is
    optional, 4.2.4: Rondo Tkaczy Kobyłeckich Pasów Kontuszowych, Kobyłka); one with none P-13 on the ring's edge.
    ring_with_entries: the ring 11.7 m round the origin, 6.3 m wide, the entries 9.0 m wide, e0 east along y = 0; the
    junction's half width 4.5 m, so the ring's edge on e0 at x = 16.2."""
    def rs(self):
        from test_roundabouts import ring_with_entries
        return ring_with_entries()

    def test_p14_before_the_entrys_crossing(self):
        walks, marks, _, cuts = paint(nodes([], [(22.2, 0.0, secrossings.M15)]), rs=self.rs())   # (P-10, x 20.2-24.2)
        e0 = [m for m in marks if m[:, 0].min() > 16.0 and abs(m[:, 1]).max() < 5.0]
        self.assertTrue(e0 and all(m.shape == (4, 3) for m in e0), "P-14's rectangles, no triangles")
        self.assertAlmostEqual(float(np.concatenate(e0)[:, 0].min()), 26.2, msg="2.0 m before the zebra's far side")
        self.assertAlmostEqual(cut_at(cuts, "e0", (11.7, 0.0)), 14.75, msg="(m from the junction)")
        self.assertTrue(all(m.shape == (3, 3) for m in marks if m[:, 0].max() < 16.0), "the others: P-13")
        self.assertEqual(set(cuts), {"e0", "e1", "e2"})

    def test_a_crossing_further_up_is_not_the_entrys(self):
        far = 16.2 + plmarkings.ENTRY_CROSSING_M + 2.0 + 1.0       # (its near side 1 m past the reach)
        _, marks, _, cuts = paint(nodes([], [(far, 0.0, secrossings.M15)]), rs=self.rs())
        e0 = [m for m in marks if m[:, 0].min() > 15.0 and abs(m[:, 1]).max() < 5.0]
        self.assertTrue(e0 and all(m.shape == (3, 3) for m in e0))
        self.assertAlmostEqual(float(np.concatenate(e0)[:, 0].min()), 16.2, msg="P-13 on the ring's edge")

    def test_p14_only_before_the_entrys_own_crossings(self):
        # (a second crossing 25 m further up does not take the line with it)
        _, marks, _, cuts = paint(nodes([], [(22.2, 0.0, secrossings.M15), (50.0, 0.0, secrossings.M15)]), rs=self.rs())
        self.assertAlmostEqual(cut_at(cuts, "e0", (11.7, 0.0)), 14.75, msg="(m from the junction)")

    def test_without_the_maps_nodes_the_same(self):
        cw = [{"a": np.array([22.2, 4.5, 0.0]), "b": np.array([22.2, -4.5, 0.0]), "w": 4.0}]
        marks, cuts = roundabouts.entry_marks(self.rs(), None, "PL", None, cw)
        e0 = [np.asarray(m) for m in marks if np.asarray(m)[:, 0].min() > 16.0 and abs(np.asarray(m)[:, 1]).max() < 5]
        self.assertTrue(e0 and all(m.shape == (4, 3) for m in e0))
        self.assertAlmostEqual(float(np.concatenate(e0)[:, 0].min()), 26.2)
        self.assertEqual(set(cuts), {"e0", "e1", "e2"})


# Mokotowska, Warsaw: a one-way residential street (5 m) coming south to (0, 0), where it runs on into a 22.7 m wide
# link of Al. Armii Ludowej (a road end of two, no junction); its stop sign 9 m before that
STREET = [one_way("m", "residential", ((0.0, 100.0), (0.0, 0.0)), 5.0),
          one_way("k", "secondary", ((0.0, 0.0), (-22.7, -5.0)), 22.7)]
# the same street running on into a street of its own width
RUN_ON = [STREET[0], one_way("k", "residential", ((0.0, 0.0), (-22.7, -5.0)), 5.0)]


class SignNodeTest(unittest.TestCase):
    """A stop or give-way sign no junction of three arms has: its P-12 / P-13 where it stands (4.2.3, 4.2.4), not
    inside a wider road's end."""
    def test_p12_at_the_stop_sign(self):
        walks, marks, _, cuts = paint(nodes([(0.3, 9.0, 1.0)]), rs=RUN_ON)
        (line,) = walks
        self.assertIs(line["stop"], True)
        self.assertAlmostEqual(line["a"][1], 9.0, msg="on the sign's node")
        self.assertAlmostEqual(abs(line["a"][0] - line["b"][0]), 4.4, msg="across the one-way's lanes")
        self.assertEqual(marks, [])
        self.assertEqual(list(cuts), ["m"])
        self.assertAlmostEqual(cuts["m"][0][2], 9.0)

    def test_p12_before_the_wider_roads_end(self):
        # (Mokotowska: its sign 9 m from the node, inside the 22.7 m link's round end; the P-12 lay on the link)
        walks, _, _, cuts = paint(nodes([(0.3, 9.0, 1.0)]), rs=STREET)
        (line,) = walks
        self.assertAlmostEqual(line["a"][1] - line["w"] / 2, 22.7 / 2, msg="its near side on the link's edge")
        self.assertAlmostEqual(line["a"][1], line["b"][1], msg="across the street")
        self.assertAlmostEqual(abs(line["a"][0] - line["b"][0]), 4.4, msg="across the one-way's lanes")
        self.assertAlmostEqual(cuts["m"][0][2], 22.7 / 2 + plmarkings.P12_EDGE_M)

    def test_a_sign_further_up_stays_where_it_stands(self):
        walks, _, _, _ = paint(nodes([(0.3, 15.0, 1.0)]), rs=STREET)
        (line,) = walks
        self.assertAlmostEqual(line["a"][1], 15.0)

    def test_moved_back_clear_of_a_crossing(self):
        walks, _, _, _ = paint(nodes([(0.3, 9.0, 1.0)], [(0.0, 10.0, secrossings.M15)]), rs=STREET)   # (P-10: 8-12)
        line = next(w for w in walks if w.get("stop"))
        self.assertAlmostEqual(line["a"][1] - line["w"] / 2, 14.0, msg="2.0 m past the zebra (4.1)")

    def test_off_the_wider_road_then_clear_of_a_crossing(self):
        walks, _, _, _ = paint(nodes([(0.3, 9.0, 1.0)], [(0.0, 13.0, secrossings.M15)]), rs=STREET)  # (P-10: 11-15)
        line = next(w for w in walks if w.get("stop"))
        self.assertAlmostEqual(line["a"][1] - line["w"] / 2, 17.0, msg="2.0 m past the zebra (4.1)")

    def test_p13_at_the_give_way_sign(self):
        walks, teeth, _, cuts = paint(nodes([(0.3, 9.0, 0.0)]), rs=RUN_ON)
        self.assertEqual(walks, [])
        self.assertTrue(teeth and all(t.shape == (3, 3) for t in teeth))
        self.assertAlmostEqual(float(np.concatenate(teeth)[:, 1].min()), 9.0, msg="the bases on the node")
        self.assertAlmostEqual(cuts["m"][0][2], 9.0 + plmarkings.P13_H)

    def test_p13_before_the_wider_roads_end(self):
        _, teeth, _, _ = paint(nodes([(0.3, 9.0, 0.0)]), rs=STREET)
        self.assertAlmostEqual(float(np.concatenate(teeth)[:, 1].min()), 22.7 / 2, msg="the bases on the link's edge")

    def test_a_junctions_sign_is_not_taken_twice(self):
        # (the side road of TEE split 20 m up: its stop sign 10 m up is the T's, not the road end's at y = 20)
        rs = TEE[:2] + [road("n1", "residential", ((0.0, 0.0), (0.0, 20.0)), 6.0),
                        road("n2", "residential", ((0.0, 20.0), (0.0, 100.0)), 6.0)]
        walks, _, _, _ = paint(nodes([(0.5, 10.0, 1.0)]), rs=rs)
        (line,) = walks
        self.assertAlmostEqual(line["a"][1], 4.25, msg="on the T's edge")

    def test_a_sign_on_the_way_out_is_not_this_ends(self):
        rs = [one_way("m", "residential", ((0.0, 0.0), (0.0, 100.0)), 5.0),
              one_way("k", "secondary", ((-22.7, -5.0), (0.0, 0.0)), 22.7)]
        self.assertEqual(paint(nodes([(0.3, 9.0, 1.0)]), rs=rs)[:2], ([], []))


class SignalArmTest(unittest.TestCase):
    """P-14 on the arms a mapped signal stands for, at a junction where ways in meet."""
    def test_only_the_arm_with_its_signal(self):
        _, rects, _, cuts = paint(nodes(), signals=np.array([[-1.5, 20.0]]))    # (on the side road, 16 m up)
        self.assertEqual(set(cuts), {"n"})
        self.assertEqual(len(rects), 2)

    def test_a_signal_at_the_stop_line_past_the_crossings(self):
        # (Al. Jana Pawła II x Grzybowska: the signals 31 m from the junction's node, past zebras 20 m out)
        crossing = [(0.3, 19.0, secrossings.M15)]                                   # (P-10: y 17-21)
        _, _, _, cuts = paint(nodes([], crossing), signals=np.array([[-1.5, 45.0]]))
        self.assertAlmostEqual(cut_at(cuts, "n", (0.0, 0.0)), 23.25, msg="P-14 2.0 m before the zebra")
        self.assertEqual(paint(nodes(), signals=np.array([[-1.5, 45.0]]))[3], {}, "with no crossing: too far up")

    def test_a_fork_has_none(self):
        # (Al. Armii Ludowej's link: one way in, two out, the signals at the next junction)
        fork = [one_way("i", "secondary", ((40.0, 0.0), (0.0, 0.0)), 10.0),
                one_way("o1", "secondary", ((0.0, 0.0), (-40.0, 10.0)), 8.0),
                one_way("o2", "secondary", ((0.0, 0.0), (-40.0, -10.0)), 8.0)]
        for at in ((0.0, 0.0), (-32.0, 8.0)):
            self.assertEqual(paint(nodes(), signals=np.array([at]), rs=fork)[1], [], at)
        # (a signal on the way in itself, before a signalled zebra at the fork, keeps its line)
        _, rects, _, cuts = paint(nodes(), signals=np.array([[15.0, 0.0]]), rs=fork)
        self.assertEqual(set(cuts), {"i"})

    def test_a_merge_has_none_from_its_node(self):
        merge = [one_way("i1", "secondary", ((40.0, 10.0), (0.0, 0.0)), 8.0),
                 one_way("i2", "secondary", ((40.0, -10.0), (0.0, 0.0)), 8.0),
                 one_way("o", "secondary", ((0.0, 0.0), (-40.0, 0.0)), 10.0)]
        self.assertEqual(paint(nodes(), signals=np.array([[0.0, 0.0]]), rs=merge)[1], [])

    def test_the_next_junctions_signal_on_a_two_way_link(self):
        # (two Ts 20 m apart on a two-way road: a signal 3 m before the east one is that one's)
        rs = [road("w", "tertiary", ((-100.0, 0.0), (0.0, 0.0)), 8.0), road("l", "tertiary", ((0.0, 0.0), (20.0, 0.0)), 8.0),
              road("e", "tertiary", ((20.0, 0.0), (120.0, 0.0)), 8.0), road("n", "tertiary", ((0.0, 0.0), (0.0, 100.0)), 8.0),
              road("s", "tertiary", ((20.0, 0.0), (20.0, -100.0)), 8.0)]
        _, _, _, cuts = paint(nodes(), signals=np.array([[17.0, 0.0]]), rs=rs)
        self.assertIsNone(cut_at(cuts, "l", (0.0, 0.0)), "none on the link at the west T")
        self.assertIsNotNone(cut_at(cuts, "e", (20.0, 0.0)), "the east T's, at its node")
        self.assertIsNone(cut_at(cuts, "l", (20.0, 0.0)), "(a short link: only a signal on itself)")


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


M15, M16 = secrossings.M15, secrossings.M16


def cycle(crossings, bikes=(), bike_only=()):
    found = nodes([], crossings)
    found.update(bikes=list(bikes), bike_only=list(bike_only))
    return found


def bands(walks):
    """(zebras, P-11's unpainted bands) as [(x from, x to)] along the road e of TEE (along x, its kerbs at y = +-4)."""
    def span(cw):
        x = float(cw["a"][0])
        return round(x - cw["w"] / 2, 6), round(x + cw["w"] / 2, 6)
    return ([span(cw) for cw in walks if cw.get("paint", True) and not cw.get("stop")],
            [span(cw) for cw in walks if cw.get("paint", True) is False])


def rows(marks):
    """The x of the rows of squares (their middles), each row's squares from kerb to kerb."""
    return sorted({round(float(q[:, 0].mean()), 6) for q in marks})


class P11Test(unittest.TestCase):
    """P-11, the cycle crossing (4.2.2, rys. 4.2.2.1): two rows of 0.50 m squares 0.50 m apart, their outer edges 3.0 m
    apart (two-way), at least 0.5 m from the P-10 beside it; how Poland maps it (Marszałkowska x Świętokrzyska,
    Warsaw: a bicycle=yes node with no crossing:markings on the cycleway beside the pedestrian crossing's node; it was
    a second zebra on every arm)."""
    def test_bicycle_node_beside_a_pedestrian_one_is_p11_not_a_second_zebra(self):
        walks, marks, ramps, _ = paint(cycle([(50.0, 1.0, M15), (56.0, 1.0, M15)], bikes=[(56.0, 1.0)]))
        zebras, cyc = bands(walks)
        self.assertEqual(zebras, [(48.0, 52.0)], "one P-10, on the pedestrian crossing's node")
        self.assertEqual(rows(marks), [54.75, 57.25], "P-11 on its node, rows' outer edges 3.0 m apart")
        self.assertEqual(cyc, [(52.0, 57.5)], "the road's lines stop at P-11 and not between it and P-10")
        for q in marks:
            self.assertAlmostEqual(float(np.ptp(q[:, 0])), 0.5)
            self.assertAlmostEqual(float(np.ptp(q[:, 1])), 0.5)
        ys = sorted(float(q[:, 1].mean()) for q in marks if abs(q[:, 0].mean() - 54.75) < 0.01)
        self.assertEqual(len(ys), 8, "kerb to kerb, 0.50 m apart")
        np.testing.assert_allclose(np.diff(ys), 1.0)
        self.assertLessEqual(4.0 - (ys[-1] + 0.25), 0.5, "the first square at most 0.5 m from the kerb (rys. 4.2.2.1)")
        self.assertEqual(len(ramps[("e", 1)]), 2, "each its lowered kerbs")

    def test_pair_closer_than_one_crossing_keeps_both_half_a_metre_apart(self):
        # (3.7 m apart, as Marszałkowska's service road: within ONE_CROSSING_M, the cycle crossing was dropped)
        walks, marks, _, _ = paint(cycle([(50.0, 1.0, M15), (53.7, 1.0, M15)], bikes=[(53.7, 1.0)]))
        zebras, cyc = bands(walks)
        self.assertEqual(zebras, [(48.0, 52.0)])
        self.assertEqual(rows(marks), [52.75, 55.25], "moved off its node: 0.5 m from P-10 (4.2.2)")
        self.assertEqual(cyc, [(52.0, 55.5)])

    def test_dots_beside_a_zebra_the_same(self):
        walks, marks, _, _ = paint(cycle([(56.0, 1.0, M16), (50.0, 1.0, M15)]))
        self.assertEqual(bands(walks), ([(48.0, 52.0)], [(52.0, 57.5)]))
        self.assertEqual(rows(marks), [54.75, 57.25])

    def test_on_the_far_side_too(self):
        walks, marks, _, _ = paint(cycle([(44.0, 1.0, M15), (50.0, 1.0, M15)], bikes=[(44.0, 1.0)]))
        self.assertEqual(bands(walks), ([(48.0, 52.0)], [(42.5, 48.0)]))
        self.assertEqual(rows(marks), [42.75, 45.25])

    def test_bicycle_node_alone_is_as_its_tags_say(self):
        walks, marks, _, _ = paint(cycle([(56.0, 1.0, M15)], bikes=[(56.0, 1.0)]))
        self.assertEqual(bands(walks), ([(54.0, 58.0)], []), "a shared crossing, maybe: its zebra")
        self.assertEqual(marks, [])

    def test_foot_no_is_p11_alone(self):
        walks, marks, _, _ = paint(cycle([(56.0, 1.0, M15)], bikes=[(56.0, 1.0)], bike_only=[(56.0, 1.0)]))
        self.assertEqual(bands(walks), ([], [(54.5, 57.5)]))
        self.assertEqual(rows(marks), [54.75, 57.25])

    def test_two_bicycle_nodes_are_not_each_others_pedestrians(self):
        walks, _, _, _ = paint(cycle([(50.0, 1.0, M15), (60.0, 1.0, M15)], bikes=[(50.0, 1.0), (60.0, 1.0)]))
        self.assertEqual(len(bands(walks)[0]), 2)

    def test_zebra_and_dots_on_one_node_are_joined(self):
        # rys. 4.2.2.3 (Dz.U. 2026 poz. 132): P-10's stripes are P-11's inner line; its one row 3.0 m from their far
        # edge 0.5 m into the zebra
        walks, marks, _, _ = paint(cycle([(50.0, 1.0, M15 | M16)]))
        zebras, cyc = bands(walks)
        self.assertEqual(zebras, [(46.75, 50.75)])
        self.assertEqual(cyc, [(50.75, 53.25)])
        self.assertEqual(rows(marks), [53.0])
        self.assertAlmostEqual(53.25 - (50.75 - 0.5), plmarkings.P11_L)

    def test_p14_two_metres_before_the_outer_band(self):
        found = cycle([(0.3, 8.0, M15), (0.3, 14.0, M15)], bikes=[(0.3, 14.0)])
        walks, rects, _, cuts = paint(found, signals=np.array([[0.0, 0.0]]))
        side = [q for q in rects if q[:, 1].min() > 4.0 and np.ptp(q[:, 0]) > 0.6]      # (not P-11's squares)
        self.assertEqual(len(side), 2)
        self.assertAlmostEqual(float(np.concatenate(side)[:, 1].min()), 17.5, msg="P-11 to y = 15.5, 2.0 m on (4.2.2)")
        self.assertAlmostEqual(cuts["n"][0][2], 17.75)

    def test_sweden_reads_the_nodes_as_before(self):
        found = cycle([(50.0, 1.0, M15), (56.0, 1.0, M15)], bikes=[(56.0, 1.0)])
        walks, squares, _ = secrossings.place(TEE, found)
        self.assertEqual([cw["w"] for cw in walks], [3.0, 3.0])
        self.assertEqual(squares, [])

    def test_the_tags_poland_maps(self):
        bike = secrossings.bike_crossing
        self.assertTrue(bike({"highway": "crossing", "bicycle": "yes", "crossing": "traffic_signals"}))
        self.assertTrue(bike({"bicycle": "designated", "crossing": "uncontrolled", "crossing:markings": "yes"}))
        self.assertFalse(bike({"bicycle": "yes", "crossing:markings": "dots"}), "dots: M16 already")
        self.assertFalse(bike({"bicycle": "yes", "crossing:markings": "zebra"}), "a zebra said")
        self.assertFalse(bike({"bicycle": "yes", "crossing": "unmarked"}))
        self.assertFalse(bike({"crossing": "traffic_signals", "crossing_ref": "zebra"}))
        import test_secrossings as ts
        got = secrossings.nodes(ts.Frame(), [ts.Infra([
            ("crossing", (1.0, 2.0), {"crossing": "traffic_signals", "crossing_ref": "zebra"}),
            ("crossing", (1.5, 2.0), {"bicycle": "yes", "crossing": "traffic_signals"}),
            ("crossing", (3.0, 2.0), {"bicycle": "yes", "foot": "no", "crossing": "traffic_signals"}),
            ("crossing", (4.0, 2.0), {"bicycle": "yes", "crossing": "traffic_signals", "crossing:markings": "dots"})])])
        self.assertEqual(got["bikes"], [(15.0, 20.0), (30.0, 20.0)])
        self.assertEqual(got["bike_only"], [(30.0, 20.0)])

    def test_through_the_tile(self):
        found = cycle([(60.0, 2.0, M15), (66.0, 2.0, M15)], bikes=[(66.0, 2.0)])
        ch = TileTest.tile(None, found)
        self.assertEqual(len([c for c in ch if c["m"] == "crossing_white"]), 1, "one zebra, not two")
        sq = [c for c in ch if c.get("poly") and c["m"] == "line_white" and len(c["poly"]) == 4]
        xs = sorted({round(float(np.mean(np.array(c["poly"])[:, 0])), 2) for c in sq})
        self.assertEqual(xs, [64.75, 67.25], "P-11's two rows, kerb to kerb")
        self.assertEqual(len(sq) % 2, 0)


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

"""Poland's junction paint as the map has it (roads.build_tile, country PL), by the regulation on road markings
(Rozporządzenie w sprawie szczegółowych warunków technicznych dla znaków i sygnałów drogowych ..., Dz.U. 2019 poz. 2311,
załącznik nr 2; the points below are its).

junctions.find draws a crosswalk on every arm with two corners and a 0.45 m stop line 1 m behind it, as West Coast
USA's streets look. A Polish junction has a transverse line only where a sign or signals stand, and none at an equal
junction (the right-hand rule): each arm coming in gets

- P-14, the conditional stop line, at traffic signals (4.2.5): on an arm where a mapped signal stands for it
  (_signal_on: at the junction's node, or on the way in up to furniture.SIGNAL_NEAR_M past the line, OSM's node at
  the stop line; at a fork or a merge of one-ways only the one on the way in: _conflicting). This is the paint's own
  reading: the AI's signal heads (furniture.junction_controls) are as before, and at guessed signals there is no
  paint;
- P-12, the stop line, where the map has a stop sign (B-20) on the arm (4.2.3; furniture._mapped_priority's reach,
  each sign the arm's whose line it is nearest: _signs);
- P-13, the give-way line, where it has a give-way sign (A-7) on the arm (4.2.4);
- on a roundabout's entry P-14 before its crossing when it has one (4.2.5, 7.6.2: recommended before a crossing on a
  subordinate inlet; ring_entries), else P-13 (4.2.4);
- nothing else.

P-12 and P-13 stand on the edge of the priority road (4.2.3, 4.2.4), P-14 at stop_lines' spot (1.0 m from the
crossing road's edge; the regulation gives none). All three go past a crossing on the arm with no room for a car
before it, or at signals past any, at least 2.0 m from it (4.1: transverse marks at least 2.0 m apart; 7.6.2.4: P-14
at least 2.0 m before P-10), and the road's lines end at them. The map's own stop lines (road_marking=stop_line) win
for P-12 and P-14, as in Sweden. A stop or give-way sign on a road coming in to a road end that is no junction of
three (a street running on into a link, a level crossing) has its P-12 / P-13 where the sign stands, but no nearer
the road end than a wider road's edge there, at least 2.0 m clear of crossings (_sign_nodes; 4.2.3, 7.6.2.2).

The crossings are the map's crossing nodes (secrossings.place, Sweden's reading of their tags: a crossing with no word
on its paint is painted, and a signal's crossing too, as in Poland), P-10 a zebra of 0.50 m stripes 0.50 m apart
(secrossings.M15_LOOK), 4.0 m along the road (4.2.1: 4.0 m by default, at least 2.5 m in towns), kerb to kerb (4.2.1
wants the outer stripes at most 0.5 m from the edges: the texture's repeat from the kerb, its 0.50 m gaps no wider).
P-11, the cycle crossing (4.2.2, rys. 4.2.2.1), is two rows of 0.50 m squares 0.50 m apart (place's), their outer
edges 3.0 m apart (4.2.2: at least 1.8 m one way, 3.0 m both; most are both ways). Poland maps it as a node of its own
on the cycleway beside the pedestrian crossing's, often with no crossing:markings (secrossings.bike_crossing; read as
paint unsaid, it was a second zebra beside the P-10 on each arm of Marszałkowska x Świętokrzyska, Warsaw): such a node
is P-11 when foot=no or a pedestrian crossing's node is beside it on the road; alone it may be a shared crossing, and
is painted as its tags say. P-11 stands at least 0.5 m from the P-10 beside it (4.2.2; rys. 4.2.2.2 b), the road's
lines stopping at both and not in between; one node of both (crossing:markings=zebra;dots) is the two joined on one
side (rys. 4.2.2.3, as Dz.U. 2026 poz. 132 has it). The 2.0 m to a crossing are to the transverse line's near side,
the crossing where it is on the arm (markings' exact). The kerb ramps are place's.

The AI is as before: the paint reads the map's signs, the AI's priority does not (junction_controls reads them for the
Nordic countries only). Pure numpy.
"""
import numpy as np

import dnp
import furniture
import markings
import secrossings

P12, P13, P14 = "P-12", "P-13", "P-14"
P12_W = 0.50                    # 4.2.3: a solid line 0.50 m wide ...
P12_EDGE_M = P12_W / 2          # ... on the edge of the priority road: its near side there
P13_BASE, P13_H, P13_GAP = 0.50, 0.70, 0.25     # 4.2.4: triangles on a 0.50 m base, 0.70 m high, 0.25 m apart
P13_EDGE_M = 0.0                # their bases on the edge of the priority road
P14_DASH, P14_DEPTH, P14_GAP = 0.75, 0.50, 0.25  # 4.2.5: rectangles 0.75 m along the line, 0.50 m deep, 0.25 m apart
P10_L = 4.0                     # 4.2.1: the crossing's width along the road, by default (P-10's stripe length)
P11_L = 3.0                     # 4.2.2: P-11's width, its rows' outer edges apart: at least 3.0 m both ways (1.8 m one)
CROSSWALK_M = 2.0               # 4.1, 7.6.2.4: m between a transverse line and a crossing
SIGNAL_SIDE_M = 1.0             # m past an arm's half width the node of its signal may lie (furniture._mapped_priority's
                                # for a sign: OSM puts both on the way)
ENTRY_CROSSING_M = 15.0         # m from a roundabout's ring edge to the near side of a crossing that is its entry's: the
                                # crossing stands a car or two back from the ring (Rondo Tkaczy Kobyłeckich Pasów
                                # Kontuszowych, Kobyłka: 3-6 m); further out it is a crossing of the road
JUNCTION, ENTRY, NODE = None, "entry", "node"   # where a line's spot comes from (arms' last item)


def _station(line, p):
    """(m along the polyline line (k, >= 2) of p's foot on it, m from p to it)."""
    a = line[:-1, :2]
    d = line[1:, :2] - a
    l2 = np.maximum(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1], 1e-12)
    t = np.clip(((p[0] - a[:, 0]) * d[:, 0] + (p[1] - a[:, 1]) * d[:, 1]) / l2, 0.0, 1.0)
    off = dnp.hypot(a[:, 0] + d[:, 0] * t - p[0], a[:, 1] + d[:, 1] * t - p[1])
    i = int(np.argmin(off))
    s = np.r_[0.0, np.cumsum(dnp.hypot(d[:, 0], d[:, 1]))]
    return float(s[i] + t[i] * (s[i + 1] - s[i])), float(off[i])


def _crossings_on(line, spec, crosswalks, upto=float("inf")):
    """[(m along line to its near side, to its far side, the crosswalk)] of the crosswalks (not stop lines) on the arm
    line (from the junction) whose near side is within upto m of the junction (on it: markings._past_crossing's)."""
    out = []
    for cw in crosswalks:
        if cw.get("stop"):
            continue
        s, off = _station(line, 0.5 * (np.asarray(cw["a"][:2], np.float64) + np.asarray(cw["b"][:2], np.float64)))
        if off < spec.width / 2 + 1.0 and s - cw["w"] / 2 <= upto:
            out.append((s - cw["w"] / 2, s + cw["w"] / 2, cw))
    return out


def _p14_spot(line, spec, wide, crosswalks):
    """m along an arm its P-14 stands (markings.wait_lines' spot at signals, from the junction): 1.0 m from the
    crossing road's edge, past every crossing within markings.M14_LOOK_M."""
    at = wide + markings.M14_KERB_M
    for _lo, hi, _cw in _crossings_on(line, spec, crosswalks, markings.M14_LOOK_M):
        at = max(at, hi + CROSSWALK_M + P14_DEPTH / 2)
    return at


def _signal_on(a, line, wide, signals, spot, far=None, crosswalks=(), node=True):
    """Does a mapped traffic signal (signals (n, 2)) stand for arm a (furniture._arms') coming in, its centreline line
    from the junction: at the junction's node (within wide: OSM's one node for all its heads), or on the way in no
    further than furniture.SIGNAL_NEAR_M past the spot its P-14 takes (OSM's node at the stop line, which stands before
    the crossings: Al. Jana Pawła II x Grzybowska, Warsaw, has its four 31 m from the box's corners, past zebras 20 m
    out). far: the half width of the junction of three or more at the road's other end (None: none, the street runs
    on), whose own node is not this one's; on a two-way road a signal nearer the spot of that junction's P-14 is that
    one's, and a short link between the two (furniture.LINK_M: a divided road's crossing) takes only a signal on
    itself, not one at this junction's node. node: a signal at the junction's node counts (not at a fork or a merge:
    _conflicting)."""
    if signals is None or not len(signals):
        return False
    p = np.asarray(signals, np.float64)[:, :2]
    s = np.r_[0.0, np.cumsum(dnp.hypot(*np.diff(line[:, :2], axis=0).T))]
    short = far is not None and s[-1] < furniture.LINK_M
    if node and not short and (dnp.hypot(p[:, 0] - a[3][0], p[:, 1] - a[3][1]) <= wide).any():
        return True
    hi = spot + furniture.SIGNAL_NEAR_M
    if far is not None:
        hi = min(hi, s[-1] - far)
        if not a[1].oneway:
            hi = min(hi, (spot + s[-1] - _p14_spot(line[::-1], a[1], far, crosswalks)) / 2)
    ext = line[:, :2]
    if hi > s[-1]:                      # (straight on past the road's end: the next piece of the same street)
        u = line[-1, :2] - line[-2, :2]
        ext = np.vstack([ext, line[-1, :2] + u / max(float(dnp.hypot(*u)), 1e-9) * (hi - s[-1] + 1.0)])
    for q in p[dnp.hypot(p[:, 0] - a[3][0], p[:, 1] - a[3][1]) <= hi + a[1].width]:
        at, off = _station(ext, q)
        if wide < at <= hi and off <= a[1].width / 2 + SIGNAL_SIDE_M:    # (inside the junction: its node's)
            return True
    return False


def _conflicting(js):
    """Do ways in cross or meet at a junction (arms: furniture._arms'): two or more paved arms coming in, and not a
    merge of one-ways into one. A fork or a merge takes no signal at its node or nearby for its own (the fork of Al.
    Armii Ludowej's link, Warsaw: one way in, two out, had P-14 for the signals of the next junction 32 m on), only one
    standing on its way in (a signalled zebra where a side road leaves a divided road, as on Warsaw's secondaries)."""
    paved = [a for a in js if a[1].kind == "paved"]
    ins = [a for a in paved if not furniture._outbound(a)]
    if len(ins) < 2:
        return False
    return not (all(a[1].oneway for a in paved) and len(paved) - len(ins) == 1)


def _signs(js, priority):
    """({id(arm): G_STOP | G_YIELD}, mask of the priority rows taken) of a junction's arms coming in
    (furniture._arms'): the rows furniture._mapped_priority reads as an arm's, each the one arm's whose line it is
    nearest (a give-way node on a side road merging into a 13.7 m carriageway, Warsaw, was within that one's reach
    too, and put P-13 across it)."""
    taken = np.zeros(len(priority), bool)
    best = np.full(len(priority), np.inf)
    whose = np.full(len(priority), -1)
    ins = [a for a in js if not furniture._outbound(a)]
    for j, a in enumerate(ins):
        v = priority[:, :2] - np.asarray(a[3][:2], np.float64)
        along = v[:, 0] * a[2][0] + v[:, 1] * a[2][1]
        side = np.abs(v[:, 0] * a[2][1] - v[:, 1] * a[2][0])
        reach = min(furniture.MAPPED_ARM_M, a[5] / 2) if len(a) > 5 else furniture.MAPPED_ARM_M
        hit = (along > 0.0) & (along <= reach) & (side <= a[1].width / 2 + 1.0)
        taken |= hit
        nearer = hit & (side < best)
        best[nearer], whose[nearer] = side[nearer], j
    out = {}
    for j, a in enumerate(ins):
        mine = whose == j
        if mine.any():
            out[id(a)] = furniture.G_STOP if priority[mine, 2].any() else furniture.G_YIELD
    return out, taken


def _clear_of(line, spec, crosswalks, at, back, front):
    """at (m along line) moved back from the junction until the mark from at - back to at + front is CROSSWALK_M
    clear of every crossing on the arm (4.1)."""
    bands = _crossings_on(line, spec, crosswalks)
    for _ in range(len(bands) + 1):
        moved = False
        for lo, hi, _cw in bands:
            if lo - CROSSWALK_M < at + front - 1e-9 and hi + CROSSWALK_M > at - back + 1e-9:
                at, moved = hi + CROSSWALK_M + back, True
        if not moved:
            break
    return at


def _entry_crossings(line, spec, wide, crosswalks):
    """The crosswalks of a roundabout entry (line from the ring's junction): their near side within ENTRY_CROSSING_M
    of the ring's edge."""
    return [cw for _lo, _hi, cw in _crossings_on(line, spec, crosswalks, wide + ENTRY_CROSSING_M)]


def arms(roads, signals=None, country=None, priority=None, rings=True, crosswalks=()):
    """[(fid, spec, centreline from the junction, half the widest arm's width, P12 | P13 | P14, JUNCTION | ENTRY |
    NODE)] of the paved arms coming into the junctions of roads [(fid, spec, centreline, lon)], their paint decided as
    the module says. signals: the mapped traffic signals (furniture.mapped_signals; None: none read); priority: the
    map's stop and give-way points (secrossings.nodes' (n, 3)); rings: roundabout entries get their line
    (roundabouts.enabled); crosswalks: secrossings.place's (P-14's spot, a roundabout entry's crossing).
    JUNCTION: the line at the junction (markings' spot); ENTRY: P-14 before the roundabout entry's crossings (only
    those: _entry_crossings); NODE: a sign no junction of three arms has, its line where the sign is, the width item
    the spot less the kerb (P12_EDGE_M, P13_EDGE_M), already clear of the crossings."""
    import islands
    ring = islands.ring_fids(roads) if rings else set()
    lines = {fid: pts for fid, _, pts, _ in roads}
    junctions = furniture._arms(roads)
    link_ok = furniture._link_check(junctions, signals)
    where = {(a[0], a[4]): js for js in junctions.values() for a in js}
    have = priority is not None and len(priority) > 0
    claimed = np.zeros(len(priority) if have else 0, bool)

    def centreline(a):
        return np.asarray(lines[a[0]] if a[4] else lines[a[0]][::-1], np.float64)

    out = []
    for k, js in junctions.items():
        if len(js) < 3:
            continue
        wide = max(a[1].width for a in js) / 2
        signs = {}
        if have:                        # (this junction's signs, whatever it paints: no second line for them)
            signs, got = _signs(js, priority)
            claimed |= got
        ctl = furniture.junction_controls(js, k, link_ok, ring, signals, country, priority)
        lit = [a for a, what in ctl if what == furniture.G_SIGNAL]
        if lit and signals is None:
            continue                    # (guessed signals: nothing the map says)
        on_ring = sum(1 for a in js if a[0] in ring) >= 2
        lights = not on_ring and signals is not None and len(signals) > 0
        node = lights and _conflicting(js)
        for a in js:
            if a[1].kind != "paved" or furniture._outbound(a) or (on_ring and a[0] in ring):
                continue
            line = centreline(a)
            what, how = None, JUNCTION
            if lights:
                there = where.get((a[0], not a[4]), ())
                far = max(b[1].width for b in there) / 2 if len(there) >= 3 else None
                if _signal_on(a, line, wide, signals, _p14_spot(line, a[1], wide, crosswalks), far, crosswalks, node):
                    what = P14
            if what is None:
                sign = signs.get(id(a))
                if sign == furniture.G_STOP:
                    what = P12
                elif on_ring and _entry_crossings(line, a[1], wide, crosswalks):
                    what, how = P14, ENTRY      # (a crossing at the entry: P-14 before it, no P-13; 4.2.5, 7.6.2)
                elif sign == furniture.G_YIELD or on_ring:
                    what = P13
            if what is not None:
                out.append((a[0], a[1], line, wide, what, how))
    if have:
        out += _sign_nodes(junctions, centreline, ring, priority, ~claimed, crosswalks)
    return out


def _sign_nodes(junctions, centreline, ring, priority, free, crosswalks):
    """arms' NODE lines: the stop and give-way signs (priority rows where free) on a paved road coming in to a road
    end that is no junction of three (Mokotowska, Warsaw: its stop sign 9 m before it runs on into Al. Armii Ludowej's
    link), each on the arm within furniture.MAPPED_ARM_M whose centreline it is nearest, P-12 / P-13 where it stands,
    but not inside a wider road's end (the line's near side no nearer the node than half that road's width, as at a
    junction: its paint ends round there, surface.photo_roads, and Mokotowska's sign stands inside the 22.7 m link's:
    its P-12 lay on the link, short of its width and off to one side), moved back clear of the crossings."""
    best = {}
    for js in junctions.values():
        if len(js) >= 3:
            continue
        for a in js:
            if a[1].kind != "paved" or furniture._outbound(a) or a[0] in ring or len(a) < 6:
                continue
            wide = max([b[1].width / 2 for b in js if b is not a and b[1].width > a[1].width], default=0.0)
            line = None
            for r in np.flatnonzero(free):
                if float(dnp.hypot(priority[r, 0] - a[3][0], priority[r, 1] - a[3][1])) > furniture.MAPPED_ARM_M + \
                        a[1].width:
                    continue
                line = centreline(a) if line is None else line
                s, off = _station(line, priority[r, :2])
                if 0.0 < s <= min(furniture.MAPPED_ARM_M, a[5]) and off <= a[1].width / 2 + 1.0 and \
                        (r not in best or (off, s) < best[r][:2]):
                    best[r] = (off, s, a, line, wide)
    out, taken = [], set()
    for r in sorted(best, key=lambda r: best[r][1]):
        _off, s, a, line, wide = best[r]
        if (a[0], a[4]) in taken:
            continue                    # (one line an arm: the sign nearest its end)
        taken.add((a[0], a[4]))
        if priority[r, 2]:
            at = _clear_of(line, a[1], crosswalks, max(s, wide + P12_EDGE_M) if wide else s, P12_W / 2, P12_W / 2)
            out.append((a[0], a[1], line, at - P12_EDGE_M, P12, NODE))
        else:
            at = _clear_of(line, a[1], crosswalks, max(s, wide + P13_EDGE_M) if wide else s, 0.0, P13_H)
            out.append((a[0], a[1], line, at - P13_EDGE_M, P13, NODE))
    return out


def p13(arms_, crosswalks, left_hand=False):
    """(triangles [(3, 3)], line cuts {fid: [(junction point, u, m along)]}) of P-13 on arms_ [(fid, spec, centreline
    from the junction, half the crossing road's width)] (markings.give_way_lines with Poland's triangles; also
    roundabouts.entry_marks' when the map's nodes are not read)."""
    cuts = {}
    teeth, _gone = markings.give_way_lines(arms_, crosswalks, left_hand, P13_BASE, P13_H, P13_GAP, kerb=P13_EDGE_M,
                                           crosswalk_m=CROSSWALK_M, cuts=cuts, exact=True)
    return teeth, cuts


def paint(roads, nodes, signals=None, country="PL", left_hand=False, rings=True):
    """(crosswalks [{"a", "b", "w"[, "paint": False | "stop": True]}], mark polygons [(k, 3)], kerb ramps
    {(fid, side): [...]}, line cuts {fid: [...]}) of a road tile's roads (roads.build_tile's) and the map's nodes
    (secrossings.nodes'): the P-10 crossings, P-11's bands (unpainted) and the P-12 lines (crosswalks, the lines
    "stop"), P-13's triangles, P-14's rectangles and P-11's squares (mark polygons), the lowered kerbs at every
    crossing, and where the roads' lines end at a transverse line."""
    # a bare highway=crossing on a service road (a car park's or a drive's exit) is not painted: in Poland P-10 is only
    # where it is marked (Dz.U. 2019 poz. 2311 zał. 2 pkt 4.2.1), and those usually have no zebra; its kerbs stay
    crosswalks, marks, ramps = secrossings.place(roads, nodes, zebra_l=P10_L, bare_off=("service",), cycle_l=P11_L)
    by = arms(roads, signals, country, nodes["priority"], rings, crosswalks)
    mapped = nodes["stop_lines"]
    cuts = {}

    def took(got):
        for fid, c in got.items():
            cuts.setdefault(fid, []).extend(c)

    stops = []
    for how, near in ((JUNCTION, crosswalks), (NODE, [])):     # (a NODE line is clear of the crossings already)
        got, more = markings.stop_lines([a[:4] + (furniture.G_STOP,) for a in by if a[4] == P12 and a[5] == how],
                                        near, mapped, left_hand, P12_W, kerb=P12_EDGE_M, crosswalk_m=CROSSWALK_M,
                                        exact=True)
        stops += got
        took(more)
    rects, more = p14([a[:4] for a in by if a[4] == P14 and a[5] == JUNCTION], crosswalks, left_hand, mapped)
    took(more)
    entries, more = ring_entries([a[:4] for a in by if a[4] == P14 and a[5] == ENTRY], crosswalks, left_hand, mapped)
    took(more)
    teeth, more = p13([a[:4] for a in by if a[4] == P13 and a[5] == JUNCTION], crosswalks, left_hand)
    took(more)
    signs, more = p13([a[:4] for a in by if a[4] == P13 and a[5] == NODE], [], left_hand)
    took(more)
    return crosswalks + stops, list(marks) + list(rects) + list(entries) + list(teeth) + list(signs), ramps, cuts


def p14(arms_, crosswalks, left_hand=False, mapped=None):
    """(rectangles [(4, 3)], line cuts {fid: [...]}) of P-14 on arms_ [(fid, spec, centreline from the junction, half
    the crossing road's width)] (markings.wait_lines with Poland's rectangles): at least 2.0 m before every crossing on
    the arm (7.6.2.4); mapped: the map's stop lines (secrossings.nodes'), which win."""
    return markings.wait_lines(arms_, crosswalks, left_hand, P14_DASH, P14_GAP, P14_DEPTH, what=furniture.G_SIGNAL,
                               mapped=mapped, crosswalk_m=CROSSWALK_M, exact=True)


def ring_entries(arms_, crosswalks, left_hand=False, mapped=None):
    """(marks [(4, 3) rectangles, (3, 3) triangles], line cuts {fid: [...]}) of roundabout entries arms_ [(fid, spec,
    centreline from the ring's junction, half the widest arm's width)]: an entry with a crossing (_entry_crossings) has
    P-14 at least 2.0 m before its outer side and no P-13 (P-14 is for a crossing on a subordinate inlet, 4.2.5,
    7.6.2; P-13 is optional, 4.2.4: Rondo Tkaczy Kobyłeckich Pasów Kontuszowych, Kobyłka, has P-14 before the zebra
    and only the A-7 sign at the ring), one with none P-13 on the ring's edge. Also roundabouts.entry_marks' when the
    map's nodes are not read (its crosswalks junctions.find's guesses)."""
    marks, cuts = [], {}
    plain = []
    for a in arms_:
        near = _entry_crossings(a[2], a[1], a[3], crosswalks)
        if not near:
            plain.append(a)
            continue
        rects, more = p14([a], near, left_hand, mapped)      # (past the entry's crossings, not one further up)
        marks += list(rects)
        for fid, c in more.items():
            cuts.setdefault(fid, []).extend(c)
    teeth, more = p13(plain, crosswalks, left_hand)
    for fid, c in more.items():
        cuts.setdefault(fid, []).extend(c)
    return marks + list(teeth), cuts

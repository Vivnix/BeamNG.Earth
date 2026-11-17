"""Poland's junction paint as the map has it (roads.build_tile, country PL), by the regulation on road markings
(Rozporządzenie w sprawie szczegółowych warunków technicznych dla znaków i sygnałów drogowych ..., Dz.U. 2019 poz. 2311,
załącznik nr 2; the points below are its).

junctions.find draws a crosswalk on every arm with two corners and a 0.45 m stop line 1 m behind it, as West Coast
USA's streets look. A Polish junction has a transverse line only where a sign or signals stand, and none at an equal
junction (the right-hand rule): each arm coming in gets

- P-14, the conditional stop line, at traffic signals (4.2.5): the AI's signal heads (furniture.junction_controls'
  G_SIGNAL, where a signal is mapped; guessed signals get no paint);
- P-12, the stop line, where the map has a stop sign (B-20) on the arm (4.2.3; furniture._mapped_priority);
- P-13, the give-way line, where it has a give-way sign (A-7) on the arm, and on every entry of a roundabout (4.2.4);
- nothing else.

P-12 and P-13 stand on the edge of the priority road (4.2.3, 4.2.4), P-14 at stop_lines' spot (1.0 m from the
crossing road's edge; the regulation gives none). All three go past a crossing on the arm with no room for a car
before it, or at signals past any, at least 2.0 m from it (4.1: transverse marks at least 2.0 m apart; 7.6.2.4: P-14
at least 2.0 m before P-10), and the road's lines end at them. The map's own stop lines (road_marking=stop_line) win
for P-12 and P-14, as in Sweden.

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


def arms(roads, signals=None, country=None, priority=None, rings=True):
    """[(fid, spec, centreline from the junction, half the widest arm's width, P12 | P13 | P14)] of the paved arms
    coming into the junctions of roads [(fid, spec, centreline, lon)], their paint decided as the module says.
    signals: the mapped traffic signals (furniture.mapped_signals; None: none read); priority: the map's stop and
    give-way points (secrossings.nodes' (n, 3)); rings: roundabout entries get P-13 (roundabouts.enabled)."""
    import islands
    ring = islands.ring_fids(roads) if rings else set()
    lines = {fid: pts for fid, _, pts, _ in roads}
    junctions = furniture._arms(roads)
    link_ok = furniture._link_check(junctions, signals)
    out = []
    for k, js in junctions.items():
        if len(js) < 3:
            continue
        wide = max(a[1].width for a in js) / 2
        ctl = furniture.junction_controls(js, k, link_ok, ring, signals, country, priority)
        lit = [a for a, what in ctl if what == furniture.G_SIGNAL]
        if lit and signals is None:
            continue                    # (guessed signals: nothing the map says)
        on_ring = sum(1 for a in js if a[0] in ring) >= 2
        for a in js:
            if a[1].kind != "paved" or furniture._outbound(a) or (on_ring and a[0] in ring):
                continue
            if lit:
                what = P14 if any(a is b for b in lit) else None
            else:
                sign = furniture._mapped_priority(a, priority)
                what = P12 if sign == furniture.G_STOP else P13 if sign == furniture.G_YIELD or on_ring else None
            if what is not None:
                out.append((a[0], a[1], np.asarray(lines[a[0]] if a[4] else lines[a[0]][::-1], np.float64), wide, what))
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
    by = arms(roads, signals, country, nodes["priority"], rings)
    mapped = nodes["stop_lines"]
    stops, cuts = markings.stop_lines([a[:4] + (furniture.G_STOP,) for a in by if a[4] == P12], crosswalks, mapped,
                                      left_hand, P12_W, kerb=P12_EDGE_M, crosswalk_m=CROSSWALK_M,
                                      exact=True)
    rects, more = markings.wait_lines([a[:4] for a in by if a[4] == P14], crosswalks, left_hand, P14_DASH, P14_GAP,
                                      P14_DEPTH, what=furniture.G_SIGNAL, mapped=mapped, crosswalk_m=CROSSWALK_M,
                                      exact=True)
    teeth, most = p13([a[:4] for a in by if a[4] == P13], crosswalks, left_hand)
    for got in (more, most):
        for fid, c in got.items():
            cuts.setdefault(fid, []).extend(c)
    return crosswalks + stops, list(marks) + list(rects) + list(teeth), ramps, cuts

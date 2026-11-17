"""Poland's building habits (BNE_PL_BUILDINGS, on by default; =off keeps the region styles as they were).

PL-1: buildings.region_style gives a point in Poland STYLES["pl"] (little brick, pastel plaster, red / brown / graphite
tiled and metal-tile roofs) instead of the north-western / central Europe style it shared with the rest of the
continent. Poland is where countrybounds' borders say "PL": without the border data (not downloaded yet, offline) or on
any failure it is inactive, so every other country, and Poland before its borders are there, build as before.
"""
import logging
import os

log = logging.getLogger("plbuildings")

ON = os.environ.get("BNE_PL_BUILDINGS", "on").lower() not in {"off", "false", "0"}

# Poland's box (lat_min, lat_max, lon_min, lon_max) with a little to spare: the borders are asked only inside it, so
# the rest of the world pays nothing (plan() asks once per building)
BOX = (48.9, 55.0, 14.0, 24.3)


def active(lat, lon):
    """Is (lat, lon) in Poland (countrybounds' "PL") with the switch on? False for None, outside BOX and where the
    border data is not there; never raises."""
    if not ON or lat is None or lon is None:
        return False
    try:
        if not (BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3]):
            return False
        import countrybounds
        return countrybounds.bundled().at(lat, lon) == "PL"
    except Exception as e:      # (a corrupt band file, an earthfast without country_index: the stock look)
        log.warning("country borders: %s: %s (not Poland)", type(e).__name__, e)
        return False


def signature():
    """The border data Poland's style rests on, for the cache keys of buildings drawn in Poland: countrybounds.signature(),
    with ":absent" where the index is Absent or cannot be had (a tile built then has the stock style, and must not be
    taken for one built with the borders). Never raises."""
    try:
        import countrybounds
        sig = countrybounds.signature()
        absent = isinstance(countrybounds.bundled(), countrybounds.Absent)
    except Exception as e:
        log.warning("country borders: %s: %s", type(e).__name__, e)
        sig, absent = "unknown", True
    return sig + ":absent" if absent else sig


def cache_parts(frame, box):
    """What a cache key of buildings over the frame-local box (x0, y0, x1, y1) adds for Poland's style: () with the
    switch off or the box away from BOX (the key exactly as before, the border data not asked), else (signature(),)."""
    if not ON:
        return ()
    import numpy as np
    x0, y0, x1, y1 = (float(v) for v in tuple(box)[:4])
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x0, x1], np.float64), np.array([y0, y0, y1, y1], np.float64),
                                        0.0)
    if lat.max() < BOX[0] or lat.min() > BOX[1] or lon.max() < BOX[2] or lon.min() > BOX[3]:
        return ()
    return (signature(),)

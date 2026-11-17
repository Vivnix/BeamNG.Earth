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

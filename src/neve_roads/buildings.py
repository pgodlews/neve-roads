"""Reconstruct local solid building heights from OSM areas and LiDAR."""

import re
from collections import Counter

import numpy as np


def height(tags):
    """Height above ground in metres. Only accept unambiguous single values."""
    text = tags.get("height", "").strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|ft|')?", text)
    if m:
        h = float(m[1]) * (0.3048 if m[2] in ("ft", "'") else 1.0)
        if 0 < h <= 500:
            return h, "height"
    levels = tags.get("building:levels", "").strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", levels) and 0 < float(levels) <= 160:
        return 3.0 * float(levels), "levels"
    return np.nan, "lidar"


def _footprint_batches(path, batch=50000):
    import osmium as osm
    import shapely as sh

    from .shelter import _projection

    def project(polygons, heights, sources):
        shapes = sh.transform(
            sh.from_wkb(polygons), _projection().transform, interleaved=False
        )
        mask = sh.is_valid(shapes) & (sh.area(shapes) > 0)
        return shapes[mask], np.array(heights)[mask], np.array(sources)[mask]

    reader = (
        osm.FileProcessor(str(path))
        .with_locations()
        .with_areas()
        .with_filter(osm.filter.EntityFilter(osm.osm.AREA))
        .with_filter(osm.filter.KeyFilter("building", "building:part"))
    )
    factory = osm.geom.WKBFactory()
    polygons, heights, sources = [], [], []
    for area in reader:
        tags = area.tags
        kind = tags.get("building:part", tags.get("building"))
        if (
            kind in (None, "no", "roof", "construction", "ruins")
            or tags.get("location") == "underground"
        ):
            continue
        if (
            tags.get("min_height", "0") not in ("0", "0.0", "0 m")
            or tags.get("building:min_level", "0") != "0"
        ):
            continue
        try:
            wkb = factory.create_multipolygon(area)
        except RuntimeError:
            continue
        h, source = height(tags)
        polygons.append(wkb)
        heights.append(h)
        sources.append(source)
        if len(polygons) == batch:
            yield project(polygons, heights, sources)
            polygons, heights, sources = [], [], []
    if polygons:
        yield project(polygons, heights, sources)


def _footprints(path):
    batches = list(_footprint_batches(path))
    if not batches:
        raise ValueError("No building polygons in OSM extract")
    return tuple(np.concatenate(a) for a in zip(*batches))


class Buildings:
    """Sparse metre-resolution relative heights in 1 km BNG blocks."""

    def __init__(self, blocks, counts):
        self.blocks, self.counts = blocks, counts

    def sample(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        result = np.zeros(x.shape, "f4")
        keys = x // 1000 * 10000 + y // 1000
        for key in np.unique(keys):
            block = self.blocks.get(key)
            if block is None:
                continue
            take = keys == key
            result[take] = block[999 - y[take] % 1000, x[take] % 1000] * 0.1
        return result

    @classmethod
    def from_osm(cls, path, packs):
        import shapely as sh

        shapes, h, source = _footprints(path)
        # One interior return for otherwise untagged footprints. Leave the
        # original surface unchanged if no credible height is available.
        missing = np.flatnonzero(~np.isfinite(h))
        if missing.size:
            points = sh.point_on_surface(shapes[missing])
            x, y = np.floor(sh.get_coordinates(points)).astype(int).T
            ground, roof, vom = packs.read(x, y)
            rise = roof - ground
            usable = np.isfinite(rise) & (rise >= 2) & (rise <= 500) & ~(vom >= 2.5)
            h[missing[usable]] = rise[usable]
            source[missing[~usable]] = "omit"
        counts = dict(Counter(source.tolist()))
        ok = np.isfinite(h)
        return cls.rasterize(shapes[ok], h[ok], counts)

    @classmethod
    def rasterize(cls, shapes, heights, counts):
        import shapely as sh
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        if not len(shapes):
            raise ValueError("No usable building heights")
        index = sh.STRtree(shapes)
        x0, y0, x1, y1 = np.floor(sh.total_bounds(shapes) / 1000).astype(int)
        blocks = {}
        for i in range(x0, x1 + 1):
            for j in range(y0, y1 + 1):
                x, y = i * 1000, j * 1000
                ids = index.query(sh.box(x, y, x + 1000, y + 1000))
                if not ids.size:
                    continue
                # Taller structures win on overlapping footprints. Polygon
                # interior rings preserve open courtyards.
                ids = ids[np.argsort(heights[ids])]
                blocks[i * 10000 + j] = rasterize(
                    ((shapes[k], round(10 * heights[k])) for k in ids),
                    out_shape=(1000, 1000),
                    transform=from_origin(x, y + 1000, 1, 1),
                    dtype="uint16",
                )
        return cls(blocks, counts)

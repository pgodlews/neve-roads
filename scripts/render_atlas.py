"""Generate the explorer backdrop from the road graph's heights, not a continuous DEM.

Run with a national graph, a catalog and a destination. Requires scipy and Pillow.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from neve_roads import Graph
from neve_roads.tiles import decode


def render(source, root, out):
    out.mkdir(exist_ok=True, parents=True)
    spec = json.loads((root / "catalog.json").read_text())
    cells = {tuple(map(int, t["id"].split("-"))) for t in spec["tiles"]}
    groups = sorted({(x // 2 * 2, y // 2 * 2) for x, y in cells})
    x0, y0 = np.min(groups, axis=0) - 2
    x1, y1 = np.max(groups, axis=0) + 4
    low = 64
    size = 640
    w, h = int(x1 - x0) * low, int(y1 - y0) * low
    with Graph(source) as g:
        z = g.profiles.read(0, int(g.offsets[-1]))[g.offsets[:-1]]
        valid = np.isfinite(z) & ((g.flags & 8) == 0)
        x, y = g.coords[g.src[valid]].astype(float).T
        x = ((x / 200000 + 900 - x0) * low).astype(int)
        y = ((y1 - 720 - y / 125000) * low).astype(int)
        idx = y * w + x
        count = np.bincount(idx, minlength=h * w).reshape(h, w)
        avg = np.bincount(idx, weights=z[valid], minlength=h * w).reshape(
            h, w
        ) / np.maximum(count, 1)
        dist, where = distance_transform_edt(count == 0, return_indices=True)
        surface = gaussian_filter(avg[tuple(where)], 1.9)
        dy, dx = np.gradient(surface)
        illum = np.clip((dx + dy) * 1.6, -21, 25)
        land = np.clip((16 - dist) / 13, 0, 1)
        level = np.clip(surface / 320, 0, 1)
        background = np.stack(
            [
                9 + land * (4 + level * 15 + illum * 0.43),
                30 + land * (18 + level * 21 + illum),
                35 + land * (16 + level * 12 + illum * 0.92),
            ],
            axis=2,
        )
        background = np.clip(background, 0, 255).astype("uint8")
        del avg, count, dist, where, z, x, y, idx
    overview = Image.fromarray(background)
    for j, (gx, gy) in enumerate(groups):
        ox, oy = int((gx - x0) * low), int((y1 - gy - 2) * low)
        base = Image.fromarray(background[oy : oy + 2 * low, ox : ox + 2 * low]).resize(
            (size * 2, size * 2), Image.Resampling.BICUBIC
        )
        mask = Image.new("L", (size * 4, size * 4))
        draw = ImageDraw.Draw(mask)
        for cx in (gx, gx + 1):
            for cy in (gy, gy + 1):
                if (cx, cy) not in cells:
                    continue
                t = decode((root / f"tiles/{cx}/{cx}-{cy}.nrt").read_bytes())
                px = ((t["lon"] / 200000 + 900 - gx) * (size * 2)).astype("i4")
                py = ((gy + 2 - 720 - t["lat"] / 125000) * (size * 2)).astype("i4")
                sel = (t["flags"] & 8) == 0
                a, b = t["src"][sel], t["dst"][sel]
                lines = np.column_stack([px[a], py[a], px[b], py[b]])
                for line in lines.tolist():
                    draw.line(line, fill=235, width=2)
        mask = mask.resize(base.size, Image.Resampling.LANCZOS)
        val = np.clip(surface[oy : oy + low * 2, ox : ox + low * 2] / 250, 0, 1)
        roads = np.stack([90 + val * 144, 155 + val * 48, 146 - val * 27], axis=2)
        ink = Image.fromarray(roads.astype("uint8")).resize(
            base.size, Image.Resampling.BILINEAR
        )
        base.paste(ink, mask=mask)
        base.save(out / f"{gx}-{gy}.webp", quality=78, method=4)
        overview.paste(
            base.resize((low * 2, low * 2), Image.Resampling.LANCZOS), (ox, oy)
        )
        if j % 40 == 0:
            print(j, len(groups), flush=True)
    overview.save(out / "england.webp", quality=87)
    (out / "map.json").write_text(
        json.dumps({"extent": list(map(int, [x0, y0, x1, y1])), "groups": groups})
    )


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))

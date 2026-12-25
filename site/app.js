"use strict";
const $ = (id) => document.getElementById(id);
const root =
  "https://huggingface.co/datasets/pgodlews/neve-roads-england/resolve/27324870aec2c5242fafcb92e60a03fceb22f2e3/";
const leeds = [-1.65, 53.73, -1.45, 53.87];
const view = (b) => L.latLngBounds([b[1], b[0]], [b[3], b[2]]);
const envelope = (ring) => {
  const b = L.latLngBounds(ring.map(([x, y]) => [y, x]));
  return [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()];
};
const rectangle = ([w, s, e, n]) => [
  [w, s],
  [e, s],
  [e, n],
  [w, n],
];
const point = (ll) => [+ll.lng.toFixed(6), +ll.lat.toFixed(6)];
const size = (n) =>
  n < 1e6
    ? Math.ceil(n / 1000) + " kB"
    : (n / 1e6).toFixed(n >= 100e6 ? 1 : 2) + " MB";
const grid = (x, y, w = 2, h = 2) => [
  x / 5 - 180,
  y / 8 - 90,
  (x + w) / 5 - 180,
  (y + h) / 8 - 90,
];
const tileURL = (t) =>
  root + "tiles/" + t.id.split("-")[0] + "/" + t.id + ".nrt";

// Clip against the four half planes of a cell. Touching a side alone has no area.
function intersects(ring, box) {
  let poly = ring;
  for (let k = 0; k < 4; k++) {
    if (!poly.length) return false;
    const axis = k % 2,
      sign = k < 2 ? 1 : -1;
    const dist = (p) => sign * (p[axis] - box[k]);
    const clipped = [];
    let a = poly.at(-1);
    for (const b of poly) {
      const da = dist(a),
        db = dist(b);
      if (da > 0 !== db > 0)
        clipped.push(a.map((x, i) => x + ((b[i] - x) * da) / (da - db)));
      if (db > 0) clipped.push(b);
      a = b;
    }
    poly = clipped;
  }
  return (
    Math.abs(
      poly.reduce((v, p, i) => {
        const q = poly[(i + 1) % poly.length];
        return v + p[0] * q[1] - p[1] * q[0];
      }, 0),
    ) > 1e-12
  );
}

const map = L.map("map", {
  zoomControl: false,
  attributionControl: false,
  minZoom: 6,
  maxZoom: 14,
  zoomSnap: 0.25,
  zoomDelta: 1,
  maxBounds: [
    [47, -13],
    [59, 8],
  ],
  preferCanvas: true,
}).setView([53.79, -1.54], 11);
const layer = () => L.layerGroup().addTo(map);
const cells = layer(),
  placesLayer = layer(),
  shapes = layer(),
  sketch = layer();
const selectedStyle = {
  color: "#ff964c",
  weight: 2,
  fillColor: "#f57725",
  fillOpacity: 0.17,
  interactive: false,
};
const outline = {
  color: "#fff8e4",
  weight: 2,
  fill: false,
  dashArray: "7 6",
  interactive: false,
};
let catalog,
  places,
  labels,
  atlas,
  selected = [],
  ring = [],
  title = "",
  tool = "pan",
  points = [],
  start = null,
  job,
  ignoreClickUntil = 0;
const images = new Map();
function backdrop() {
  const z = map.getZoom(),
    vb = map.getBounds().pad(0.1);
  const visible = new Set();
  if (z >= 9)
    for (const [x, y] of atlas.groups) {
      const b = view(grid(x, y));
      if (!b.intersects(vb)) continue;
      const key = x + "-" + y;
      visible.add(key);
      if (!images.has(key))
        images.set(
          key,
          L.imageOverlay("atlas/" + key + ".webp", b, { zIndex: 3 }).addTo(map),
        );
    }
  for (const [name, img] of images)
    if (!visible.has(name)) {
      map.removeLayer(img);
      images.delete(name);
    }
  placesLayer.clearLayers();
  const used = [];
  const maxKind = z >= 11.5 ? 2 : z >= 8.25 ? 1 : 0;
  const { x: width, y: height } = map.getSize();
  for (const [name, x, y, kind] of labels) {
    if (kind > maxKind) break;
    if (!vb.contains([y, x])) continue;
    const p = map.latLngToContainerPoint([y, x]),
      r = name.length * (kind === 0 ? 5.5 : 4.5) + 15;
    if (p.x < r || p.x > width - r || p.y < 18 || p.y > height - 34) continue;
    if (p.y < 80 && Math.abs(p.x - width / 2) < 162 + r) continue;
    if (p.y < 191 && p.x + r > width - 67) continue;
    if (p.y > height - 72 && p.x - r < 286) continue;
    if (
      used.some(
        (q) =>
          Math.abs(p.y - q.y) < (z < 10 ? 52 : 49) &&
          Math.abs(p.x - q.x) < r + q.r + 14,
      )
    )
      continue;
    used.push({ x: p.x, y: p.y, r });
    const label = document.createElement("span");
    label.textContent = name;
    L.marker([y, x], {
      interactive: false,
      keyboard: false,
      icon: L.divIcon({
        className: "place kind" + kind,
        html: label,
        iconSize: [0, 0],
      }),
    }).addTo(placesLayer);
    if (used.length > 130) break;
  }
  cells.clearLayers();
  for (const t of catalog.tiles) {
    if (!vb.intersects(view(t.bbox))) continue;
    L.rectangle(view(t.bbox), {
      weight: 1,
      color: "#bee5cf",
      opacity: z < 8 ? 0.1 : 0.26,
      fillOpacity: 0,
      interactive: false,
    }).addTo(cells);
  }
  shapes.eachLayer((s) => s.bringToFront());
  sketch.eachLayer((s) => s.bringToFront());
}
function fit(box) {
  map.fitBounds(view(box), {
    paddingTopLeft: [16, 68],
    paddingBottomRight: [16, 51],
    maxZoom: 12.5,
  });
}
function focus() {
  if (selected.length) {
    const b = L.latLngBounds(selected.map((t) => view(t.bbox)));
    fit([b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]);
  } else fit([-6.5, 49.8, 1.9, 55.95]);
}
function mode(name) {
  tool = name;
  start = null;
  points = [];
  sketch.clearLayers();
  for (const id of ["pan", "rect", "poly"])
    $(id).setAttribute("aria-pressed", id === tool);
  $("map").classList.toggle("drawing", tool !== "pan");
  for (const h of [
    map.dragging,
    map.doubleClickZoom,
    map.touchZoom,
    map.boxZoom,
  ]) {
    if (tool === "pan") h.enable();
    else h.disable();
  }
  $("drawbar").hidden = tool === "pan";
  $("done").hidden = tool !== "poly";
  $("done").disabled = true;
  $("hint").textContent =
    tool === "poly" ? "Tap points on the map" : "Drag to draw an area";
}
function choose(next, label, zoom = true) {
  if (job) {
    job.abort();
    job = null;
    $("download").querySelector("span").textContent = "Download graph";
  }
  mode("pan");
  ring = next;
  title = label;
  selected = ring.length
    ? catalog.tiles.filter((t) => intersects(ring, t.bbox))
    : [];
  shapes.clearLayers();
  for (const t of selected)
    L.rectangle(view(t.bbox), selectedStyle).addTo(shapes);
  if (ring.length)
    L.polygon(
      ring.map(([x, y]) => [y, x]),
      outline,
    ).addTo(shapes);
  const count = selected.length,
    total = selected.reduce((a, t) => a + t.bytes, 0);
  $("area").textContent = title || "No area selected";
  $("ntiles").textContent = count;
  $("bytes").textContent = count ? size(total) : "—";
  $("coverage").textContent = count
    ? "Whole cells are shaded orange. Roads that cross tile edges join automatically."
    : ring.length
      ? "No covered roads here. Choose an area inside the England grid."
      : "Tap a cell, search for a place or draw an area.";
  $("download").disabled = !count;
  $("clear").disabled = !ring.length;
  $("geojson").disabled = !ring.length;
  $("copy").disabled = !count || label === "Custom polygon";
  $("copy").hidden = label === "Custom polygon";
  $("progress").textContent = "";
  $("selection").hidden = !count;
  $("list").replaceChildren();
  $("tileNote").textContent = count
    ? "Download individual files or use the graph button for the complete selection."
    : "";
  for (const t of selected) {
    const a = document.createElement("a"),
      b = document.createElement("span");
    a.href = tileURL(t) + "?download=true";
    a.textContent = t.id + ".nrt";
    b.textContent = size(t.bytes);
    a.append(b);
    $("list").append(a);
  }
  if (zoom) focus();
  if (window.innerWidth <= 800 && zoom)
    window.scrollTo({ top: 0, behavior: "smooth" });
}
function save(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
function filename() {
  return (
    title
      .normalize("NFKD")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "") || "roads"
  );
}
async function request(t, signal) {
  let reason;
  for (let retry = 0; retry < 3; retry++) {
    signal.throwIfAborted();
    try {
      const response = await fetch(tileURL(t), { signal, credentials: "omit" });
      if (!response.ok) throw Error("HTTP " + response.status);
      const data = await response.arrayBuffer();
      const hash = await crypto.subtle.digest("SHA-256", data);
      const hex = Array.from(new Uint8Array(hash), (n) =>
        n.toString(16).padStart(2, "0"),
      ).join("");
      if (hex !== t.sha256 || data.byteLength !== t.bytes)
        throw Error("File verification failed");
      return data;
    } catch (e) {
      reason = e;
      if (signal.aborted) throw e;
      await new Promise((resolve) => setTimeout(resolve, 700 * (retry + 1)));
    }
  }
  throw reason;
}
async function download() {
  if (job) {
    job.abort();
    return;
  }
  if (selected.length === catalog.tiles.length) {
    location.href = root + "england.nrb?download=true";
    return;
  }
  const task = new AbortController();
  job = task;
  const tiles = selected.slice();
  const button = $("download").querySelector("span");
  button.textContent = "Cancel download";
  let finished = 0,
    next = 0;
  const progress = () =>
    ($("progress").textContent =
      "Verifying tiles · " + finished + " / " + tiles.length);
  progress();
  try {
    const meta = {
      ...catalog,
      tiles,
      selection: envelope(ring),
      polygon: ring,
    };
    const json = new TextEncoder().encode(JSON.stringify(meta));
    const head = new DataView(new ArrayBuffer(8));
    head.setUint32(0, 0x4e524231);
    head.setUint32(4, json.length, true);
    const payload = [];
    async function worker() {
      while (next < tiles.length) {
        const i = next++;
        const data = await request(tiles[i], task.signal);
        task.signal.throwIfAborted();
        payload[i] = new Blob([data]);
        finished++;
        progress();
      }
    }
    await Promise.all(
      Array.from({ length: Math.min(4, tiles.length) }, worker),
    );
    task.signal.throwIfAborted();
    save(
      new Blob([head, json, ...payload], { type: "application/octet-stream" }),
      filename() + ".nrb",
    );
    $("progress").textContent =
      "Verified " + finished + " tiles · " + filename() + ".nrb";
  } catch (e) {
    if (!task.signal.aborted) {
      task.abort();
      $("progress").textContent =
        "Download failed. " +
        e.message +
        ". Retry or use the individual tile links.";
    } else if (job === task) $("progress").textContent = "";
  } finally {
    if (job === task) {
      job = null;
      button.textContent = "Download graph";
    }
  }
}
function draw() {
  sketch.clearLayers();
  const pts = points.map(([x, y]) => [y, x]);
  if (pts.length > 1) L.polyline(pts, outline).addTo(sketch);
  pts.forEach((p) =>
    L.circleMarker(p, {
      radius: 5,
      weight: 2,
      color: "white",
      fillColor: "#ff803d",
      fillOpacity: 1,
      interactive: false,
    }).addTo(sketch),
  );
  $("done").disabled = points.length < 3;
}
function bind() {
  for (const id of ["pan", "rect", "poly"]) $(id).onclick = () => mode(id);
  $("map").addEventListener("pointerdown", (e) => {
    if (tool !== "rect" || !e.isPrimary || e.button !== 0) return;
    start = point(map.mouseEventToLatLng(e));
    $("map").setPointerCapture(e.pointerId);
  });
  $("map").addEventListener("pointermove", (e) => {
    if (!start || !e.isPrimary) return;
    sketch.clearLayers();
    L.rectangle(
      view(envelope([start, point(map.mouseEventToLatLng(e))])),
      outline,
    ).addTo(sketch);
  });
  $("map").addEventListener("pointerup", (e) => {
    if (!start || !e.isPrimary) return;
    const b = envelope([start, point(map.mouseEventToLatLng(e))]);
    ignoreClickUntil = performance.now() + 350;
    start = null;
    if (b[0] !== b[2] && b[1] !== b[3])
      choose(rectangle(b), "Custom rectangle", false);
  });
  $("map").addEventListener("pointercancel", () => mode("pan"));
  map.on("click", (e) => {
    if (tool === "poly") {
      points.push(point(e.latlng));
      draw();
    } else if (tool === "pan" && performance.now() > ignoreClickUntil) {
      const id =
        Math.floor((180 + e.latlng.lng) * 5) +
        "-" +
        Math.floor((90 + e.latlng.lat) * 8);
      const t = catalog.tiles.find((t) => t.id === id);
      if (t) choose(rectangle(t.bbox), "Tile " + id, false);
    }
  });
  $("done").onclick = () => {
    if (points.length >= 3) choose(points.slice(), "Custom polygon", false);
  };
  $("cancel").onclick = () => mode("pan");
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      mode("pan");
      $("results").hidden = true;
    }
    if (e.key === "Backspace" && tool === "poly" && e.target !== $("place")) {
      points.pop();
      draw();
    }
  });
  $("clear").onclick = () => choose([], "", false);
  $("fit").onclick = focus;
  $("plus").onclick = () => map.zoomIn();
  $("minus").onclick = () => map.zoomOut();
  $("england").onclick = () => {
    choose([], "", false);
    focus();
    if (window.innerWidth <= 800) window.scrollTo(0, 0);
  };
  $("leeds").onclick = () => choose(rectangle(leeds), "Leeds");
  $("bristol").onclick = () =>
    choose(rectangle([-2.635, 51.445, -2.585, 51.48]), "Bristol");
  $("download").onclick = download;
  $("geojson").onclick = () =>
    save(
      new Blob(
        [
          JSON.stringify(
            { type: "Polygon", coordinates: [[...ring, ring[0]]] },
            null,
            2,
          ),
        ],
        { type: "application/geo+json" },
      ),
      filename() + ".geojson",
    );
  $("copy").onclick = async () => {
    const cmd =
      "neve-roads download " +
      filename() +
      ".nrb --bbox " +
      envelope(ring).join(" ");
    try {
      await navigator.clipboard.writeText(cmd);
      $("progress").textContent = "Command copied";
    } catch {
      $("progress").textContent = cmd;
    }
  };
  $("about").onclick = $("dataTerms").onclick = (e) => {
    e.preventDefault();
    $("terms").showModal();
  };
  const input = $("place"),
    results = $("results");
  input.disabled = false;
  input.oninput = () => {
    results.replaceChildren();
    const q = input.value.trim().toLowerCase();
    results.hidden = !q;
    if (!q) return;
    const matches = places
      .filter((p) => p[0].toLowerCase().includes(q))
      .sort((a, b) => {
        const rank = (v) =>
          v[0].toLowerCase() === q
            ? 0
            : v[0].toLowerCase().startsWith(q)
              ? 1
              : 2;
        return rank(a) - rank(b);
      })
      .slice(0, 10);
    if (!matches.length) results.textContent = "No match. Try a nearby town.";
    for (const [name, x, y, kind] of matches) {
      const b = document.createElement("button"),
        d = document.createElement("small");
      b.textContent = name;
      d.textContent =
        ["City", "Town", "Village"][kind] + " · " + y.toFixed(2) + "° N";
      b.append(d);
      b.onclick = () => {
        input.value = "";
        results.hidden = true;
        const w = [0.1, 0.055, 0.025][kind],
          h = w * 0.7;
        choose(
          rectangle(
            name === "Leeds" && !kind
              ? leeds
              : [x - w, y - h, x + w, y + h].map((v) => +v.toFixed(6)),
          ),
          name,
        );
      };
      results.append(b);
    }
  };
  input.onkeydown = (e) => {
    if (e.key === "Enter") results.querySelector("button")?.click();
    if (e.key === "ArrowDown") results.querySelector("button")?.focus();
  };
  document.addEventListener("click", (e) => {
    if (!$("finder").contains(e.target)) results.hidden = true;
  });
}
async function init() {
  [catalog, places, atlas] = await Promise.all(
    ["catalog.json", "places.json", "atlas/map.json"].map(async (path) => {
      const r = await fetch(path);
      if (!r.ok) throw Error(path);
      return r.json();
    }),
  );
  const major = [
    "London",
    "Birmingham",
    "Manchester",
    "Leeds",
    "Bristol",
    "Newcastle upon Tyne",
    "Liverpool",
    "Sheffield",
    "Plymouth",
    "Norwich",
    "Cambridge",
    "Brighton",
    "Exeter",
    "York",
    "Leicester",
    "Nottingham",
    "Oxford",
    "Carlisle",
    "Southampton",
    "Hull",
  ];
  const rank = (p) =>
    p[3] === 0 && major.includes(p[0])
      ? major.indexOf(p[0])
      : major.length + p[3];
  labels = places.slice().sort((a, b) => rank(a) - rank(b));
  const [x, y, e, n] = atlas.extent;
  // Smaller horizontal strips keep the overview aligned in Web Mercator.
  const overview = new Image();
  overview.onload = () => {
    for (let i = 0; i < n - y; i += 2) {
      const band = document.createElement("canvas");
      band.width = overview.width;
      band.height = 128;
      band
        .getContext("2d")
        .drawImage(overview, 0, (-128 * (n - y - i - 2)) / 2);
      L.imageOverlay(
        band.toDataURL("image/webp", 0.9),
        view(grid(x, y + i, e - x, 2)),
        { zIndex: 1 },
      ).addTo(map);
    }
  };
  overview.src = "atlas/england.webp";
  map.on("moveend resize", backdrop);
  bind();
  choose(rectangle(leeds), "Leeds");
  backdrop();
  new ResizeObserver(() => map.invalidateSize()).observe($("map"));
}
init().catch((e) => {
  console.error(e);
  $("area").textContent = "Map data unavailable";
  $("coverage").textContent = "Reload this page to try again.";
});

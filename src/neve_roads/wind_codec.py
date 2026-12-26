"""Portable, graph-bound wind profiles. All training is local to the index."""

import json
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import zstandard as zstd

from .shelter import SECTORS, Shelter

DEFAULT = "balanced"
_STAGES = {"micro": 1, "compact": 2, DEFAULT: 3}
PROFILES = (*_STAGES, "precision", "lossless")
_MAGIC = b"NRW2"
_HEADER = struct.Struct("<4sIIII")
_LIMIT = 1 << 20
_BATCH = 8192
# DC, then cos/sin pairs for harmonics 1 to 5.
_BITS = (6, 5, 5, 4, 4, 4, 4, 3, 3, 1, 1)


def _assign(x, book):
    """Bound the temporary distance matrix to 8 MiB."""
    norms = (book * book).sum(axis=1)
    out = np.empty(len(x), "u1")
    for start in range(0, len(x), _BATCH):
        sl = slice(start, start + _BATCH)
        distance = x[sl] @ book.T
        distance *= -2
        distance += norms
        out[sl] = distance.argmin(axis=1)
    return out


def _fit_rvq(sample, stages, rng):
    residual = sample.copy()
    books = []
    for _ in range(stages):
        k = min(256, len(sample))
        book = residual[rng.choice(len(sample), k, replace=False)]
        for _ in range(15):
            ids = _assign(residual, book)
            sums = np.stack(
                [np.bincount(ids, col, minlength=k) for col in residual.T], axis=1
            )
            freq = np.bincount(ids, minlength=k)
            updated = (sums / np.maximum(1, freq[:, None])).astype("f4")
            if np.array_equal(updated, book):
                break
            book = updated
        # The encoder uses the exact rounded vectors shipped to the reader.
        book = book.astype("<f2").astype("f4")
        residual -= book[_assign(residual, book)]
        books.append(book)
    return np.array(books, dtype="<f2")


def _basis():
    t = np.arange(SECTORS) * np.pi / 8
    return np.stack(
        [np.full(SECTORS, 0.25)]
        + [fn(k * t) / np.sqrt(8) for k in range(1, 6) for fn in (np.cos, np.sin)]
    ).astype("f4")


def _fit_fourier(sample):
    levels = []
    for col, b in zip(((sample - 90) @ _basis().T).T, _BITS):
        v = np.linspace(-2.5, 2.5, 1 << b) * col.std()
        for _ in range(15):
            ids = np.searchsorted((v[1:] + v[:-1]) * 0.5, col)
            freq = np.bincount(ids, minlength=len(v))
            sums = np.bincount(ids, col, minlength=len(v))
            v = np.where(freq, sums / np.maximum(freq, 1), v)
        levels.extend(v)
    return np.array(levels, dtype="<f2")


def _levels(model):
    return np.split(model.astype("f4"), np.cumsum([1 << b for b in _BITS])[:-1])


def _encode(rows, profile, model):
    if profile == "lossless":
        return rows
    x = rows.astype("f4")
    if profile == "precision":
        values = (x - 90) @ _basis().T
        bits = np.zeros(len(rows), dtype="<u8")
        for col, b, v in zip(values.T, _BITS, _levels(model)):
            ids = np.searchsorted((v[1:] + v[:-1]) * 0.5, col)
            bits = (bits << b) | ids.astype("<u8")
        return bits.view("u1").reshape(-1, 8)[:, :5]
    codes = np.empty((len(x), len(model)), dtype="u1")
    for col, book in zip(codes.T, model.astype("f4")):
        col[:] = _assign(x, book)
        x -= book[col]
    return codes


def _decode(codes, profile, model):
    if profile == "lossless":
        return codes
    if profile == "precision":
        padded = np.zeros((len(codes), 8), dtype="u1")
        padded[:, :5] = codes
        bits = padded.view("<u8").ravel()
        values = np.empty((len(codes), len(_BITS)), dtype="f4")
        for col, b, v in zip(values.T[::-1], _BITS[::-1], _levels(model)[::-1]):
            col[:] = v[bits & ((1 << b) - 1)]
            bits >>= b
        x = values @ _basis() + 90
    else:
        if codes.size and codes.max() >= model.shape[1]:
            raise ValueError("Invalid wind codebook index")
        x = sum(book[col] for book, col in zip(model.astype("f4"), codes.T))
    return np.clip(np.rint(x), 30, 150).astype("u1")


def _fit(table, profile):
    if profile == "lossless":
        return np.empty(0, dtype="<f2"), np.empty(0, dtype="<u4")
    # Preserve missing sectors and values outside the calibrated range exactly.
    valid = (table.min(axis=1) >= 30) & (table.max(axis=1) <= 150)
    rng = np.random.default_rng(77)
    ids = np.flatnonzero(valid)
    if len(ids) > 131072:
        ids = rng.choice(ids, 131072, replace=False)
    sample = table[ids].astype("f4") if len(ids) else np.full((1, SECTORS), 90, "f4")
    if profile == "precision":
        model = _fit_fourier(sample)
    else:
        model = _fit_rvq(sample, _STAGES[profile], rng)
    return model, np.flatnonzero(~valid).astype("<u4")


def write(path, index, profile, graph_id, metadata):
    """Stream a single checksummed frame. The index never stores the training rows."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown wind profile {profile}")
    if index.keys[-1] >= 2**32:
        raise ValueError("Wind index exceeds 32-bit span IDs")
    table = index.table
    model, raw = _fit(table, profile)
    header = json.dumps(
        {"profile": profile, "graph": graph_id, "metadata": metadata}, allow_nan=False
    ).encode()
    if len(header) > _LIMIT:
        raise ValueError("Wind metadata exceeds limit")
    compressor = zstd.ZstdCompressor(level=7, write_checksum=True)
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            _write_frame(
                stream, compressor, header, index.keys, table, model, raw, profile
            )
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _write_frame(stream, compressor, header, keys, table, model, raw, profile):
    stream.write(_MAGIC + bytes(8))
    with compressor.stream_writer(stream, closefd=False) as w:
        w.write(_HEADER.pack(_MAGIC, len(header), len(table), model.size, len(raw)))
        w.write(header)
        w.write(model.tobytes())
        w.write(np.diff(keys, prepend=0).astype("<u4").tobytes())
        w.write(raw.tobytes())
        w.write(table[raw].tobytes())
        for start in range(0, len(table), 65536):
            w.write(_encode(table[start : start + 65536], profile, model).tobytes())

    size = stream.tell()
    stream.seek(4)
    stream.write(struct.pack("<Q", size))


def _take(reader, dt, count):
    size = np.dtype(dt).itemsize * count
    buf = reader.read(size)
    if len(buf) != size:
        raise ValueError("Truncated wind index")
    return np.frombuffer(buf, dtype=dt)


def _read(reader, graph_id, limit):
    magic, size, n, length, exceptions = _HEADER.unpack(
        _take(reader, "u1", _HEADER.size)
    )
    if magic != _MAGIC or size > _LIMIT or not 0 < n <= limit or exceptions > n:
        raise ValueError("Invalid wind header")
    info = json.loads(_take(reader, "u1", size).tobytes())
    if not isinstance(info, dict) or info.get("graph") != graph_id:
        raise ValueError("Wind index graph mismatch")
    profile = info.get("profile")
    if profile not in PROFILES or not isinstance(info.get("metadata"), dict):
        raise ValueError("Invalid wind metadata")
    width = _STAGES.get(profile, 5 if profile == "precision" else SECTORS)
    if profile in _STAGES:
        if length % (width * SECTORS) or not 0 < length <= width * 256 * SECTORS:
            raise ValueError("Invalid RVQ dimensions")
    elif length != (sum(1 << b for b in _BITS) if profile == "precision" else 0):
        raise ValueError("Invalid wind model dimensions")
    model = _take(reader, "<f2", length)
    if not np.isfinite(model).all():
        raise ValueError("Nonfinite wind model")
    if profile in _STAGES:
        model = model.reshape(width, -1, SECTORS)
    keys = np.cumsum(_take(reader, "<u4", n), dtype="i8")
    raw = _take(reader, "<u4", exceptions)
    if len(raw) and (raw[-1] >= n or np.any(raw[1:] <= raw[:-1])):
        raise ValueError("Invalid wind exceptions")
    original = _take(reader, "u1", exceptions * SECTORS).reshape(-1, SECTORS)
    table = np.empty((n, SECTORS), "u1")
    for start in range(0, n, 65536):
        target = table[start : start + 65536]
        codes = _take(reader, "u1", len(target) * width).reshape(-1, width)
        target[:] = _decode(codes, profile, model)
    if reader.read(1):
        raise ValueError("Trailing wind data")
    table[raw] = original
    return Shelter(keys, table), info["metadata"], profile


def read(path, graph_id, limit):
    with Path(path).open("rb") as stream:
        if stream.read(4) != _MAGIC:
            raise ValueError("Wind index version mismatch")
        if stream.read(8) != struct.pack("<Q", os.fstat(stream.fileno()).st_size):
            raise ValueError("Wind index size mismatch")
        try:
            with zstd.ZstdDecompressor(max_window_size=32 * 1024 * 1024).stream_reader(
                stream
            ) as r:
                return _read(r, graph_id, limit)
        except zstd.ZstdError as exc:
            raise ValueError("Corrupt wind index") from exc

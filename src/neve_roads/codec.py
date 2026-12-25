"""Blocked, random-access terrain streams. Every span indexes the same sample axis."""

from functools import lru_cache

import numpy as np
import zstandard as zstd

BLOCK = 4096
MISSING = 65535


def encode(folder, heights, codec="delta", error_m=0.02):
    if not 0.02 <= error_m <= 0.5:
        raise ValueError("Choose a height error from 0.02 to 0.5 metres")
    if codec == "nvpk":
        import neve

        data = np.pad(heights, (0, (-len(heights)) % 256), constant_values=np.nan)
        neve.write_pack(
            str(folder / "profiles.nvpk"),
            data.reshape(-1, 256),
            chunks=(16, 256),
            eb=error_m,
            verify=True,
        )
        return
    if codec != "delta":
        raise ValueError("Unknown codec")
    compressor = zstd.ZstdCompressor(level=7, write_checksum=True)
    offsets = [0]
    with (folder / "profiles.nrz").open("wb") as stream:
        for i in range(0, len(heights), BLOCK):
            values = heights[i : i + BLOCK].astype(float)
            q = np.rint((values + 200) * (0.5 / error_m))
            if np.any((q < 0) | (q >= MISSING)):
                raise ValueError("Height outside the representable range")
            q = np.where(np.isnan(values), MISSING, q).astype("<u2")
            delta = np.diff(q, prepend=np.uint16(0)).astype("<u2")
            stream.write(compressor.compress(delta.tobytes()))
            offsets.append(stream.tell())
    np.save(folder / "blocks.npy", np.asarray(offsets, dtype="<u8"))


class Profiles:
    def __init__(self, folder, codec, error_m=0.02):
        self.scale = 0.5 / error_m
        self.pack = None
        if codec == "nvpk":
            import neve

            self.pack = neve.open_pack(str(folder / "profiles.nvpk"))
        elif codec == "delta":
            self.offsets = np.load(folder / "blocks.npy", mmap_mode="r")
            self.data = np.memmap(folder / "profiles.nrz", mode="r", dtype="u1")
        else:
            raise ValueError("Unsupported profile codec")
        self.block = lru_cache(256)(self._decode)

    def close(self):
        self.block.cache_clear()
        if self.pack is not None:
            self.pack.close()

    def _decode(self, index):
        if self.pack is not None:
            return self.pack[
                index * 16 : min((index + 1) * 16, self.pack.shape[0]), :
            ].ravel()
        start, end = self.offsets[index : index + 2]
        raw = zstd.ZstdDecompressor().decompress(
            self.data[start:end], max_output_size=BLOCK * 2
        )
        q = np.cumsum(np.frombuffer(raw, "<u2"), dtype="u2")
        return np.where(q == MISSING, np.nan, q.astype(float) / self.scale - 200)

    def read(self, start, end):
        first, last = int(start) // BLOCK, (int(end) - 1) // BLOCK
        if first == last:
            return self.block(first)[start % BLOCK : int(end) - first * BLOCK].copy()
        return np.concatenate([self.block(i) for i in range(first, last + 1)])[
            start % BLOCK : int(end) - first * BLOCK
        ]

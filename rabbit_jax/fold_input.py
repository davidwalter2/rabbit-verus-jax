"""Read large leave-one-out responses once, with lossless, independent host tiles.

The card can close immediately. Only CPU preprocessing reads these tiles. The
resulting device inputs have exactly the existing dense-column and CSR layout.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np


_AUTO_BYTES = 4 << 30
_TILE_BYTES = 4 << 20
_READ_BYTES = 64 << 20
logger = logging.getLogger(__name__)


def _codec():
    try:
        from lz4 import block
        return block
    except ImportError:
        import zlib
        return zlib


def _encode(array, codec):
    # For incompressible tiles keep the original bytes. Large individual
    # rows may also exceed LZ4's 32-bit API limit.
    if array.nbytes < (1 << 30):
        buf = codec.compress(array, 1) if codec.__name__ == "zlib" else codec.compress(array)
        if len(buf) < array.nbytes:
            return True, buf
    return False, array.tobytes()


@dataclass(frozen=True, eq=False)
class FoldBlocks:
    """Immutable snapshot with cheap observed-bin and interleaved shard views."""

    tiles: tuple
    rows_per_tile: int
    bins: range
    tail: tuple
    codec: str

    @property
    def shape(self):
        return len(self.tiles), len(self.bins), *self.tail

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.size * 8

    @property
    def ndim(self):
        return 2 + len(self.tail)

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Read fold blocks by row. Use fold_read_mode='dense' for NumPy arrays.")

    def select(self, rows):
        return replace(self, bins=self.bins[rows])

    def matrix(self, k, n, p, width):
        if self.shape[:3] != (k, n, p) or math.prod(self.shape[3:]) != width:
            raise ValueError("Inconsistent packed fold dimensions")
        return replace(self, tail=(p, width))

    def _copy(self, f, rows, out):
        # A device may own every m-th bin. Decode each touched tile once
        # per request, even when the last bin falls on a partial tile.
        pos = 0
        while pos < len(rows):
            tile, first = divmod(rows[pos], self.rows_per_tile)
            compressed, buf = self.tiles[f][tile]
            if compressed:
                if self.codec == "zlib":
                    import zlib
                    buf = zlib.decompress(buf)
                else:
                    from lz4 import block
                    buf = block.decompress(buf)
            chunk = np.frombuffer(buf, dtype=np.float64).reshape(-1, *self.tail)
            take = min(len(rows) - pos, (len(chunk) - first - 1) // rows.step + 1)
            if take <= 0:
                raise ValueError("Invalid fold block length")
            out[pos:pos + take] = chunk[first:first + take * rows.step:rows.step]
            pos += take

    def __getitem__(self, key):
        fold, rows = key
        if not isinstance(rows, slice):
            raise TypeError("Select a contiguous or strided bin range")
        chosen = self.bins[rows]
        if chosen.step <= 0:
            raise ValueError("Expected increasing fold bins")
        if fold == slice(None):
            out = np.empty((len(self.tiles), len(chosen), *self.tail))
            for f, dest in enumerate(out):
                self._copy(f, chosen, dest)
        else:
            out = np.empty((len(chosen), *self.tail))
            self._copy(fold, chosen, out)
        return out


def matrix(array, k, n, p, width):
    if isinstance(array, FoldBlocks):
        return array.matrix(k, n, p, width)
    return np.asarray(array).reshape(k, n, p, width)


def view(array, rows):
    if isinstance(array, FoldBlocks):
        return array.select(rows)
    return array[:, rows]


def read(dataset, shape, mode):
    """Return None for eager input. Retain at most one uncompressed read batch."""
    if (mode == "dense" or not dataset.size
            or (mode == "auto" and dataset.size * 8 < _AUTO_BYTES)):
        return None
    if dataset.ndim != 1 and dataset.shape != shape:
        if mode == "auto":
            return None
        raise ValueError("Compact fold input requires a flat or logical-shape HDF5 dataset")
    if len(shape) not in (4, 5) or any(n <= 0 for n in shape) or math.prod(shape) != dataset.size:
        raise ValueError("Invalid compact fold shape")
    k, n, *tail = shape
    width = math.prod(tail)
    step = max(1, _TILE_BYTES // (width * 8))
    batch = step * max(1, _READ_BYTES // (step * width * 8))
    codec = _codec()
    tiles = []
    from ._verus_native import preprocessing_workers
    workers = preprocessing_workers()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in range(k):
            parts = []
            for start in range(0, n, batch):
                stop = min(start + batch, n)
                if dataset.ndim == 1:
                    a, b = (f * n + start) * width, (f * n + stop) * width
                    raw = dataset[a:b]
                else:
                    raw = dataset[f, start:stop]
                arr = np.asarray(raw, dtype=np.float64).reshape(stop - start, width)
                pending = [pool.submit(_encode, arr[i:i + step], codec)
                           for i in range(0, stop - start, step)]
                parts.extend(job.result() for job in pending)
                del pending, arr, raw
            tiles.append(tuple(parts))
    stored = sum(len(buf) for group in tiles for _, buf in group)
    result = FoldBlocks(tuple(tiles), step, range(n), tuple(tail), codec.__name__)
    logger.info("Host fold input (%s): %.1f MiB -> %.1f MiB in lossless blocks",
                codec.__name__, result.nbytes / 2**20, stored / 2**20)
    return result

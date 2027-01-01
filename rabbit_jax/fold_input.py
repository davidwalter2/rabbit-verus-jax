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
_NORM_BYTES = 64 << 20
logger = logging.getLogger(__name__)


def _codec():
    try:
        from lz4 import block
        return block
    except ImportError:
        import zlib
        return zlib


def _encode(array, codec, norms=None):
    if norms is not None:
        # Workers own disjoint ranges of the output. Keep the same FP64
        # reduction over the last dimension as the eager protection path.
        norms[:] = np.linalg.norm(array, axis=-1)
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
    bins: range | np.ndarray
    tail: tuple
    codec: str
    _norms: np.ndarray | None = None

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

    def delta_norms(self, part):
        """Return writable lengths for one protection chunk, in the current row order."""
        if self.ndim != 3:
            raise ValueError("Expected sparse fold deltas")
        if self._norms is None:
            return np.linalg.norm(self[:, part], axis=-1)
        rows = self.bins[part]
        if isinstance(rows, range):
            return self._norms[:, rows.start:rows.stop:rows.step].copy()
        return self._norms[:, rows]

    def select(self, rows):
        """Select increasing support indices without expanding any data tile."""
        if isinstance(rows, slice):
            if rows.step is not None and rows.step <= 0:
                raise ValueError("Expected increasing fold bins")
            return replace(self, bins=self.bins[rows])
        ids = np.asarray(rows)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
                or np.any(ids >= len(self.bins)) or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Invalid sparse fold row indices")
        chosen = np.asarray(self.bins, dtype=np.int64)[ids]
        chosen.setflags(write=False)
        return replace(self, bins=chosen)

    def matrix(self, k, n, p, width):
        if self.ndim == 3 and p == 1 and self.shape == (k, n, width):
            # A sparse row already denotes a single (bin, process).
            return replace(self, tail=(1, width))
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
            if isinstance(rows, range):
                take = min(len(rows) - pos, (len(chunk) - first - 1) // rows.step + 1)
                if take <= 0:
                    raise ValueError("Invalid fold block length")
                out[pos:pos + take] = chunk[first:first + take * rows.step:rows.step]
                pos += take
            else:
                # Interleaved masks and shared rows leave holes in sorted
                # support. Group each selection by the source tile.
                base = tile * self.rows_per_tile
                end = int(np.searchsorted(rows, base + len(chunk)))
                if end <= pos:
                    raise ValueError("Invalid sparse fold block length")
                out[pos:end] = chunk[rows[pos:end] - base]
                pos = end

    def __getitem__(self, key):
        fold, rows = key
        if not isinstance(rows, slice):
            raise TypeError("Select a contiguous or strided bin range")
        chosen = self.bins[rows]
        if rows.step is not None and rows.step <= 0:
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


def read(dataset, shape, mode, *, cache_norms=False):
    """Return None for eager input. Retain at most one uncompressed read batch."""
    if (mode == "dense" or not dataset.size
            or (mode == "auto" and dataset.size * 8 < _AUTO_BYTES)):
        return None
    if dataset.ndim != 1 and dataset.shape != shape:
        if mode == "auto":
            return None
        raise ValueError("Compact fold input requires a flat or logical-shape HDF5 dataset")
    if len(shape) not in (3, 4, 5) or any(n <= 0 for n in shape) or math.prod(shape) != dataset.size:
        raise ValueError("Invalid compact fold shape")
    k, n, *tail = shape
    width = math.prod(tail)
    step = max(1, _TILE_BYTES // (width * 8))
    batch = step * max(1, _READ_BYTES // (step * width * 8))
    # For protected sparse cards compute row lengths while the input is
    # already in RAM. Avoid a second decode of the entire unfiltered card.
    # Bound the cache by 64 MiB and 1/32 of the uncompressed tensor.
    norms = None
    if cache_norms and len(shape) == 3 and width >= 32 and k * n * 8 <= _NORM_BYTES:
        norms = np.empty((k, n), dtype=np.float64)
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
                pending = [pool.submit(_encode, arr[i:i + step], codec,
                                       None if norms is None else norms[f, start + i:min(start + i + step, stop)])
                           for i in range(0, stop - start, step)]
                parts.extend(job.result() for job in pending)
                del pending, arr, raw
            tiles.append(tuple(parts))
    stored = sum(len(buf) for group in tiles for _, buf in group)
    if norms is not None:
        norms.setflags(write=False)
        stored += norms.nbytes
    result = FoldBlocks(tuple(tiles), step, range(n), tuple(tail), codec.__name__, norms)
    logger.info("Host fold input (%s): %.1f MiB -> %.1f MiB in lossless blocks",
                codec.__name__, result.nbytes / 2**20, stored / 2**20)
    return result

"""Optional structural packing for the full-sample bin Hessian.

Plan from the exact response support at upload, never from a tolerance or
from a derivative evaluated at one parameter point. The plan changes only
the contraction order. The per-bin weights are those of direct_loo.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


def large_enough(nbins, nsyst):
    return nbins >= 4096 and nsyst >= 1024


class Support(NamedTuple):
    edges: list
    columns: np.ndarray
    rows: np.ndarray


def scan(logk, mode, channel_info):
    """Bound the temporary boolean mask to 16 MiB, or one wide bin."""
    n, p, width = logk.shape
    edges = [0, n]
    if mode == "channel":
        cuts = {int(ch["stop"]) for ch in channel_info.values() if "stop" in ch}
        edges = [0] + sorted(i for i in cuts if 0 < i < n) + [n]
        if len(edges) > 9:
            edges = np.linspace(0, n, 9, dtype=int).tolist()
    rows = np.empty((n, p), bool)
    columns = np.zeros((len(edges) - 1, width), bool)
    step = max(1, (16 << 20) // max(1, p * width))
    for block, (start, stop) in enumerate(zip(edges, edges[1:])):
        for lo in range(start, stop, step):
            hi = min(lo + step, stop)
            mask = logk[lo:hi] != 0
            rows[lo:hi] = mask.any(axis=-1)
            columns[block] |= mask.any(axis=(0, 1))
            del mask
    return Support(edges, columns, rows)


def with_model(support, table):
    """Append the local model coordinates and prepend their parameter columns."""
    if table is None:
        return support
    edges, columns, rows = support
    indices, coeff = map(np.asarray, table[4:6])
    width = len(table[1])
    pm_columns = np.zeros((len(edges) - 1, width), bool)
    live = coeff != 0
    for block, (lo, hi) in enumerate(zip(edges, edges[1:])):
        pm_columns[block, indices[lo:hi][live[lo:hi]]] = True
    return Support(edges, np.concatenate([pm_columns, columns], axis=1),
                   np.concatenate([rows, live.any(axis=2)], axis=1))


def _pack(start, stop, columns, active, cb):
    """Keep the original bin windows so all CSR materialization caps still hold.

    A straddling tile can contribute to two channels, on disjoint rows.
    Pad inactive entries with the one-past-the-end sentinel for gather.
    """
    cols = np.flatnonzero(columns).astype(np.int32)
    if not len(cols):
        return None
    width = active.shape[1]
    first = start // cb
    last = (stop - 1) // cb
    cap = cb * width
    counts = []
    for i in range(first, last + 1):
        lo, hi = max(start, i * cb), min(stop, (i + 1) * cb)
        counts.append(np.count_nonzero(active[lo:hi]))
    if not max(counts):
        return None
    rows = np.full((len(counts), max(counts)), cap, np.int32)
    for j, count in enumerate(counts):
        offset = (first + j) * cb
        lo, hi = max(start, offset), min(stop, offset + cb)
        rows[j, :count] = np.flatnonzero(active[lo:hi]) + (lo - offset) * width
    return first, cols, rows


def plan(support, cb):
    """Select a single compact product or channel products with >=15% savings.

    Include padded rows and a fixed expansion cost of 1024 dense rows per
    block, following the upstream model. Return None for the usual path.
    """
    edges, columns, rows = support
    width = columns.shape[1]
    best = None
    cost = .85 * rows.size * width ** 2
    candidates = [([0, len(rows)], [columns.any(axis=0)])]
    if len(edges) > 2:
        candidates.append((edges, columns))
    for bounds, masks in candidates:
        blocks = []
        work = 0
        for lo, hi, mask in zip(bounds, bounds[1:], masks):
            block = _pack(lo, hi, mask, rows, cb)
            if block is None:
                continue
            _, cols, active = block
            work += active.size * len(cols) ** 2 + 1024 * width ** 2
            if work >= cost:
                break
            blocks.append(block)
        if work < cost:
            best, cost = blocks, work
    if best is None:
        return None
    result = []
    for start, cols, active in best:
        inverse = np.full(width, len(cols), np.int32)
        inverse[cols] = np.arange(len(cols))
        result.append((start, jnp.asarray(cols), jnp.asarray(active), jnp.asarray(inverse)))
    return tuple(result)


def project(blocks, materialize, width, dtype):
    """Contract selected rows only after applying the full local weights."""
    total = jnp.zeros((width, width), dtype=dtype)
    for start, cols, rows, inverse in blocks:
        def step(j, acc):
            design, w = materialize(start + j)
            narrow = design[:, :, cols]
            # A missing process *row* can carry a nonzero weighted response.
            # Drop it only from the outer product, where the left factor is zero.
            def select(tensor):
                flat = tensor.reshape(-1, cols.size)
                return jnp.take(flat, rows[j], axis=0, mode="fill", fill_value=0.)
            lhs, rhs = select(narrow), select(w @ narrow)
            return acc + lhs.T @ rhs

        part = jnp.zeros((cols.size, cols.size), dtype=dtype)
        part = jax.lax.fori_loop(0, len(rows), step, part)
        padded = jnp.pad(part, ((0, 1), (0, 1)))
        total = total + padded[inverse[:, None], inverse[None, :]]
    return total

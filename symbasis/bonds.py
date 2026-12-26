"""Space-group orbits of periodic atom pairs, before operator-specific rotations."""
from typing import NamedTuple

import numpy as np


def periodic_rotation(w, period):
    """Return diag(period)^-1 W diag(period) if it acts on the cell lattice."""
    scaled = w*period
    if not np.any(scaled % period[:, None]):
        return scaled//period[:, None]


class BondMove(NamedTuple):
    operation: int
    swapped: bool
    origin: tuple  # cell removed to put the first image atom back in cell zero


def bond_images(key, operations, period, *, reverse=False):
    """Map (i,0), (j,R) jointly. Keep every move, including the stabilizer."""
    i, j, r = key
    images = {}
    for index, op in enumerate(operations):
        a, b = op.perm[i], op.perm[j]
        left, right = op.shift[i], op.w @ r + op.shift[j]
        delta = right-left
        target = a, b, tuple(delta % period)
        images.setdefault(target, []).append(BondMove(index, False, tuple(left)))
        if reverse:
            target = b, a, tuple(-delta % period)
            images.setdefault(target, []).append(BondMove(index, True, tuple(right)))
    return images


def bond_orbits(operations, period, *, reverse=False):
    """Partition all (i,j,R) in a periodic cell. The caller supplies compatible operations."""
    nat = len(operations[0].perm)
    seen = set()
    for i, j, *r in np.ndindex(nat, nat, *period):
        key = i, j, tuple(r)
        if key in seen:
            continue
        images = bond_images(key, operations, period, reverse=reverse)
        if key not in images or not seen.isdisjoint(images):
            raise ValueError("Inconsistent periodic atom-pair orbits")
        seen.update(images)
        yield key, images

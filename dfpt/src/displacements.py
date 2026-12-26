"""Signed finite-difference stencils on a complete diagonal supercell mesh."""
from typing import NamedTuple

import numpy as np

from periodic.mesh import same_q
from symbasis.bonds import BondMove, bond_images, periodic_rotation
from .symmetry import _operations, band_map


class Image(NamedTuple):
    """One band rotation contributes to these Cartesian derivatives."""
    move: BondMove | None
    second: list  # (cell, i, j, weight) for (cell,i), (0,j)
    first: list   # (i, weight) for the single-coordinate stencil


class Stencil(NamedTuple):
    pair: tuple   # cell, i, j
    samples: list  # (signs to calculate, {restored signs: move})
    images: list


def _signs(diagonal, stabilizer):
    """Partition the two or four sign combinations under the direction stabilizer."""
    signs = ((1, 1), (-1, -1)) if diagonal else ((1, 1), (-1, -1), (1, -1), (-1, 1))
    seen, samples = set(), []
    for s in signs:
        if s in seen:
            continue
        images = {s: None}
        for move, a, b in stabilizer:
            y = s[0]*a, s[1]*b
            images.setdefault(y[::-1] if move.swapped else y, move)
        if not seen.isdisjoint(images) or not images.keys() <= set(signs):
            raise ValueError("Inconsistent signed displacement orbit")
        seen.update(images)
        samples.append((s, images))
    return samples


def _axis_map(rotation):
    """Only exact signed axes preserve the Cartesian difference stencil."""
    axes = {}
    for i, vector in enumerate(rotation.T):
        j = np.argmax(abs(vector))
        if np.linalg.norm(vector-np.sign(vector[j])*np.eye(3)[j]) < 1e-9:
            axes[i] = j, int(np.sign(vector[j]))
    return axes


class DisplacementPlan:
    """Geometry and equilibrium band maps only. No displaced operators are cached."""

    def __init__(self, cell, q, partner, symmetry):
        self.cell, self.q, self.partner = cell, q, partner
        self.reverse = np.ravel_multi_index((-cell.cells % cell.repeat).T, cell.repeat)
        self.ops = []
        self.targets = []
        self.axes = []
        self.sewing = {}
        if symmetry:
            for op in _operations(cell.g):
                if periodic_rotation(op.w, cell.repeat) is None:
                    continue
                match = same_q((q @ np.linalg.inv(op.w))[:, None], q)
                target = match.argmax(axis=1)
                if (not np.all(match.sum(axis=1) == 1) or len(set(target)) != len(q)
                        or not np.array_equal(op.targets[partner], partner[target][:, op.targets])):
                    raise ValueError("Operation breaks the k+q pairing of the displacement mesh")
                self.ops.append(op)
                self.targets.append(target)
                self.axes.append(_axis_map(op.q))
            if not self.ops:
                raise ValueError("No supercell-compatible displacement symmetry")

    def rotate(self, value, move):
        """Move N <k+t|delta V|k> and subtract the image's reference cell."""
        if move is None:
            return value
        index = move.operation
        op, dst = self.ops[index], self.targets[index]
        if index not in self.sewing:
            self.sewing[index] = band_map(self.cell.g, op)
        b = self.sewing[index]
        phase = np.exp(2j*np.pi*(self.q[dst] @ move.origin))
        result = np.empty_like(value)
        right = b.conj().swapaxes(-1, -2)
        for t, target in enumerate(dst):
            result[target, op.targets] = phase[t]*(b[self.partner[t]] @ value[t] @ right)
        return result

    def _unique(self, r, i, j):
        # The Fourier sum also adds the exchanged pair (-R,j,i).
        return i < j or (i == j and r <= self.reverse[r])

    def _cartesian_images(self, pair):
        r, i, j = pair
        # A periodic bond stores the home site first, unlike the Hessian.
        key = j//3, i//3, tuple(self.cell.cells[r])
        bonds = bond_images(key, self.ops, self.cell.repeat, reverse=True)
        for (a, b, cell), moves in bonds.items():
            dest = np.ravel_multi_index(cell, self.cell.repeat)
            for move in moves:
                axes = self.axes[move.operation]
                if i % 3 not in axes or j % 3 not in axes:
                    continue
                x, s = axes[i % 3]
                y, t = axes[j % 3]
                if move.swapped:
                    x, y = y, x
                yield (dest, 3*b+x, 3*a+y), move, s, t

    def stencil(self, pair):
        """One representative derivative and all its signed Cartesian images."""
        r, i, j = pair
        diagonal = r == 0 and i == j
        images = {pair: Image(None, [(*pair, 1.)], [(i, 1.)] if diagonal else [])}
        stabilizer = []
        if self.ops:
            for dest, move, s, t in self._cartesian_images(pair):
                if dest == pair:
                    stabilizer.append((move, s, t))
                elif self._unique(*dest) and dest not in images:
                    first = [(dest[1], s)] if diagonal else []
                    images[dest] = Image(move, [(*dest, s*t)], first)
        return Stencil(pair, _signs(diagonal, stabilizer), list(images.values()))

    def __iter__(self):
        seen = set()
        m = 3*len(self.cell.g.sites)
        for r, reverse in enumerate(self.reverse):
            for i in range(m):
                for j in range(i + int(r > reverse), m):
                    pair = r, i, j
                    if pair not in seen:
                        stencil = self.stencil(pair)
                        if self.ops:
                            for image in stencil.images:
                                key = image.second[0][:3]
                                if key in seen:
                                    raise ValueError("Overlapping Cartesian displacement orbits")
                                seen.add(key)
                        yield stencil

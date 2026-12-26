"""Signed finite-difference stencils on a complete diagonal supercell mesh."""
from itertools import combinations
from typing import NamedTuple

import numpy as np

from periodic.mesh import same_q
from symbasis.bonds import BondMove, bond_images, bond_orbits, periodic_rotation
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


def _direction_rows(ops, moves, stencils, onsite):
    """Rows [seed,move,9] acting on the two Cartesian indices of a target Hessian."""
    q = np.array([ops[m.operation].q for m in moves])
    swap = np.array([m.swapped for m in moves])
    rows = np.empty((len(stencils), len(moves), 9))
    linear = np.zeros((len(stencils), len(moves), 3)) if onsite else None
    for n, stencil in enumerate(stencils):
        _, i, j = stencil.pair
        x, y = q[:, :, i % 3], q[:, :, j % 3]
        outer = x[:, :, None]*y[:, None, :]
        if onsite:
            outer = (outer+outer.transpose(0, 2, 1))*.5
            if i == j:
                linear[n] = x
        else:
            outer[swap] = outer[swap].transpose(0, 2, 1)
        rows[n] = outer.reshape(len(moves), 9)
    return rows, linear


def _select(ops, stabilizer, candidates, onsite):
    """Minimize signed SCFs, then seed count and conditioning, over at most 511 subsets."""
    rows, linear = _direction_rows(ops, stabilizer, candidates, onsite)
    dim = 6 if onsite else 9
    costs = [len(s.samples) for s in candidates]
    best = (np.inf, np.inf, np.inf)
    chosen = None
    for size in range(1, len(candidates)+1):
        if size*len(stabilizer) < dim:
            continue
        for group in combinations(range(len(candidates)), size):
            cost = sum(costs[i] for i in group)
            if (cost, size) > best[:2]:
                continue
            indices = list(group)
            if onsite and np.linalg.matrix_rank(linear[indices].reshape(-1, 3), tol=1e-8) != 3:
                continue
            sv = np.linalg.svd(rows[indices].reshape(-1, 9), compute_uv=False)
            if sv[dim-1] < 1e-8:
                continue
            score = cost, size, sv[0]/sv[dim-1]
            if score < best:
                best, chosen = score, indices
    if chosen is None:
        raise ValueError("Incomplete span of two-displacement directions")
    return best, [candidates[i] for i in chosen]


def _weights(rows, rank):
    """Pseudoinverse in the small direction space. The electronic axes are spectators."""
    matrix = rows.reshape(-1, rows.shape[-1])
    if np.linalg.matrix_rank(matrix, tol=1e-8) != rank:
        raise ValueError("Incomplete image of two-displacement directions")
    return np.linalg.pinv(matrix, rcond=1e-10).T.reshape(rows.shape)


class DisplacementPlan:
    """Geometry and equilibrium band maps only. No displaced operators are cached."""

    def __init__(self, cell, q, partner, symmetry, *, directions=False):
        self.cell, self.q, self.partner = cell, q, partner
        self.reverse = np.ravel_multi_index((-cell.cells % cell.repeat).T, cell.repeat)
        self.ops = []
        self.targets = []
        self.axes = []
        self.sewing = {}
        self.directions = directions
        if symmetry or directions:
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

    def _cartesian_images(self, i, j, bonds):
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

    def stencil(self, pair, *, bonds=None):
        """One representative derivative and all its signed Cartesian images."""
        r, i, j = pair
        diagonal = r == 0 and i == j
        images = {pair: Image(None, [(*pair, 1.)], [(i, 1.)] if diagonal else [])}
        stabilizer = []
        if self.ops:
            if bonds is None:
                # A periodic bond stores the home site first, unlike the Hessian.
                key = j//3, i//3, tuple(self.cell.cells[r])
                bonds = bond_images(key, self.ops, self.cell.repeat, reverse=True)
            for dest, move, s, t in self._cartesian_images(i, j, bonds):
                if dest == pair:
                    stabilizer.append((move, s, t))
                elif self._unique(*dest) and dest not in images:
                    first = [(dest[1], s)] if diagonal else []
                    images[dest] = Image(move, [(*dest, s*t)], first)
        return Stencil(pair, _signs(diagonal, stabilizer), list(images.values()))

    def _representative(self, key, bonds):
        """Equivalent bonds can have different costs in a fixed Cartesian frame."""
        rep = self.cell.repeat
        best, selected = None, None
        covered = set()
        for pair in bonds:
            if pair in covered:
                continue
            images = bonds if pair == key else bond_images(pair, self.ops, rep, reverse=True)
            # A signed permutation of all three axes preserves every stencil cost.
            covered.update(k for k, moves in images.items()
                           if any(len(self.axes[m.operation]) == 3 for m in moves))
            a, b, cell = pair
            r = np.ravel_multi_index(cell, rep)
            onsite = a == b and r == 0
            candidates = [self.stencil((r, 3*b+i, 3*a+j), bonds={pair: images[pair]})
                          for i, j in np.ndindex(3, 3) if not onsite or i <= j]
            score, seeds = _select(self.ops, images[pair], candidates, onsite)
            if best is None or score < best:
                best, selected = score, (images, seeds, onsite)
        return selected

    def _tensor_stencils(self):
        """Solve only representative bonds. Stream each seed through its rotated dual rows."""
        rep = self.cell.repeat
        for key, orbit in bond_orbits(self.ops, rep, reverse=True):
            bonds, seeds, onsite = self._representative(key, orbit)
            images = [[] for _ in seeds]
            for (left, right, offset), moves in bonds.items():
                target = np.ravel_multi_index(offset, rep)
                pairs = [(3*right+i, 3*left+j) for i, j in np.ndindex(3, 3)
                         if self._unique(target, 3*right+i, 3*left+j)]
                if not pairs:
                    continue
                if onsite:
                    # The symmetrized outer product already includes the transpose.
                    moves = [move for move in moves if not move.swapped]
                rows, linear = _direction_rows(self.ops, moves, seeds, onsite)
                weights = _weights(rows, 6 if onsite else 9)
                first = _weights(linear, 3) if onsite else None
                for n, seed in enumerate(seeds):
                    for m, move in enumerate(moves):
                        w = weights[n, m].reshape(3, 3)
                        second = [(target, i, j, w[i % 3, j % 3]) for i, j in pairs
                                  if abs(w[i % 3, j % 3]) > 1e-12]
                        single = []
                        if onsite and seed.pair[1] == seed.pair[2]:
                            single = [(3*left+i, x) for i, x in enumerate(first[n, m]) if abs(x) > 1e-12]
                        if second or single:
                            images[n].append(Image(move, second, single))
            for seed, targets in zip(seeds, images):
                yield Stencil(seed.pair, seed.samples, targets)

    def __iter__(self):
        # For a group of signed permutations every row is already Cartesian.
        if self.directions and any(len(axes) != 3 for axes in self.axes):
            yield from self._tensor_stencils()
            return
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

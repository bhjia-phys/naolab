"""Scalar charge averages over disjoint real-grid orbits and distributed x slabs."""
import numpy as np

from .grid import grid_action

try:
    from _naolab_grid import GridGroups
except ModuleNotFoundError:
    GridGroups = None


def _labels(domain, operations):
    """Global minimum index in each local point's orbit, including translations."""
    mesh = np.asarray(domain.mesh)
    actions = [grid_action(mesh, op) for op in operations]
    # Independent axial translations generate a rectangular subgroup. Reducing
    # each IMAGE modulo its periods includes all its translated copies. Keep
    # oblique translations and fractional screw/glide shifts explicitly.
    period = mesh.copy()
    for linear, shift in actions:
        if np.array_equal(linear, np.eye(3)) and np.count_nonzero(shift % mesh) == 1:
            period = np.gcd(period, shift)
    unique = {}
    for linear, shift in actions:
        shift = shift % period
        unique[linear.tobytes(), shift.tobytes()] = linear, shift

    slab = domain.real_slice[0]
    x, y, z = np.arange(slab.start, slab.stop), np.arange(mesh[1]), np.arange(mesh[2])
    best = np.full((len(x)*len(y), len(z)), np.prod(mesh), dtype=np.intp)
    xy = np.stack([np.repeat(x, len(y)), np.tile(y, len(x))])
    for linear, shift in unique.values():
        if not linear[2, :2].any() and not linear[:2, 2].any():
            # The plane permutation is independent of z and vice versa.
            i, j = (linear[:2, :2] @ xy + shift[:2, None]) % period[:2, None]
            k = (linear[2, 2]*z + shift[2]) % period[2]
            plane = (i*mesh[1]+j)*mesh[2]
            np.minimum(best, plane[:, None]+k, out=best)
        else:
            # Bound the coordinate workspace when a rotation mixes all axes.
            width = max(1, (1 << 17)//len(z))
            for first in range(0, len(xy[0]), width):
                part = slice(first, first+width)
                plane = linear[:, :2] @ xy[:, part] + shift[:, None]
                dest = (plane[:, :, None] + linear[:, 2, None, None]*z) % period[:, None, None]
                np.minimum(best[part], np.ravel_multi_index(tuple(dest), mesh), out=best[part])
    return best.ravel()


class _SharedOrbits:
    """Exchange just one partial sum per remote orbit, followed by its mean."""
    def __init__(self, domain, keys, counts):
        self.comm = domain.comm
        self.shared = False
        if domain.size == 1:
            return
        planes = keys//np.prod(domain.mesh[1:])
        ranks = np.searchsorted([s.stop for s in domain.x], planes, side="right")
        # np.unique sorts the keys, hence remote records are already rank ordered.
        self.remote = np.flatnonzero(ranks != self.comm.rank)
        if not self.comm.allreduce(len(self.remote)):
            return
        self.shared = True
        self.send = np.bincount(ranks[self.remote], minlength=domain.size)
        self.recv = np.empty_like(self.send)
        self.comm.Alltoall(self.send, self.recv)
        incoming = self._exchange(keys[self.remote])
        self.owned = np.searchsorted(keys, incoming)
        if not np.array_equal(keys[self.owned], incoming):
            raise ValueError("Inconsistent distributed charge orbits")
        self.counts = counts.copy()
        np.add.at(self.counts, self.owned, self._exchange(counts[self.remote]))

    def _exchange(self, values, *, reverse=False):
        from mpi4py import MPI
        send, recv = (self.recv, self.send) if reverse else (self.send, self.recv)
        dtype = MPI.DOUBLE if values.dtype == np.float64 else MPI.INT64_T
        received = np.empty(recv.sum(), values.dtype)
        self.comm.Alltoallv([values, send, dtype], [received, recv, dtype])
        return received

    def average(self, sums):
        np.add.at(sums, self.owned, self._exchange(sums[self.remote]))
        sums /= self.counts
        sums[self.remote] = self._exchange(sums[self.owned], reverse=True)
        return sums


class ChargeOrbits:
    """Cache the scalar projection once per SCF. No per-operation routing tables."""
    def __init__(self, domain, operations):
        indices = _labels(domain, operations)
        if domain.size == 1:
            # Dense numbering costs one local mesh. Avoid sorting all grid points.
            bins = np.bincount(indices)
            keys = np.flatnonzero(bins)
            counts = bins[keys]
            bins[keys] = np.arange(len(keys))
            labels = bins[indices]
        else:
            # A global lookup table on every rank would defeat slab distribution.
            keys, labels, counts = np.unique(indices, return_inverse=True, return_counts=True)
        self.route = _SharedOrbits(domain, keys, counts)
        self.groups = None
        if GridGroups is not None:
            self.groups = GridGroups(labels, domain.workers)
        else:
            self.labels, self.counts = labels, counts

    def _project(self, field):
        if self.groups is not None:
            if not self.route.shared:
                return self.groups.average(field)
            sums = self.groups.sum(field)
            return self.groups.expand(self.route.average(sums))
        sums = np.bincount(self.labels, weights=field)
        means = self.route.average(sums) if self.route.shared else sums/self.counts
        return means[self.labels]

    def project(self, rho):
        fields = np.ascontiguousarray(rho).reshape(len(rho), -1)
        if len(fields) == 1:
            return self._project(fields[0]).reshape(rho.shape)
        return np.stack([self._project(field) for field in fields]).reshape(rho.shape)

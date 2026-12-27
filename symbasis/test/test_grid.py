"""Representative ownership, nonsymmorphic phases and potential back-projection."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from linalg.parallel import get_comm
from periodic.domain import GridDomain
from symbasis import charge
from symbasis.grid import GridOrbits


def reciprocal_average(field, ops):
    """Independent Fourier-space projection, with all discrete Fourier components."""
    mesh = field.shape
    h = np.indices(mesh).reshape(3, -1)
    f = np.fft.fftn(field)
    result = np.zeros(f.size, complex)
    for op in ops:
        source = (op.w.T @ h) % np.array(mesh)[:, None]
        phase = np.exp(-2j*np.pi*(op.t @ h))
        result += phase*f[tuple(source)]
    return np.fft.ifftn(result.reshape(mesh)/len(ops))


class ScalarCharge(unittest.TestCase):
    def check(self, mesh, operations):
        domain = GridDomain(mesh, get_comm())
        field = np.random.default_rng(42).normal(size=mesh)
        local = field[domain.real_slice][None]
        expected = reciprocal_average(field, operations)[domain.real_slice][None]
        for backend in (charge.GridGroups, None):
            with patch.object(charge, "GridGroups", backend):
                groups = charge.ChargeOrbits(domain, operations)
                result = groups.project(local)
                np.testing.assert_allclose(result, expected, atol=1.e-13, rtol=0.)
                np.testing.assert_allclose(groups.project(result), result, atol=1.e-14, rtol=0.)
                both = groups.project(np.concatenate((local, -local)))
                np.testing.assert_allclose(both, np.concatenate((result, -result)), atol=1.e-14)
        return groups

    def test_screw_and_subcell_translations(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        operations = [SimpleNamespace(w=np.linalg.matrix_power(rotation, n),
                                      t=np.array([x/2, y/2, n/4]))
                      for n, x, y in np.ndindex(4, 2, 2)]
        groups = self.check((34, 34, 32), operations)
        self.assertEqual(groups.route.shared, get_comm().size > 1)

    def test_glide_mixing_axes_and_local_mirror(self):
        identity = SimpleNamespace(w=np.eye(3, dtype=int), t=np.zeros(3))
        glide = SimpleNamespace(w=identity.w[::-1], t=np.array([0., .5, 0.]))
        self.check((17, 22, 17), [identity, glide])
        # Fixed points and pairs coexist. No point changes its x slab.
        mirror = SimpleNamespace(w=np.diag([1, -1, 1]), t=np.zeros(3))
        groups = self.check((17, 22, 19), [identity, mirror])
        self.assertFalse(groups.route.shared)

    def test_incommensurate_glide(self):
        # A half translation on an odd grid has no exact point permutation.
        glide = SimpleNamespace(w=np.diag([-1, 1, 1]), t=np.array([0., .5, 0.]))
        with self.assertRaisesRegex(ValueError, "preserving the FFT grid"):
            charge.ChargeOrbits(GridDomain((16, 15, 16), get_comm()), [glide])

    def test_skew_cell_mirror(self):
        # LiRh in a primitive cell. Even with t=0 the mirror x'=-x+z
        # requires Nx/Nz to be integral, while Ny is unrestricted.
        identity = SimpleNamespace(w=np.eye(3, dtype=int), t=np.zeros(3))
        mirror = SimpleNamespace(w=np.array([[-1, 0, 1], [0, 1, 0], [0, 0, 1]]), t=np.zeros(3))
        ops = [identity, mirror]
        with self.assertRaisesRegex(ValueError, "preserving the FFT grid"):
            charge.ChargeOrbits(GridDomain((15, 25, 27), get_comm()), ops)
        self.check((27, 25, 27), ops)
        self.check((30, 25, 15), ops)


class GridRepresentatives(unittest.TestCase):
    def test_glide(self):
        comm = get_comm()
        mesh = (36, 36, 18)
        domain = GridDomain(mesh, comm)
        operations = [
            SimpleNamespace(anti=False, w=np.eye(3, dtype=int), t=np.zeros(3)),
            SimpleNamespace(anti=False, w=np.diag([-1, 1, 1]), t=np.array([0., .5, 0.])),
        ]
        q = np.array([0., .25, 0.])
        orbits = GridOrbits(domain, operations, q)
        self.assertEqual(orbits.count, np.prod(mesh)//2)
        if comm.size == 2:
            # Taking the first x index would put 35 out of 36 parts on rank zero.
            self.assertLess(orbits.max_local, .55*orbits.count)
        x, y, z = np.indices(mesh)[:, domain.real_slice[0]]
        field = ((1+np.cos(2*np.pi*x/mesh[0])) * np.exp(2j*np.pi*q[1]*y/mesh[1])).ravel()
        weights = orbits.weights(np.array([1., np.exp(-1j*np.pi*q[1])])[:, None, None])
        samples = field[orbits.points][None]
        actual = orbits.expand(samples, weights)
        np.testing.assert_allclose(actual, field, atol=1.e-13)
        potential = (z+1j*x).ravel()
        back = orbits.adjoint(potential, weights)
        np.testing.assert_allclose(domain.sum(np.vdot(samples.T, back)),
                                   domain.sum(np.vdot(field, potential)), rtol=1.e-12)
        # Each glide pair supplies exactly one field value in each return column.
        lifted = orbits.by_move(np.ones((len(field), 1)))
        np.testing.assert_array_equal(lifted, np.ones_like(lifted))

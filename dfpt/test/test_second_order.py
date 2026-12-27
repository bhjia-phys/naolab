"""Fixed-orbital finite differences and two-phonon normalization."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import physical_constants

from ao.test.sampled import density_pair, project_field, sample_bloch
from dfpt import run, second_order
from dfpt.ground import GroundState
from dfpt.response import WaveVector
from dfpt.second_order import FiniteDisplacements, calculate, project_modes
from dft import run_scf


class SecondOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
        cls.state = run_scf(case)
        cls.g = GroundState.from_scf(cls.state)

    def test_tiled_basis_motion(self):
        g = self.g
        self.assertFalse(hasattr(g, "grad"))
        chi, grad, dv = sample_bloch(g.grid.integrator, g.k, g.grid.npoints, gradients=True)
        wave = WaveVector(g, g.k[1])
        density, ket = wave._basis_motion
        self.assertFalse(hasattr(g, "chi"))
        for atom, axis in np.ndindex(len(g.sites), 3):
            mask = g.ints.atoms == atom
            eta = -grad[:, axis]*mask
            ref = np.zeros(chi.shape[1], complex)
            for k, K in enumerate(wave.partner):
                ref += g.weights[k]*(density_pair(eta[K], g.p[k], chi[k])
                                    + density_pair(chi[K], g.p[K], eta[k]))
                np.testing.assert_allclose(ket[0, k, axis]*mask,
                                           project_field(chi[k], g.v, eta[k], dv), atol=1e-13)
            np.testing.assert_allclose(density[0, atom, axis], ref, atol=1e-13)

    def test_translated_derivatives(self):
        # A local field in cell R depends on coordinates in cells R and R+1.
        # q and q' need not be opposite. Use shuffled grids, including a Gamma-only phonon mesh.
        g = self.g
        for q in (g.k[[1, 2, 0]], np.array([[.5, 0, 0], [0, 0, 0]]), np.zeros((1, 3), int)):
            k = q if len(q) == 2 else g.k
            with patch.multiple(g, k=k, weights=np.full(len(k), 1/len(k))):
                fd = FiniteDisplacements(g, q)

            def potential(u):
                x, y = u[:, 0, 0], u[:, 1, 0]
                z = np.roll(x, -1)
                local = 2*x + 1.5*x**2 + y*z + 2*x*z
                return (fd.phase.conj() @ local)[:, None, None, None]*np.ones((3, 2, 2))

            with patch.object(fd, "potential_change", potential):
                second, first = fd.cartesian()
            z = np.exp(2j*np.pi*q[:, 0])
            np.testing.assert_allclose(first[:, 0], 2., atol=1e-12)
            np.testing.assert_allclose(second[:, :, 0, 0, 0, 0, 0], 3+2*(z[:, None]+z[None, :]), atol=1e-12)
            np.testing.assert_allclose(second[:, :, 0, 3, 1, 0, 1], np.tile(z[:, None], (1, len(q))), atol=1e-12)
            np.testing.assert_allclose(second, second.transpose(1, 0, 3, 2, 4, 5, 6), atol=1e-12)

    @unittest.skipUnless(find_spec("spglib"), "needs space-group operations")
    def test_cached_representatives(self):
        # Fill only independent groups, then project onto different final states
        # and change the transfer order, without repeating the SCFs.
        g = self.g
        order = [2, 0, 1]
        rng = np.random.default_rng(42)
        shape = (3, *g.e.shape, g.e.shape[-1])

        def sample(u):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)

        with TemporaryDirectory() as folder:
            opts = dict(cache_dir=folder, symmetry_directions=True)
            fd = FiniteDisplacements(g, g.k, **opts)
            with patch.object(fd, "potential_change", side_effect=sample) as solve, \
                    patch.object(fd, "_accumulate", side_effect=AssertionError("dense Hessian")):
                fd.populate_cache()
            self.assertEqual(solve.call_count, fd.planned_scf_count-1)
            self.assertEqual(len(list(fd.cache.path.glob("r*.npz"))), len(list(fd.plan)))

            shifted = g.k[order].copy()
            shifted[0, 0] += 1
            rotated = FiniteDisplacements(g, shifted, **opts)
            with patch.object(FiniteDisplacements, "potential_change", side_effect=AssertionError("SCF")):
                second, first = fd.cartesian()
                d2, d1 = rotated.cartesian()
                self.assertEqual(rotated.cached_samples, solve.call_count)
                np.testing.assert_allclose(d2, second[order][:, order], atol=1e-10)
                np.testing.assert_allclose(d1, first[order], atol=1e-10)
                w2 = np.ones((3, 6))
                eigen = np.broadcast_to(np.eye(6), (3, 6, 6))
                valid = w2 > 0
                for band in range(2):
                    def project(t, block):
                        return block[:, band, band]
                    actual = rotated.projected_modes(project, (3,), w2, eigen, valid)
                    expected = project_modes(d2[..., band, band], g.masses, w2, eigen, valid)
                    np.testing.assert_allclose(actual, expected, atol=1e-10)

            # A damaged file only invalidates its own signed group.
            target = next(iter(fd.plan))
            (fd.cache.path/"r0-i0-j0.npz").write_bytes(b"truncated")
            with self.assertWarnsRegex(RuntimeWarning, "invalid displacement cache"), \
                    patch.object(fd, "potential_change", side_effect=sample) as solve:
                fd.populate_cache()
            self.assertEqual(solve.call_count, len(target.samples))

    def test_mixed_group_interrupt_and_input_changes(self):
        g = self.g
        values = [np.full((3, 3, 2, 2), x, complex) for x in (1, 8, 3, 4)]
        pair = (1, 0, 3)
        with TemporaryDirectory() as folder:
            fd = FiniteDisplacements(g, g.k, cache_dir=folder)
            with patch.object(fd, "potential_change", side_effect=[*values[:2], RuntimeError("stop")]), \
                    self.assertRaisesRegex(RuntimeError, "stop"):
                fd.derivative(*pair)
            # A failed write must leave the preceding two samples readable.
            with patch.object(fd, "potential_change", return_value=values[2]), \
                    patch("abacus_io.output.np.savez_compressed", side_effect=OSError("disk full")), \
                    self.assertRaisesRegex(OSError, "disk full"):
                fd.derivative(*pair)
            resume = FiniteDisplacements(g, g.k, maxiter=200, cache_dir=folder)
            with patch.object(resume, "potential_change", side_effect=values[2:]):
                actual, first = resume.derivative(*pair)
            self.assertIsNone(first)
            self.assertEqual(resume.cached_samples, 2)
            np.testing.assert_allclose(actual, 2./(4*fd.step**2))

            for option in (dict(step=.001), dict(scf_tol=1e-8), dict(scf_symmetry=True)):
                other = FiniteDisplacements(g, g.k, cache_dir=folder, **option)
                self.assertNotEqual(other.cache.path, fd.cache.path)
            with patch.object(g, "c", g.c*1j):
                other = FiniteDisplacements(g, g.k, cache_dir=folder)
                self.assertNotEqual(other.cache.path, fd.cache.path)
            with self.assertRaisesRegex(ValueError, "cache_dir"):
                FiniteDisplacements(g, g.k).populate_cache()

    def test_cache_only_cli_then_full_output(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path/"gs.npz", **self.state)
            np.savez(path/"q.npz", **run.calculate(self.g, np.zeros(3)))
            args = ["dfpt.second_order", str(path/"gs.npz"), str(path/"q.npz"),
                    "--cache-dir", str(path/"cache")]
            value = np.ones((1, *self.g.e.shape, self.g.e.shape[-1]), complex)
            with patch("sys.argv", args), patch.object(FiniteDisplacements, "potential_change",
                                                      return_value=value) as solve, \
                    patch.object(FiniteDisplacements, "cartesian", side_effect=AssertionError("dense Hessian")):
                second_order.main()
            self.assertEqual(solve.call_count, 72)
            args.extend(["--scf-nmax", "200", "--output", str(path/"second.npz")])
            with patch("sys.argv", args), patch.object(FiniteDisplacements, "potential_change",
                                                      side_effect=AssertionError("SCF")):
                second_order.main()
            with np.load(path/"second.npz") as result:
                self.assertEqual(result["scf_count"], 0)
                self.assertEqual(result["cached_samples"], 72)
                self.assertEqual(result["g2_Ry"].shape, (1, 1, 6, 6, 3, 2, 2))

    @unittest.skipUnless(find_spec("spglib"), "needs space-group operations")
    def test_signed_displacements(self):
        # Inversion exchanges the two sites and reverses the neighbor offset.
        # Local potentials on the sites transform into the chosen complex KS gauge.
        g = self.g
        q = g.k[[1, 2, 0]]
        phase = np.random.default_rng(72).normal(size=g.e.shape)
        with patch.object(g, "c", g.c*np.exp(1j*phase[:, None])):
            full = FiniteDisplacements(g, q)
            reduced = FiniteDisplacements(g, q, symmetry=True)

            def potential(u):
                x, y = u[:, 0], u[:, 1]
                field = np.stack([x[:, 0], -y[:, 0]], axis=1) + (u**2).sum(axis=2)
                field[:, 0] += (x*np.roll(y, -1, axis=0)).sum(axis=1)
                field[:, 1] += (y*np.roll(x, 1, axis=0)).sum(axis=1)
                field[:, 0] += x[:, 0]*np.roll(x[:, 0], 1)
                field[:, 1] += y[:, 0]*np.roll(y[:, 0], -1)
                v = full.phase.conj() @ field
                return g.c[full.partner].conj().swapaxes(-1, -2) @ (v[:, None, :, None]*g.c)

            for fd, count in ((full, 217), (reduced, 42)):
                with patch.object(fd, "potential_change", side_effect=potential) as apply:
                    result = fd.cartesian()
                self.assertEqual(fd.planned_scf_count, count)
                self.assertEqual(apply.call_count, count-1)
                if fd is full:
                    ref = result
                else:
                    for actual, expected in zip(result, ref):
                        np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=0)
            with patch.object(g, "nspin", 2), self.assertRaisesRegex(ValueError, "nspin=1"):
                FiniteDisplacements(g, q, symmetry=True)

    def test_complex_modes(self):
        rng = np.random.default_rng(8)
        e = np.linalg.qr(rng.normal(size=(2, 3, 3))+1j*rng.normal(size=(2, 3, 3)))[0]
        w = np.array([[.01, .02, .03], [.03, .04, 0.]])
        d2 = rng.normal(size=(2, 2, 3, 3, 2, 4, 3, 3))
        g2 = project_modes(d2, [2.], w**2, e, w > 0)
        mass = 2*physical_constants["atomic mass constant"][0]/physical_constants["electron mass"][0]
        for i, j, a, b in np.ndindex(2, 2, 3, 3):
            if w[i, a]*w[j, b] == 0:
                np.testing.assert_array_equal(g2[i, j, a, b], 0.)
            else:
                ref = sum(e[i, x, a]*e[j, y, b]*d2[i, j, x, y] for x, y in np.ndindex(3, 3))
                ref /= 4*mass*np.sqrt(w[i, a]*w[j, b])
                np.testing.assert_allclose(g2[i, j, a, b], ref, atol=1e-14)

    def test_displaced_h2(self):
        g = self.g
        fd = FiniteDisplacements(g, g.k, step=.002)
        second, first = fd.derivative(0, 0, 0)
        self.assertFalse(hasattr(g, "chi"))
        self.assertEqual(fd.scf_count, 3)
        self.assertGreater(np.max(abs(second)), .1)
        for t, q in enumerate(g.k):
            ref = WaveVector(g, q).solve(0, 0).D
            np.testing.assert_allclose(first[t], ref, atol=3e-6, rtol=0)
            reverse = second[-t, fd.partner[t]].conj().swapaxes(-1, -2)
            np.testing.assert_allclose(second[t], reverse, atol=1e-9)
        # Translate the entire perturbation. Both the local field and every KB
        # centre must acquire the same electronic Fourier phase.
        u = np.zeros_like(fd.sites)
        u[1, 0, 0] = fd.step
        change = fd.potential_change(u)
        expected = fd.step*first + .5*fd.step**2*second
        np.testing.assert_allclose(change, fd.phase[:, 1, None, None, None].conj()*expected,
                                   atol=1e-10, rtol=0)

    def test_repeated_projector_shift(self):
        g = self.g
        fd = FiniteDisplacements(g, g.k)
        # Isolate the additive nonlocal projector contribution. The screened
        # field in a real displaced SCF is not additive.
        local = np.zeros((len(g.k), g.nchannels, g.grid.npoints))
        u = np.zeros_like(fd.sites)
        u[0, 0, 0] = fd.step
        with patch.object(fd, "_potentials", return_value=(local, None)):
            one = fd.potential_change(u)
            u[1] = u[0]
            with patch.object(fd, "_overlap", wraps=fd._overlap) as overlap:
                two = fd.potential_change(u)
            self.assertEqual(overlap.call_count, 1)
            np.testing.assert_allclose(two, (1+fd.phase[:, 1].conj())[:, None, None, None]*one,
                                       atol=1.e-12, rtol=0.)

    def test_invalid_mesh(self):
        for q in (self.g.k[:2], self.g.k[[0, 0, 0]], [[.5, 0, 0]], []):
            with self.assertRaises(ValueError):
                FiniteDisplacements(self.g, q)
        with self.assertRaisesRegex(ValueError, "max_cells"):
            FiniteDisplacements(self.g, self.g.k, max_cells=2)
        with self.assertRaisesRegex(ValueError, "partner"):
            FiniteDisplacements(self.g, [[0., 0., 0.], [.5, 0., 0.]])
        with self.assertRaises(ValueError):
            calculate(self.g, [])


if __name__ == "__main__":
    unittest.main()

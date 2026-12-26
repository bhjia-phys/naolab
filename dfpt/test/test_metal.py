"""Metallic fractional-occupation DFPT, PBEsol, and Eliashberg EPC regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import block_diag, eigh

from ao.spinor import spin_diagonal
from bloch import FourierGrid
from dfpt.epc import allen_dynes_tc, eliashberg_spectrum, mode_linewidths, write_isome_alpha2f
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector, metallic_sternheimer
from dfpt.run import calculate, calculate_many
from dft import run_scf
from dft.src.occupations import occupations, profile_derivative
from xc.fields import LocalXC


ROOT = Path(__file__).resolve().parents[2]


def _write_metallic_h3(case, *, functional="pbesol", smearing="gauss", sigma=0.06,
                       nspin=1, nupdown=0.0, shift_atom0=0.0):
    case.mkdir(parents=True, exist_ok=True)
    orb_dir = (ROOT / "tests/PP_ORB").resolve()
    controls = [
        "INPUT_PARAMETERS",
        "calculation scf",
        "basis_type lcao",
        "symmetry -1",
        "gamma_only 0",
        f"nspin {nspin}",
        f"nbands 3",
        f"dft_functional {functional}",
        f"smearing_method {smearing}",
        f"smearing_sigma {sigma}",
        "ecutwfc 35",
        "nx 36",
        "ny 36",
        "nz 36",
        "scf_thr 1e-12",
        "scf_nmax 120",
        "mixing_beta 0.4",
        f"pseudo_dir {orb_dir}",
        f"orbital_dir {orb_dir}",
    ]
    if nspin == 2 and nupdown:
        controls.append(f"nupdown {nupdown}")
    (case / "INPUT").write_text("\n".join(controls) + "\n")
    (case / "KPT").write_bytes((ROOT / "dft/examples/h3/KPT").read_bytes())
    mags = (" mag 0.2", " mag -0.2", " mag 0.9") if nspin == 2 else ("", "", "")
    (case / "STRU").write_text(
        "ATOMIC_SPECIES\nH 1.00794 H_ONCV_PBE-1.0.upf\n\n"
        "NUMERICAL_ORBITAL\nH_gga_6au_60Ry_1s.orb\n\n"
        "LATTICE_CONSTANT\n1.0\n\nLATTICE_VECTORS\n8 0 0\n0 8 0\n0 0 8\n\n"
        "ATOMIC_POSITIONS\nCartesian\nH\n0\n3\n"
        f"{2.5 + shift_atom0:.12f} 4.0 4.0 1 1 1{mags[0]}\n"
        f"3.95 4.0 4.0 1 1 1{mags[1]}\n"
        f"6.2 4.0 4.0 1 1 1{mags[2]}\n"
    )


class MetallicDFPTTest(unittest.TestCase):
    def test_pbesol_xc_jacobian(self):
        fft = FourierGrid((8,) * 3, np.eye(3) * 5.0, 12.0, np.zeros(3))
        rng = np.random.default_rng(2026)
        for nspin in (1, 2):
            rho = rng.uniform(0.06, 0.18, (nspin, 8, 8, 8))
            dn = rng.normal(size=rho.shape) * 0.04
            xc = LocalXC(rho, fft, "pbesol", response=True)
            step = 1e-5
            plus = LocalXC(rho + step * dn, fft, "pbesol")
            minus = LocalXC(rho - step * dn, fft, "pbesol")
            np.testing.assert_allclose(xc.apply(dn, fft), (plus.v - minus.v) / (2 * step), atol=1e-8)
            de = (np.sum(plus.eps * (rho + step * dn)) - np.sum(minus.eps * (rho - step * dn))) / (2 * step)
            self.assertAlmostEqual(de, float(np.sum(xc.v * dn)), places=7)

    def test_frechet_metallic_sternheimer_all_smearings_q_and_gamma(self):
        rng = np.random.default_rng(73)

        def rand():
            return rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))

        # Include exact degeneracy right on the Fermi surface and close levels.
        energies = np.array([[-0.8, -0.1, -0.1, 0.45], [-0.65, -0.10000001, -0.1, 0.35]])
        weights = np.array([0.5, 0.5])
        ne = 4.0
        width = 0.08
        s0, h0, coeff = [], [], []
        for ek in energies:
            b = rand()
            sk = np.eye(4) + (b.conj().T @ b) / 8.0
            q, _ = np.linalg.qr(rand())
            ck = np.linalg.solve(np.linalg.cholesky(sk).conj().T, q)
            s0.append(sk)
            h0.append(sk @ (ck * ek) @ ck.conj().T @ sk)
            coeff.append(ck)
        s0, h0, coeff = map(np.asarray, (s0, h0, coeff))

        # 1. Finite-q off-diagonal perturbation between k=0 and k=1 (dmu = 0).
        dk, ds = rand(), rand() / 5.0
        h1_q = np.array([dk, dk.conj().T])
        s1_q = np.array([ds, ds.conj().T])

        def fold_q(a, b, z):
            return block_diag(*a) + z * np.block([[np.zeros((4, 4)), b.conj().T], [b, np.zeros((4, 4))]])

        # 2. Gamma-point Hermitian perturbation on both k points (nonzero dmu != 0).
        h1_g = np.array([(a := rand()) + a.conj().T for _ in range(2)]) / 2.0
        s1_g = np.array([(a := rand()) + a.conj().T for _ in range(2)]) / 10.0

        step = 1e-5
        for method in ("fd", "gauss", "mp", "mp2", "mv"):
            occ, mu, _ = occupations(energies, weights, ne, method, width, degeneracy=2)
            f_tilde = occ / 2.0
            df_de = -profile_derivative((mu - energies) / width, method) / width
            p0 = np.einsum("kn,kan,kbn->kab", occ, coeff, coeff.conj())
            w0 = np.einsum("kn,kan,kbn->kab", occ * energies, coeff, coeff.conj())
            ch = SimpleNamespace(
                metallic=True, smearing=method, width=width, mu=mu, degeneracy=2,
                c=coeff, e=energies, f_tilde=f_tilde, df_de=df_de,
                p=p0, w=w0, h=h0, ints=SimpleNamespace(s=s0),
            )

            dp_q, dw_q, res_q = metallic_sternheimer(ch, [1, 0], h1_q, s1_q, check_residual=True)
            self.assertLess(res_q, 2e-13, msg=method)

            def super_projectors(z):
                ez, cz = eigh(fold_q(h0, dk, z), fold_q(s0, ds, z))
                occz, _, _ = occupations(ez[None], np.array([1.0]), 2 * ne, method, width, degeneracy=2)
                fz = occz[0]
                return (cz * fz) @ cz.conj().T, (cz * (fz * ez)) @ cz.conj().T

            p_plus, w_plus = super_projectors(step)
            p_minus, w_minus = super_projectors(-step)
            fd_p = (p_plus - p_minus) / (2 * step)
            fd_w = (w_plus - w_minus) / (2 * step)
            np.testing.assert_allclose(dp_q[0], fd_p[4:, :4], atol=2e-8, rtol=1e-7, err_msg=method)
            np.testing.assert_allclose(dp_q[1], fd_p[:4, 4:], atol=2e-8, rtol=1e-7, err_msg=method)
            np.testing.assert_allclose(dw_q[0], fd_w[4:, :4], atol=2e-8, rtol=1e-7, err_msg=method)
            np.testing.assert_allclose(dw_q[1], fd_w[:4, 4:], atol=2e-8, rtol=1e-7, err_msg=method)

            # Gamma test with self-consistent chemical-potential shift dmu != 0.
            de = np.einsum("kan,kab,kbn->kn", coeff.conj(), h1_g, coeff).real - (
                energies * np.einsum("kan,kab,kbn->kn", coeff.conj(), s1_g, coeff).real
            )
            dmu = float(np.sum(weights[:, None] * df_de * de) / np.sum(weights[:, None] * df_de))
            self.assertGreater(abs(dmu), 1e-2, msg=method)
            dp_g, dw_g, res_g = metallic_sternheimer(ch, [0, 1], h1_g, s1_g, dmu=dmu, check_residual=True)
            self.assertLess(res_g, 2e-13, msg=method)

            def gamma_state(z):
                ez, cz = zip(*(eigh(h0[k] + z * h1_g[k], s0[k] + z * s1_g[k]) for k in range(2)))
                ez, cz = np.asarray(ez), np.asarray(cz)
                occz, muz, _ = occupations(ez, weights, ne, method, width, degeneracy=2)
                pz = np.einsum("kn,kan,kbn->kab", occz, cz, cz.conj())
                wz = np.einsum("kn,kan,kbn->kab", occz * ez, cz, cz.conj())
                return pz, wz, muz

            gp1, gw1, mu1 = gamma_state(step)
            gp2, gw2, mu2 = gamma_state(-step)
            self.assertAlmostEqual(dmu, (mu1 - mu2) / (2 * step), places=7, msg=method)
            np.testing.assert_allclose(dp_g, (gp1 - gp2) / (2 * step), atol=2e-8, rtol=1e-7, err_msg=method)
            np.testing.assert_allclose(dw_g, (gw1 - gw2) / (2 * step), atol=2e-8, rtol=1e-7, err_msg=method)

    def test_gamma_metallic_dfpt_vs_displaced_scf_pbesol_and_spin(self):
        step = 1e-4
        for smearing in ("gauss", "mv", "fd"):
            with TemporaryDirectory() as tmp:
                base = Path(tmp) / "eq"
                _write_metallic_h3(base, functional="pbesol", smearing=smearing, sigma=0.06, nspin=1)
                scf0 = run_scf(base, forces=True)
                self.assertTrue(scf0["converged"])
                ground = GroundState.from_scf(scf0)
                self.assertTrue(ground.metallic)
                wave = WaveVector(ground, [0.0, 0.0, 0.0])
                resp = wave.solve(0, 0, tol=1e-11)
                self.assertGreater(abs(resp.dmu), 1e-3, msg=f"Expected nonzero dmu for {smearing}")
                column = ForceResponse(wave).column(0, 0, resp, step)

                def displaced(shift):
                    dcase = Path(tmp) / f"disp_{shift:+.1e}"
                    _write_metallic_h3(dcase, functional="pbesol", smearing=smearing, sigma=0.06,
                                       nspin=1, shift_atom0=shift)
                    st = run_scf(dcase, forces=True)
                    self.assertTrue(st["converged"])
                    gs = GroundState.from_scf(st)
                    return (gs.p, gs.w, float(st["fermi_Ry"]),
                            st["eigenvalues_Ry"] - float(st["fermi_Ry"]),
                            st["forces_Ry_per_bohr"].ravel())

                p1, w1, mu1, xi1, f1 = displaced(step)
                p2, w2, mu2, xi2, f2 = displaced(-step)
                self.assertAlmostEqual(float(np.real(resp.dmu)), (mu1 - mu2) / (2 * step), delta=2e-6, msg=smearing)
                np.testing.assert_allclose(resp.dp, (p1 - p2) / (2 * step), atol=5e-7, rtol=0, err_msg=smearing)
                np.testing.assert_allclose(resp.dw, (w1 - w2) / (2 * step), atol=5e-7, rtol=0, err_msg=smearing)
                dxi_analytic = np.diagonal(resp.D_pulay, axis1=-2, axis2=-1).real - float(np.real(resp.dmu))
                np.testing.assert_allclose(dxi_analytic, (xi1 - xi2) / (2 * step), atol=2e-6, rtol=0, err_msg=smearing)
                np.testing.assert_allclose(column.real, -(f1 - f2) / (2 * step), atol=1e-6, rtol=0, err_msg=smearing)

        # Unconstrained collinear ferromagnetic metal (nspin=2, nupdown=0 -> shared Fermi & spin charge transfer).
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "spin_eq"
            _write_metallic_h3(base, functional="pbesol", smearing="gauss", sigma=0.06, nspin=2, nupdown=0.0)
            scf_spin = run_scf(base, forces=True)
            self.assertTrue(scf_spin["converged"])
            self.assertGreater(abs(scf_spin["magnetization"]), 0.1)
            g_spin = GroundState.from_scf(scf_spin)
            wave_spin = WaveVector(g_spin, [0.0, 0.0, 0.0])
            resp_spin = wave_spin.solve(0, 0, tol=1e-11)
            col_spin = ForceResponse(wave_spin).column(0, 0, resp_spin, step)

            forces = []
            mus = []
            for sign in (1, -1):
                dcase = Path(tmp) / f"spin_{sign:+d}"
                _write_metallic_h3(dcase, functional="pbesol", smearing="gauss", sigma=0.06,
                                   nspin=2, nupdown=0.0, shift_atom0=sign * step)
                st = run_scf(dcase, forces=True)
                self.assertTrue(st["converged"])
                forces.append(st["forces_Ry_per_bohr"].ravel())
                mus.append(float(st["fermi_Ry"]))
            self.assertAlmostEqual(float(np.real(resp_spin.dmu[0])), (mus[0] - mus[1]) / (2 * step), delta=3e-6)
            np.testing.assert_allclose(col_spin.real, -(forces[0] - forces[1]) / (2 * step), atol=2e-6, rtol=0)

    def test_finite_q_metallic_dfpt_vs_supercell_scf_and_epc_invariance(self):
        step = 1e-4
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "eq_q"
            _write_metallic_h3(base, functional="pbe", smearing="gauss", sigma=0.07, nspin=1)
            scf_scalar = run_scf(base, forces=True)
            g_scalar = GroundState.from_scf(scf_scalar)
            q = [1 / 3, 0.0, 0.0]
            res_scalar = calculate(g_scalar, q, tol=1e-11, force_step=step)
            self.assertLess(res_scalar["hermiticity_error"], 1e-6)

            # Compare column 0 (atom 0, x) against a 3x1x1 cosine-displaced metallic supercell SCF.
            cells = np.arange(3)
            phase = np.exp(-2j * np.pi * cells / 3.0)
            orb_dir = (ROOT / "tests/PP_ORB").resolve()

            def supercell_forces(amp):
                sc = Path(tmp) / f"sc_{amp:+.1e}"
                sc.mkdir(parents=True, exist_ok=True)
                (sc / "INPUT").write_text(
                    "INPUT_PARAMETERS\ncalculation scf\nbasis_type lcao\nsymmetry -1\ngamma_only 0\n"
                    "nspin 1\nnbands 9\ndft_functional pbe\nsmearing_method gauss\nsmearing_sigma 0.07\n"
                    "ecutwfc 35\nnx 108\nny 36\nnz 36\nscf_thr 1e-12\nscf_nmax 140\nmixing_beta 0.4\n"
                    f"pseudo_dir {orb_dir}\norbital_dir {orb_dir}\n"
                )
                (sc / "KPT").write_text("K_POINTS\n1\nDirect\n0 0 0 1\n")
                sites = (g_scalar.sites[None, :, :] + np.outer(cells, g_scalar.lattice[0])[:, None, :]).reshape(9, 3)
                sites[0::3, 0] += amp * np.cos(2 * np.pi * cells / 3.0)
                (sc / "STRU").write_text(
                    "ATOMIC_SPECIES\nH 1.00794 H_ONCV_PBE-1.0.upf\n\n"
                    "NUMERICAL_ORBITAL\nH_gga_6au_60Ry_1s.orb\n\n"
                    "LATTICE_CONSTANT\n1.0\n\nLATTICE_VECTORS\n24 0 0\n0 8 0\n0 0 8\n\n"
                    "ATOMIC_POSITIONS\nCartesian\nH\n0\n9\n"
                    + "".join(f"{r[0]:.12f} {r[1]:.12f} {r[2]:.12f} 1 1 1\n" for r in sites)
                )
                st = run_scf(sc, forces=True)
                self.assertTrue(st["converged"])
                return st["forces_Ry_per_bohr"].reshape(3, 9)

            f_plus = supercell_forces(step)
            f_minus = supercell_forces(-step)
            df_q = -(2.0 / 3.0) * (phase @ ((f_plus - f_minus) / (2 * step)))
            np.testing.assert_allclose(res_scalar["phi_raw_Ry_per_bohr2"][:, 0], df_q, atol=2e-6, rtol=0)

            # Check nspin=1 vs nspin=2 paramagnetic vs nspin=4 spinor invariance of DFPT and EPC linewidths/alpha2F
            # using LDA (where scalar and collinear Libxc share identical vacuum thresholds).
            p_lda1 = Path(tmp) / "eq_lda1"
            _write_metallic_h3(p_lda1, functional="lda", smearing="gauss", sigma=0.07, nspin=1)
            scf_lda1 = run_scf(p_lda1)
            res_lda1 = calculate(GroundState.from_scf(scf_lda1), q, tol=1e-10, force_step=step)

            p_spin2 = Path(tmp) / "eq_spin2"
            _write_metallic_h3(p_spin2, functional="lda", smearing="gauss", sigma=0.07, nspin=2, nupdown=0.0)
            (p_spin2 / "STRU").write_text((p_lda1 / "STRU").read_text())
            scf_spin2 = run_scf(p_spin2)
            res_spin2 = calculate(GroundState.from_scf(scf_spin2), q, tol=1e-10, force_step=step)

            c = scf_lda1["coefficients"]
            nk, nao, nb = c.shape
            rng = np.random.default_rng(314)
            u, _ = np.linalg.qr(rng.normal(size=(nk, nb, 2, 2)) + 1j * rng.normal(size=(nk, nb, 2, 2)))
            spinors = np.einsum("kab,kbst->ksabt", c, u).reshape(nk, 2, nao, 2 * nb)
            scf_spin4 = dict(
                scf_lda1, nspin=4, coefficients=spinors,
                occupations=scf_lda1["occupations"].repeat(2, axis=1) / 2.0,
                eigenvalues_Ry=scf_lda1["eigenvalues_Ry"].repeat(2, axis=1),
            )
            res_spin4 = calculate(GroundState.from_scf(scf_spin4), q, tol=1e-10, force_step=step)

            lw1 = mode_linewidths(res_lda1, width_Ry=0.06, method="gauss", vertex="pulay")
            lw2 = mode_linewidths(res_spin2, width_Ry=0.06, method="gauss", vertex="pulay")
            lw4 = mode_linewidths(res_spin4, width_Ry=0.06, method="gauss", vertex="pulay")
            self.assertAlmostEqual(lw1["dos_per_spin_eV"], lw2["dos_per_spin_eV"], places=7)
            self.assertAlmostEqual(lw1["dos_per_spin_eV"], lw4["dos_per_spin_eV"], places=9)
            np.testing.assert_allclose(lw1["omega_meV"], lw2["omega_meV"], atol=1e-5)
            np.testing.assert_allclose(lw1["omega_meV"], lw4["omega_meV"], atol=1e-6)
            np.testing.assert_allclose(lw1["gamma_double_meV"], lw2["gamma_double_meV"], atol=1e-5)
            np.testing.assert_allclose(lw1["gamma_double_meV"], lw4["gamma_double_meV"], atol=1e-6)
            np.testing.assert_allclose(lw1["gamma_single_meV"], lw2["gamma_single_meV"], atol=1e-5)
            np.testing.assert_allclose(lw1["gamma_single_meV"], lw4["gamma_single_meV"], atol=1e-6)

            # Verify alpha2F spectral integral and Allen-Dynes export.
            gamma_res = calculate(g_scalar, [0.0, 0.0, 0.0], tol=1e-10, force_step=step)
            minus_q_res = calculate(g_scalar, [-1 / 3, 0.0, 0.0], tol=1e-10, force_step=step)
            # Filter to positive modes for spectral integration check.
            spec = eliashberg_spectrum([gamma_res, res_scalar, minus_q_res], e_broadening_Ry=0.06,
                                       ph_broadening_meV=0.5, nomega=1201, mu_star=0.10)
            if spec["lambda_discrete"] > 0:
                self.assertAlmostEqual(spec["lambda_integrated"], spec["lambda_discrete"],
                                       delta=0.01 * max(1.0, spec["lambda_discrete"]))
            a2f_path = Path(tmp) / "isome/alpha2f.dat"
            write_isome_alpha2f(spec, a2f_path)
            table = np.loadtxt(a2f_path)
            self.assertEqual(table.shape, (1201, 2))
            self.assertEqual(table[0, 0], 0.0)
            self.assertEqual(table[0, 1], 0.0)
            tc = allen_dynes_tc(1.2887, 11.427, 20.897, mu_star=0.10)
            self.assertAlmostEqual(tc["tc_allen_dynes_K"], 14.46, delta=0.05)

    def test_metallic_crystal_symmetry_reduction(self):
        # Symmetric 1-atom simple-cubic metallic H lattice on a 2x2x2 mesh: q-star & little-group symmetry=True vs False.
        with TemporaryDirectory() as tmp:
            case = Path(tmp) / "sc_h"
            case.mkdir(parents=True, exist_ok=True)
            orb_dir = (ROOT / "tests/PP_ORB").resolve()
            (case / "INPUT").write_text(
                "INPUT_PARAMETERS\ncalculation scf\nbasis_type lcao\nsymmetry 1\ngamma_only 0\n"
                "nspin 1\nnbands 5\ndft_functional pbesol\nsmearing_method mv\nsmearing_sigma 0.05\n"
                "ecutwfc 30\nnx 24\nny 24\nnz 24\nscf_thr 1e-11\nscf_nmax 100\nmixing_beta 0.4\n"
                f"pseudo_dir {orb_dir}\norbital_dir {orb_dir}\n"
            )
            (case / "KPT").write_text("K_POINTS\n0\nGamma\n2 2 2 0 0 0\n")
            (case / "STRU").write_text(
                "ATOMIC_SPECIES\nH 1.00794 H_ONCV_PBE-1.0.upf\n\n"
                "NUMERICAL_ORBITAL\nH_gga_8au_60Ry_2s1p.orb\n\n"
                "LATTICE_CONSTANT\n1.0\n\nLATTICE_VECTORS\n4.2 0 0\n0 4.2 0\n0 0 4.2\n\n"
                "ATOMIC_POSITIONS\nDirect\nH\n0\n1\n0.0 0.0 0.0 1 1 1\n"
            )
            scf = run_scf(case)
            self.assertTrue(scf["converged"])
            g = GroundState.from_scf(scf)
            points = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
            sym_res = list(calculate_many(g, points, symmetry=True, tol=1e-10))
            nosym_res = list(calculate_many(g, points, symmetry=False, tol=1e-10))
            self.assertEqual(np.count_nonzero(sym_res[0]["iterations"]), 2)
            self.assertEqual(np.count_nonzero(sym_res[1]["iterations"]), 0)
            for a, b in zip(sym_res, nosym_res):
                np.testing.assert_allclose(a["phi_used_Ry_per_bohr2"], b["phi_used_Ry_per_bohr2"], atol=1e-7)
                lwa = mode_linewidths(a, width_Ry=0.05, method="mv", vertex="pulay")
                lwb = mode_linewidths(b, width_Ry=0.05, method="mv", vertex="pulay")
                np.testing.assert_allclose(lwa["omega_meV"], lwb["omega_meV"], atol=1e-5)
                np.testing.assert_allclose(lwa["gamma_double_meV"], lwb["gamma_double_meV"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

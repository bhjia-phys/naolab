"""Phonon linewidths, Eliashberg alpha^2F(omega), Allen-Dynes Tc, and IsoME export tests."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from abacus_io import save_result
from dfpt.epc import allen_dynes_tc, eliashberg_spectrum, mode_linewidths, write_isome_alpha2f
from dfpt.ground import GroundState
from dfpt.run import calculate, calculate_many
from dfpt.test.test_metal import ROOT, _write_metallic_h3
from dft import run_scf


class EliashbergEPCTest(unittest.TestCase):
    def test_spin_representation_invariance_and_spectrum_export(self):
        step = 1e-4
        q = [1 / 3, 0.0, 0.0]
        with TemporaryDirectory() as tmp:
            p_lda1 = Path(tmp) / "eq_lda1"
            _write_metallic_h3(p_lda1, functional="lda", smearing="gauss", sigma=0.07, nspin=1)
            scf_lda1 = run_scf(p_lda1)
            g_lda1 = GroundState.from_scf(scf_lda1)
            res_lda1 = calculate(g_lda1, q, tol=1e-10, force_step=step)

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

            gamma_res = calculate(g_lda1, [0.0, 0.0, 0.0], tol=1e-10, force_step=step)
            minus_q_res = calculate(g_lda1, [-1 / 3, 0.0, 0.0], tol=1e-10, force_step=step)
            spec = eliashberg_spectrum(
                [gamma_res, res_lda1, minus_q_res],
                e_broadening_Ry=0.06,
                ph_broadening_meV=0.5,
                nomega=1201,
                mu_star=0.10,
            )
            if spec["lambda_discrete"] > 0:
                self.assertAlmostEqual(
                    spec["lambda_integrated"],
                    spec["lambda_discrete"],
                    delta=0.01 * max(1.0, spec["lambda_discrete"]),
                )
            a2f_path = Path(tmp) / "isome/alpha2f.dat"
            write_isome_alpha2f(spec, a2f_path)
            table = np.loadtxt(a2f_path)
            self.assertEqual(table.shape, (1201, 2))
            self.assertEqual(table[0, 0], 0.0)
            self.assertEqual(table[0, 1], 0.0)
            self.assertTrue((a2f_path.with_suffix(".dat.json")).is_file())

            # CLI round-trip check
            q0_npz = Path(tmp) / "q0.npz"
            q1_npz = Path(tmp) / "q1.npz"
            save_result(q0_npz, gamma_res)
            save_result(q1_npz, res_lda1)
            cli_out = Path(tmp) / "cli_alpha2f.dat"
            subprocess.run(
                [
                    sys.executable, "-m", "dfpt.epc",
                    str(q0_npz), str(q1_npz),
                    "--q-weights", "1", "2",
                    "--e-broadening-ry", "0.06",
                    "--output", str(cli_out),
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self.assertEqual(np.loadtxt(cli_out).shape, (801, 2))

        tc = allen_dynes_tc(1.2887, 11.427, 20.897, mu_star=0.10)
        self.assertAlmostEqual(tc["tc_allen_dynes_K"], 14.46, delta=0.05)

    def test_symmetry_linewidth_invariance(self):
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
            g = GroundState.from_scf(run_scf(case))
            points = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
            sym_res = list(calculate_many(g, points, symmetry=True, tol=1e-10))
            nosym_res = list(calculate_many(g, points, symmetry=False, tol=1e-10))
            for a, b in zip(sym_res, nosym_res):
                lwa = mode_linewidths(a, width_Ry=0.05, method="mv", vertex="pulay")
                lwb = mode_linewidths(b, width_Ry=0.05, method="mv", vertex="pulay")
                np.testing.assert_allclose(lwa["omega_meV"], lwb["omega_meV"], atol=1e-5)
                np.testing.assert_allclose(lwa["gamma_double_meV"], lwb["gamma_double_meV"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

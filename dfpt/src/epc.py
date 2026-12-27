"""Superconducting electron-phonon linewidths, Eliashberg alpha^2F(omega), Allen-Dynes Tc, and IsoME export."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, electron_volt, physical_constants

from dft.src.occupations import _profile, occupations, profile_derivative
from periodic.mesh import same_q


RY_TO_EV = physical_constants["Rydberg constant times hc in eV"][0]
RY_TO_MEV = 1000. * RY_TO_EV
HA_TO_RY = 2.
HA_TO_MEV = HA_TO_RY * RY_TO_MEV
EV_TO_K = electron_volt / Boltzmann
MEV_TO_K = 1e-3 * EV_TO_K


def _normalize_broadening(width_Ry, method):
    """Map smearing method aliases (including standard-deviation Gaussian) onto occupations._profile."""
    kind = method.lower()
    if kind in ("gaussian_std", "std_gauss"):
        # Standard Gaussian exp(-x^2 / (2 sigma^2)) / (sqrt(2 pi) sigma) equals
        # w0gauss with QE/ABACUS width w = sqrt(2) * sigma.
        return np.sqrt(2.) * float(width_Ry), "gauss"
    aliases = {"fermi-dirac": "fd", "gaussian": "gauss", "methfessel-paxton": "mp",
               "cold": "mv", "marzari-vanderbilt": "mv"}
    kind = aliases.get(kind, kind)
    if kind not in ("fd", "gauss", "mp", "mp2", "mv"):
        raise ValueError(f"Unsupported electronic broadening method {method}")
    return float(width_Ry), kind


def delta_weights(energies_Ry, mu_Ry, width_Ry, method="gauss"):
    """Broadened Dirac delta(epsilon - mu) = -df/depsilon in 1/Ry."""
    w, kind = _normalize_broadening(width_Ry, method)
    if not (np.isfinite(w) and w > 0 and np.isfinite(mu_Ry)):
        raise ValueError("Electronic delta broadening requires finite mu and positive width in Ry")
    return profile_derivative((mu_Ry - np.asarray(energies_Ry, float)) / w, kind) / w


def occupation_profile(energies_Ry, mu_Ry, width_Ry, method="gauss"):
    """Single-state occupation f((mu - epsilon)/w) matching delta_weights."""
    w, kind = _normalize_broadening(width_Ry, method)
    if not (np.isfinite(w) and w > 0 and np.isfinite(mu_Ry)):
        raise ValueError("Occupation evaluation requires finite mu and positive width in Ry")
    return _profile((mu_Ry - np.asarray(energies_Ry, float)) / w, kind)[0]


def resolve_fermi_Ry(result, width_Ry, method="gauss", *, fermi_Ry=None, recompute_fermi=True):
    """Return channel Fermi level(s) in Ry for the requested broadening width."""
    nspin = int(result["nspin"])
    e = np.asarray(result["band_energy_Ry"], float)
    k_weights = np.asarray(result["k_weights"], float)
    d = 2 if nspin == 1 else 1
    if fermi_Ry is not None:
        mu = np.asarray(fermi_Ry, float)
        if nspin == 2 and mu.ndim == 1 and mu.size == 2:
            return mu
        return np.repeat(float(mu), 2) if nspin == 2 else float(mu)
    if not recompute_fermi and "fermi_Ry" in result and np.all(np.isfinite(result["fermi_Ry"])):
        mu = np.asarray(result["fermi_Ry"], float)
        if nspin == 2 and mu.ndim == 1 and mu.size == 2:
            return mu
        return np.repeat(float(mu), 2) if nspin == 2 else float(mu)
    w, kind = _normalize_broadening(width_Ry, method)
    if "nelec" in result and np.isfinite(result["nelec"]):
        nelec = float(result["nelec"])
    elif "occupations" in result:
        occ = np.asarray(result["occupations"], float)
        nelec = float((k_weights @ occ.sum(axis=-1)).sum())
    else:
        raise ValueError("Need nelec, occupations, or explicit fermi_Ry to resolve the Fermi energy")
    nupdown = float(result.get("nupdown", 0.))
    if nspin == 2 and nupdown:
        pops = (.5 * (nelec + nupdown), .5 * (nelec - nupdown))
        return np.array([occupations(e[s], k_weights, pops[s], kind, w, degeneracy=1)[1] for s in range(2)], float)
    _, mu, _ = occupations(e, k_weights, nelec, kind, w, degeneracy=d)
    return np.repeat(float(mu), 2) if nspin == 2 else float(mu)


def mode_linewidths(result, *, width_Ry=0.02, method="gauss", fermi_Ry=None, recompute_fermi=True,
                    vertex="pulay", subtract_dmu=True):
    """Compute Allen double-delta and finite-T single-delta HWHM linewidths and lambda_{q,nu}.

    Units:
      - omega_meV: phonon energies in meV (0 for excluded/imaginary modes).
      - gamma_double_meV, gamma_single_meV: HWHM phonon linewidths in meV.
      - lambda_double, lambda_single: dimensionless mode couplings per primitive cell.
      - dos_per_spin_Ry, dos_per_spin_eV: per-spin Fermi-level DOS per primitive cell.
    """
    if vertex == "pulay":
        if "g_pulay_Ry" not in result:
            raise KeyError("Result does not contain g_pulay_Ry; pass vertex='fixed' or rerun DFPT")
        g_raw = np.asarray(result["g_pulay_Ry"], complex)
    elif vertex == "fixed":
        g_raw = np.asarray(result["g_Ry"], complex)
    else:
        raise ValueError("Choose vertex='pulay' or vertex='fixed'")

    q = np.asarray(result["q"], float)
    is_gamma = bool(same_q(q, np.zeros(3), tol=1e-12))
    nspin = int(result["nspin"])
    partner = np.asarray(result["k_plus_q"], int)
    wk = np.asarray(result["k_weights"], float)
    if abs(wk.sum() - 1.) > 1e-8:
        raise ValueError("k_weights must sum to 1")
    e = np.asarray(result["band_energy_Ry"], float)
    omega2 = np.asarray(result["omega2_au"], float)
    valid = np.asarray(result["valid_mode"], bool)
    omega_au = np.sign(omega2) * np.sqrt(np.abs(omega2))
    omega_Ry = HA_TO_RY * omega_au
    nmodes = len(omega_Ry)

    mu = resolve_fermi_Ry(result, width_Ry, method, fermi_Ry=fermi_Ry, recompute_fermi=recompute_fermi)
    e_channels = e if nspin == 2 else e[None]
    mu_channels = mu if nspin == 2 else [float(mu)]
    g_channels = g_raw if nspin == 2 else g_raw[:, None]

    # Bubble spin degeneracy: 2 for scalar spin-restricted bands, 1 when spin/spinor states are explicit.
    bubble_deg = 2. if nspin == 1 else 1.
    # Total DOS sums over all states with their degeneracy; per-spin DOS is half of total DOS.
    dos_total_Ry = 0.
    deltas = []
    occs = []
    for es, mus in zip(e_channels, mu_channels):
        ds = delta_weights(es, mus, width_Ry, method)
        fs = occupation_profile(es, mus, width_Ry, method)
        deltas.append(ds)
        occs.append(fs)
        dos_total_Ry += bubble_deg * float(wk @ ds.sum(axis=1))
    dos_per_spin_Ry = .5 * dos_total_Ry
    if not (np.isfinite(dos_per_spin_Ry) and dos_per_spin_Ry > 0):
        raise ValueError(f"Non-positive per-spin Fermi DOS ({dos_per_spin_Ry} states/Ry/spin)")

    dmu_mode = result.get("dmu_mode_Ry", None)
    gamma_double_Ry = np.zeros(nmodes, float)
    gamma_single_Ry = np.zeros(nmodes, float)
    lambda_double = np.zeros(nmodes, float)
    lambda_single = np.zeros(nmodes, float)

    for nu in np.flatnonzero(valid):
        w_ph = omega_Ry[nu]
        if w_ph <= 0:
            continue
        double_sum = 0.
        single_sum = 0.
        for s, (es, mus, ds, fs) in enumerate(zip(e_channels, mu_channels, deltas, occs)):
            g_mat = g_channels[nu, s]
            if is_gamma and subtract_dmu and dmu_mode is not None:
                shift = dmu_mode[nu, s] if (nspin == 2 and np.ndim(dmu_mode) == 2) else dmu_mode[nu]
                if np.isfinite(shift) and abs(shift) > 0:
                    g_mat = g_mat.copy()
                    diag = np.arange(g_mat.shape[-1])
                    g_mat[:, diag, diag] -= shift
            g2 = g_mat.real**2 + g_mat.imag**2
            # g_mat axes are (k, final m at k+q, initial n at k).
            double_sum += float(np.einsum("k,km,kn,kmn->", wk, ds[partner], ds, g2, optimize=True))
            de = es[partner, :, None] - es[:, None, :] - w_ph
            delta_e = delta_weights(de, 0., width_Ry, method)
            df = fs[:, None, :] - fs[partner, :, None]
            single_sum += float(np.einsum("k,kmn,kmn,kmn->", wk, df, delta_e, g2, optimize=True))
        gamma_double_Ry[nu] = np.pi * bubble_deg * w_ph * double_sum
        gamma_single_Ry[nu] = np.pi * bubble_deg * single_sum
        denom = np.pi * dos_per_spin_Ry * w_ph**2
        lambda_double[nu] = gamma_double_Ry[nu] / denom
        lambda_single[nu] = gamma_single_Ry[nu] / denom

    return dict(
        q=q,
        valid_mode=valid,
        omega_Ry=omega_Ry,
        omega_meV=omega_Ry * RY_TO_MEV,
        fermi_Ry=mu,
        fermi_eV=np.asarray(mu, float) * RY_TO_EV,
        broadening_method=method,
        broadening_width_Ry=float(width_Ry),
        broadening_width_eV=float(width_Ry) * RY_TO_EV,
        vertex=vertex,
        subtract_dmu=bool(subtract_dmu and is_gamma),
        dos_per_spin_Ry=dos_per_spin_Ry,
        dos_per_spin_eV=dos_per_spin_Ry / RY_TO_EV,
        gamma_double_Ry=gamma_double_Ry,
        gamma_double_meV=gamma_double_Ry * RY_TO_MEV,
        gamma_single_Ry=gamma_single_Ry,
        gamma_single_meV=gamma_single_Ry * RY_TO_MEV,
        lambda_double=lambda_double,
        lambda_single=lambda_single,
        lambda_q_double=float(lambda_double.sum()),
        lambda_q_single=float(lambda_single.sum()),
    )


def allen_dynes_tc(lam, omega_log_meV, omega_rms_meV, mu_star=0.10):
    """Return McMillan-Allen-Dynes and full strong-coupling (f1*f2) Tc in Kelvin."""
    lam = float(lam)
    wlog = float(omega_log_meV)
    w2 = float(omega_rms_meV)
    mustar = float(mu_star)
    denom = lam - mustar * (1. + 0.62 * lam)
    if lam <= 0. or wlog <= 0. or denom <= 0.:
        return dict(tc_mcmillan_K=0., tc_allen_dynes_K=0., f1=1., f2=1., mu_star=mustar)
    exponent = -1.04 * (1. + lam) / denom
    tc_mcm = (wlog * MEV_TO_K / 1.2) * np.exp(exponent)
    lambda1 = 2.46 * (1. + 3.8 * mustar)
    f1 = np.cbrt(1. + (lam / lambda1) ** 1.5)
    if w2 > 0.:
        lambda2 = 1.82 * (1. + 6.3 * mustar) * (w2 / wlog)
        f2 = 1. + ((w2 / wlog - 1.) * lam**2) / (lam**2 + lambda2**2)
    else:
        f2 = 1.
    return dict(
        tc_mcmillan_K=float(tc_mcm),
        tc_allen_dynes_K=float(f1 * f2 * tc_mcm),
        f1=float(f1),
        f2=float(f2),
        mu_star=mustar,
    )


def eliashberg_spectrum(q_results, q_weights=None, *, e_broadening_Ry=0.02, e_method="gauss",
                        ph_broadening_meV=0.5, omega_max_meV=None, nomega=801, mu_star=0.10,
                        fermi_Ry=None, recompute_fermi=True, vertex="pulay", subtract_dmu=True,
                        approximation="double"):
    """Assemble q-integrated alpha^2F(omega), moments (lambda, omega_log, omega_rms), and Tc."""
    results = list(q_results)
    if not results:
        raise ValueError("Supply at least one DFPT q-point result")
    nq = len(results)
    if q_weights is None:
        wq = np.full(nq, 1. / nq)
    else:
        wq = np.asarray(q_weights, float)
        if wq.shape != (nq,) or np.any(wq <= 0) or not np.isfinite(wq).all():
            raise ValueError("q_weights must be positive and match the number of q results")
        wq = wq / wq.sum()
    if approximation not in ("double", "single"):
        raise ValueError("Choose approximation='double' or 'single'")
    if not (np.isfinite(ph_broadening_meV) and ph_broadening_meV > 0 and nomega >= 11):
        raise ValueError("Require positive ph_broadening_meV and nomega >= 11")

    modes = [mode_linewidths(r, width_Ry=e_broadening_Ry, method=e_method, fermi_Ry=fermi_Ry,
                             recompute_fermi=recompute_fermi, vertex=vertex, subtract_dmu=subtract_dmu)
             for r in results]

    lam_key = "lambda_double" if approximation == "double" else "lambda_single"
    gam_key = "gamma_double_meV" if approximation == "double" else "gamma_single_meV"

    all_w, all_l, all_wt = [], [], []
    for weight, m in zip(wq, modes):
        keep = m["valid_mode"] & (m["omega_meV"] > 0)
        if np.any(keep):
            all_w.append(m["omega_meV"][keep])
            all_l.append(np.maximum(m[lam_key][keep], 0.))
            all_wt.append(np.full(int(keep.sum()), weight))

    if all_w:
        w_modes = np.concatenate(all_w)
        l_modes = np.concatenate(all_l)
        wt_modes = np.concatenate(all_wt)
    else:
        w_modes = l_modes = wt_modes = np.zeros(0, float)

    weighted_lambda = wt_modes * l_modes
    lam_discrete = float(weighted_lambda.sum())
    if lam_discrete > 0.:
        omega_log_meV = float(np.exp(np.sum(weighted_lambda * np.log(w_modes)) / lam_discrete))
        omega_rms_meV = float(np.sqrt(np.sum(weighted_lambda * w_modes**2) / lam_discrete))
    else:
        omega_log_meV = omega_rms_meV = 0.

    if omega_max_meV is None:
        peak = float(w_modes.max()) if w_modes.size else 10.
        omega_max_meV = max(peak + 6. * ph_broadening_meV, 1.2 * peak)
    omega_grid_meV = np.linspace(0., float(omega_max_meV), int(nomega))
    omega_grid_eV = 1e-3 * omega_grid_meV

    alpha2f = np.zeros_like(omega_grid_meV)
    phonon_dos_per_meV = np.zeros_like(omega_grid_meV)
    if w_modes.size:
        delta = (omega_grid_meV[:, None] - w_modes[None, :]) / ph_broadening_meV
        gauss = np.exp(-0.5 * delta**2) / (np.sqrt(2. * np.pi) * ph_broadening_meV)
        # Note: omega_nu in meV andgauss in 1/meV leaves alpha^2F dimensionless.
        alpha2f = gauss @ (0.5 * w_modes * weighted_lambda)
        phonon_dos_per_meV = gauss @ wt_modes
        alpha2f[0] = 0.
        phonon_dos_per_meV[0] = 0.

    integrand = np.zeros_like(omega_grid_meV)
    positive = omega_grid_meV > 0.
    integrand[positive] = 2. * alpha2f[positive] / omega_grid_meV[positive]
    lam_integrated = float(np.trapezoid(integrand, omega_grid_meV))
    tc_info = allen_dynes_tc(lam_discrete, omega_log_meV, omega_rms_meV, mu_star=mu_star)

    return dict(
        approximation=approximation,
        vertex=vertex,
        e_method=e_method,
        e_broadening_Ry=float(e_broadening_Ry),
        e_broadening_eV=float(e_broadening_Ry) * RY_TO_EV,
        ph_broadening_meV=float(ph_broadening_meV),
        dos_per_spin_eV=float(modes[0]["dos_per_spin_eV"]),
        fermi_eV=np.asarray(modes[0]["fermi_eV"]).tolist(),
        q_weights=wq,
        mode_summaries=[dict(
            q=m["q"].tolist(),
            omega_meV=m["omega_meV"].tolist(),
            gamma_meV=m[gam_key].tolist(),
            gamma_double_meV=m["gamma_double_meV"].tolist(),
            gamma_single_meV=m["gamma_single_meV"].tolist(),
            lambda_mode=m[lam_key].tolist(),
            lambda_q=float(m[lam_key].sum()),
        ) for m in modes],
        omega_grid_meV=omega_grid_meV,
        omega_grid_eV=omega_grid_eV,
        alpha2f=alpha2f,
        phonon_dos_per_meV=phonon_dos_per_meV,
        lambda_discrete=lam_discrete,
        lambda_integrated=lam_integrated,
        omega_log_meV=omega_log_meV,
        omega_rms_meV=omega_rms_meV,
        **tc_info,
    )


def write_isome_alpha2f(spectrum, output_path):
    """Write a two-column eV alpha^2F(omega) table and JSON metadata for IsoME.jl."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"omega [eV] alpha2F; naolab DFPT ({spectrum['approximation']}-delta, "
        f"vertex={spectrum['vertex']}, e_smear={spectrum['e_broadening_eV']:.4f} eV {spectrum['e_method']}, "
        f"lambda={spectrum['lambda_discrete']:.6f})"
    )
    table = np.column_stack((spectrum["omega_grid_eV"], spectrum["alpha2f"]))
    np.savetxt(output_path, table, header=header, fmt="%.16e")
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in spectrum.items()
            if k not in ("omega_grid_meV", "omega_grid_eV", "alpha2f", "phonon_dos_per_meV")}
    meta["rows"] = int(len(table))
    meta["energy_unit"] = "eV"
    output_path.with_suffix(output_path.suffix + ".json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path, nargs="+", help="DFPT q-point NPZ files")
    parser.add_argument("--q-weights", type=float, nargs="+", help="Optional q weights (default uniform)")
    parser.add_argument("--output", type=Path, required=True, help="Output alpha2f.dat path for IsoME.jl")
    parser.add_argument("--e-broadening-ry", type=float, default=0.02, help="Electronic delta width in Ry")
    parser.add_argument("--e-method", default="gauss",
                        choices=("gauss", "gaussian_std", "fd", "mp", "mp2", "mv"))
    parser.add_argument("--ph-broadening-mev", type=float, default=0.5, help="Phonon Gaussian sigma in meV")
    parser.add_argument("--omega-max-mev", type=float, help="Upper phonon energy grid bound in meV")
    parser.add_argument("--nomega", type=int, default=801)
    parser.add_argument("--mu-star", type=float, default=0.10)
    parser.add_argument("--vertex", default="pulay", choices=("pulay", "fixed"))
    parser.add_argument("--approximation", default="double", choices=("double", "single"))
    parser.add_argument("--fixed-fermi", action="store_true", help="Keep the ground-state SCF Fermi level")
    args = parser.parse_args()

    loaded = []
    for path in args.responses:
        with np.load(path, allow_pickle=False) as data:
            loaded.append({k: data[k] for k in data.files})
    spectrum = eliashberg_spectrum(
        loaded, args.q_weights,
        e_broadening_Ry=args.e_broadening_ry, e_method=args.e_method,
        ph_broadening_meV=args.ph_broadening_mev, omega_max_meV=args.omega_max_mev,
        nomega=args.nomega, mu_star=args.mu_star,
        recompute_fermi=not args.fixed_fermi,
        vertex=args.vertex, approximation=args.approximation,
    )
    write_isome_alpha2f(spectrum, args.output)
    print(f"lambda (discrete / integrated) = {spectrum['lambda_discrete']:.6f} / {spectrum['lambda_integrated']:.6f}")
    print(f"omega_log = {spectrum['omega_log_meV']:.3f} meV, omega_rms = {spectrum['omega_rms_meV']:.3f} meV")
    print(f"Tc (McMillan / Allen-Dynes, mu*={spectrum['mu_star']:.2f}) = "
          f"{spectrum['tc_mcmillan_K']:.2f} K / {spectrum['tc_allen_dynes_K']:.2f} K")
    print(f"Wrote {args.output} and {args.output}.json")


if __name__ == "__main__":
    main()

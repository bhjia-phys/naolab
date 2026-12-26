"""Converged insulating or metallic norm-conserving LCAO ground state for static DFPT."""
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_gamma_wavefunctions,
                       read_input, read_k_mesh, read_k_wavefunctions, read_stru, read_upf_header)
from abacus_io.scf import SCFBands
from ao import BlochIntegrals, PeriodicGrid, TwoCenter
from ao.low_rank import check_mode
from ao.ri import bvk_mesh, pbe0_fraction, ri_options
from ao.spinor import spin_trace
from dft.src.occupations import occupations, profile_derivative, smearing_settings
from xc.core import CoreCharge, has_core
from xc.fields import LocalXC
from .fields import FourierGrid


class GroundState:
    def __init__(self, case, libxc=None, *, low_rank_exchange="off"):
        self.low_rank_exchange = check_mode(low_rank_exchange)
        self.libxc = libxc
        if isinstance(case, SCFBands):
            self._from_memory(case)
        else:
            self._from_files(Path(case))
        self._build()

    @classmethod
    def from_scf(cls, state, libxc=None, *, low_rank_exchange="off"):
        """Reuse full-band scalar, collinear or time-reversal invariant spinor SCF arrays."""
        return cls(SCFBands(state, allow_metallic=True), libxc, low_rank_exchange=low_rank_exchange)

    def _from_memory(self, bands):
        if bands.nspin == 4 and np.max(abs(getattr(bands, "magnetization_density", 0.))) > 1e-8:
            raise ValueError("Spinor DFPT requires a nonmagnetic ground state with zero local magnetization")
        if bands.functional not in ("lda", "pbe", "pbesol", "pbe0"):
            raise ValueError("DFPT requires LDA, PBE, PBEsol or closed-shell PBE0")
        if bands.functional == "pbe0" and (bands.nspin != 1 or bands.metallic):
            raise ValueError("PBE0 DFPT requires a scalar closed shell")
        self.exchange_input, self.auxiliary = bands.exchange, bands.auxiliary
        self.nspin, self.nlcc, self.functional = bands.nspin, bands.nlcc, bands.functional
        self.k, self.weights, self.mesh = bands.k, bands.weights, bands.mesh
        self.lattice, self.sites, self.species = bands.lattice, bands.sites, bands.species
        self.symbols, self.masses, self.charges = np.array(bands.symbols), bands.masses, bands.charges
        self.upf, self.orbitals = bands.upf, bands.orbital_files
        self.cutoff, self.rcut = bands.cutoff, bands.rcut
        self.c, self.e, self.counts = bands.c, bands.e, bands.counts
        self.occ = bands.occ
        self.metallic = bands.metallic
        self.smearing, self.width = bands.smearing, bands.width
        self.fermi, self.nupdown = bands.fermi, bands.nupdown
        if self.nspin == 4:
            # One band manifold, with spin-major AO rows in the Sternheimer equation.
            self.c = self.c.reshape(len(self.k), -1, self.e.shape[-1])

    def _from_files(self, case):
        self.nspin, self.nlcc = 1, False
        inp = read_input(case / "INPUT")
        out = case / ("OUT." + inp.get("suffix", "ABACUS"))
        fields = read_input(out / "INPUT.info")
        log = (out / "running_scf.log").read_text()
        if "#SCF IS CONVERGED#" not in log:
            raise ValueError("DFPT needs a converged SCF")
        raw_xc = fields["dft_functional"].lower()
        self.functional = {"pz": "lda", "slapznogxnogc": "lda", "slapwpbxpbc": "pbe"}.get(raw_xc, raw_xc)
        if (fields["basis_type"] != "lcao" or fields["nspin"] != "1"
                or self.functional not in ("lda", "pbe", "pbesol", "pbe0")):
            raise ValueError("Use a scalar LDA, PBE, PBEsol or closed-shell PBE0 LCAO ground state")
        if fields["symmetry"] != "-1" and fields["gamma_only"] != "1":
            raise ValueError("Use symmetry -1 for the full k mesh")
        if (int(fields["nbspline"]) > 0 or fields["vdw_method"].lower() != "none"
                or any(int(fields.get(key, 0)) for key in ("dft_plus_u", "deepks_scf", "efield_flag", "imp_sol",
                                                           "lspinorb", "gate_flag", "dip_cor_flag"))):
            raise ValueError("This workflow supports the unmodified scalar KS Hamiltonian and exact structure factors")
        self.smearing, self.width = smearing_settings(fields)
        self.metallic = self.smearing != "fixed"
        self.nupdown = 0.
        if self.functional == "pbe0" and self.metallic:
            raise ValueError("PBE0 DFPT requires a scalar closed shell")
        stru = read_stru(case / inp.get("stru_file", "STRU"))
        self.lattice, self.sites, self.species = cell_geometry(stru)
        elements = stru["species"]
        self.symbols = np.array([elements[it]["symbol"] for it in self.species])
        self.masses = np.array([elements[it]["mass"] for it in self.species])
        self.upf = [str(case / fields["pseudo_dir"] / el["pp_file"]) for el in elements]
        charges = []
        for path in self.upf:
            head = read_upf_header(path)
            if head.get("pseudo_type") != "NC":
                raise ValueError(f"Use scalar numeric NC UPF2: {path}")
            if not self.metallic and head.get("core_correction", "").lower() not in ("f", "false", ".false.", "0"):
                raise ValueError(f"Use scalar numeric NC UPF2 without NLCC: {path}")
            charges.append(float(head["z_valence"]))
        self.nlcc = any(has_core(p) for p in self.upf)
        self.charges = np.array(charges)[self.species]
        self.orbitals = [case / fields["orbital_dir"] / el["orb_file"] for el in elements]
        self.exchange_input = fields
        self.auxiliary = [case/el["abfs_file"] for el in elements if "abfs_file" in el]
        self.k, self.weights = read_k_mesh(out)
        self.mesh = read_charge_mesh(log)
        self.cutoff = float(fields["ecutrho"])
        self.rcut = float(fields["pseudo_rcut"])
        if fields["gamma_only"] == "1":
            if len(self.k) != 1 or np.max(abs(self.k)) > 1e-10:
                raise ValueError("gamma_only requires the Gamma point")
            bands = [read_gamma_wavefunctions(out/"wf_nao.txt")]
        else:
            bands = [read_k_wavefunctions(out/f"wfk{i+1}_nao.txt") for i in range(len(self.k))]
        self.c, self.e, occ = map(np.asarray, zip(*bands))
        occ = occ / self.weights[:, None]
        if not all(np.isfinite(a).all() for a in (self.c, self.e, occ)):
            raise ValueError("Non-finite LCAO coefficients, energies or occupations")
        self.occ = occ
        if not self.metallic:
            self.no = int(np.sum(occ[0] > 1))
            if not 0 < self.no < self.c.shape[1]:
                raise ValueError("Save all LCAO bands (nbands=nao), including an empty band")
            if (np.max(abs(occ[:, :self.no]-2)) > 1e-6 or np.max(abs(occ[:, self.no:])) > 1e-6
                    or np.min(self.e[:, self.no:]) <= np.max(self.e[:, :self.no]) + 1e-8):
                raise ValueError("Static insulating response requires a gap and integer closed-shell occupations")
            self.counts = [self.no]
            self.fermi = float(np.max(self.e[:, :self.no]))
        else:
            ne_file = float(self.weights @ occ.sum(axis=1))
            if abs(ne_file - self.charges.sum()) > 1e-4:
                raise ValueError("ABACUS wave-function occupations do not match total valence charge")
            self.no = int(np.count_nonzero(np.max(abs(occ), axis=0) > 1e-12))
            self.counts = [self.no]
            self.fermi = None

    def pack(self, values):
        """Only collinear spin has a separate channel axis."""
        return values[0] if self.nchannels == 1 else np.stack(values)

    def split(self, value):
        return value[None] if self.nchannels == 1 else value

    def charge_matrix(self, p):
        """Trace spinor components only when contracting a spin-independent operator."""
        return spin_trace(p) if self.spinor else p

    def _check_time_reversal(self, p):
        """Check the occupied projector, independent of Kramers-pair gauge and SCF metadata."""
        n = p.shape[-1]//2
        for k, point in enumerate(self.k):
            delta = self.k + point
            hits = np.flatnonzero(np.max(abs(delta-np.rint(delta)), axis=1) < 3e-8)
            if len(hits) != 1 or abs(self.weights[k]-self.weights[hits[0]]) > 1e-10:
                raise ValueError("Spinor DFPT requires one equally weighted -k partner for each k")
            # Theta = i sigma_y K in the real spatial AO basis.
            pk = p[k]
            reversed_p = np.block([[pk[n:, n:], -pk[n:, :n]], [-pk[:n, n:], pk[:n, :n]]]).conj()
            if not np.allclose(p[hits[0]], reversed_p, rtol=1e-7, atol=1e-8):
                raise ValueError("Spinor DFPT requires a time-reversal invariant occupied subspace")

    @cached_property
    def local_ket(self):
        return np.stack([self.grid.ket_derivative(ch.v) for ch in self.channels])

    def _build(self):
        self.spinor = self.nspin == 4
        self.nchannels = 2 if self.nspin == 2 else 1
        if self.c.shape[-2] != self.c.shape[-1]:
            raise ValueError("DFPT requires all LCAO bands (nbands=nao per channel or 2*nao for spinors)")
        self.volume = abs(np.linalg.det(self.lattice))
        self.basis = load_orbitals(self.orbitals)
        # Two-center tabulation resamples its radial functions. Keep Gint's mesh intact.
        self.tables = TwoCenter(load_orbitals(self.orbitals), self.upf, spinor=self.spinor)
        self.ints = BlochIntegrals(self.tables, self.lattice, self.sites, self.species, self.k)
        grid = GridIntegrator(self.lattice, self.sites, self.species, self.basis, self.mesh)
        self.grid = PeriodicGrid(grid, self.mesh, self.k, self.ints.offsets)
        self.dv = grid.grid_weight
        if self.c.shape[-1] != self.ints.s.shape[-1] or grid.nao != len(self.ints.atoms):
            raise ValueError("SCF band count differs from the AO basis size")
        self.channels = []
        d = 2 if self.nspin == 1 else 1
        if not self.metallic:
            self.shared_fermi = not bool(self.nupdown)
            for c, e, n in zip(self.split(self.c), self.split(self.e), self.counts):
                o = c[:, :, :n]
                p = d*o @ o.conj().transpose(0, 2, 1)
                w = d*(o*e[:, None, :n]) @ o.conj().transpose(0, 2, 1)
                if self.spinor:
                    self._check_time_reversal(p)
                p_charge = self.charge_matrix(p)
                rho = self.grid.density(p_charge, self.weights, real=True)
                norm = d*n/(self.dv*rho.sum()) if n else 1.
                f_tilde = np.zeros_like(e)
                f_tilde[:, :n] = 1.
                self.channels.append(SimpleNamespace(
                    c=c, e=e, no=n, o=o, p=p, p_charge=p_charge, w=w, ne=d*n,
                    norm=norm, rho=norm*rho, ints=self.ints, degeneracy=d,
                    metallic=False, smearing="fixed", width=0., mu=None,
                    occ=d*f_tilde, f_tilde=f_tilde, df_de=np.zeros_like(e)))
            self.ne = d*sum(self.counts)
        else:
            ne_target = float(round(self.charges.sum()))
            if abs(self.charges.sum() - ne_target) > 1e-7:
                raise ValueError("A neutral primitive cell is required")
            e_split = self.split(self.e)
            occ_split = self.split(self.occ)
            if self.nspin == 2 and self.nupdown:
                self.shared_fermi = False
                pops = (.5*(ne_target + self.nupdown), .5*(ne_target - self.nupdown))
                solved = [occupations(e, self.weights, pop, self.smearing, self.width, degeneracy=d)
                          for e, pop in zip(e_split, pops)]
                occ_ref = np.stack([item[0] for item in solved])
                mu_channels = [float(item[1]) for item in solved]
                self.fermi = np.array(mu_channels, dtype=float)
            else:
                self.shared_fermi = True
                occ_all, mu, _ = occupations(e_split if self.nchannels == 2 else e_split[0],
                                             self.weights, ne_target, self.smearing, self.width, degeneracy=d)
                occ_ref = occ_all if self.nchannels == 2 else occ_all[None]
                mu_channels = [float(mu)]*self.nchannels
                self.fermi = float(mu)
            if np.max(abs(occ_split - occ_ref)) > 5e-5:
                raise ValueError(
                    f"SCF occupations disagree with ({self.smearing}, sigma={self.width} Ry): "
                    f"max |Δf| = {np.max(abs(occ_split - occ_ref)):.3e}")
            for c, e, occ_ch, mu_ch in zip(self.split(self.c), e_split, occ_ref, mu_channels):
                f_tilde = occ_ch/d
                df_de = -profile_derivative((mu_ch - e)/self.width, self.smearing)/self.width
                p = np.einsum("kn,kan,kbn->kab", occ_ch, c, c.conj(), optimize=True)
                w = np.einsum("kn,kan,kbn->kab", occ_ch*e, c, c.conj(), optimize=True)
                if self.spinor:
                    self._check_time_reversal(p)
                ne_ch = float(self.weights @ occ_ch.sum(axis=1))
                p_charge = self.charge_matrix(p)
                rho = self.grid.density(p_charge, self.weights, real=True)
                norm = ne_ch/(self.dv*rho.sum()) if ne_ch > 1e-12 else 1.
                active = int(np.count_nonzero(np.max(abs(occ_ch), axis=0) > 1e-12))
                self.channels.append(SimpleNamespace(
                    c=c, e=e, no=active, o=None, p=p, p_charge=p_charge, w=w, ne=ne_ch,
                    norm=norm, rho=norm*rho, ints=self.ints, degeneracy=d,
                    metallic=True, smearing=self.smearing, width=self.width, mu=mu_ch,
                    occ=occ_ch, f_tilde=f_tilde, df_de=df_de))
            self.counts = [ch.no for ch in self.channels]
            self.ne = sum(ch.ne for ch in self.channels)
        if abs(self.charges.sum()-self.ne) > 1e-7:
            raise ValueError("A neutral primitive cell is required")
        ions = LocalIonicPotential(self.lattice, self.sites, self.species, self.mesh, self.upf,
                                   self.cutoff, pseudo_rcut=self.rcut)
        fft = FourierGrid(self.mesh, self.lattice, self.cutoff, np.zeros(3))
        rho = np.array([ch.rho.reshape(self.mesh) for ch in self.channels])
        core = 0.
        if self.nlcc:
            core = CoreCharge(fft, self.volume, self.upf, self.rcut).density(self.sites, self.species)
        self.alpha = pbe0_fraction(self.exchange_input) if self.functional == "pbe0" else 0.
        if self.alpha:
            from .exchange import Fock
            self.period = bvk_mesh(self.k, self.weights)
            self.ri = ri_options(self.exchange_input, self.functional, self.auxiliary)
            exx = Fock(self, self.lattice, self.sites, self.species, self.k,
                       low_rank_exchange=self.low_rank_exchange)
            self.fock = exx.apply(self.channels[0].p, hermitian=True)
            del exx
        self.xc = LocalXC(rho+core/self.nchannels, fft, self.functional, self.libxc,
                          response=True, alpha=self.alpha)
        common = ions.field.ravel() + fft.hartree(rho.sum(axis=0)).real
        self.metric_error = self.ks_error = 0.
        for ch, vxc in zip(self.channels, self.xc.v):
            ch.v = common + vxc.ravel()
            ch.h = np.empty_like(self.ints.s)
            local = self.grid.project(ch.v)
            for k, c in enumerate(ch.c):
                h = self.ints.t[k] + self.ints.lift(local[k])
                h += self.ints.nonlocal_matrix(k)
                if self.alpha:
                    h += self.fock[k]
                ch.h[k] = h
                s = self.ints.s[k]
                self.metric_error = max(self.metric_error, np.max(abs(c.conj().T @ s @ c - np.eye(len(c)))))
                self.ks_error = max(self.ks_error, np.max(abs(h @ c - (s @ c)*ch.e[k])))
        self.no = self.counts[0] if self.nchannels == 1 else np.array(self.counts)
        if self.nchannels == 1:
            ch = self.channels[0]
            self.o, self.p, self.w, self.norm = ch.o, ch.p, ch.w, ch.norm
            self.rho, self.v, self.h = ch.rho, ch.v, ch.h
            if self.functional == "lda":
                self.fxc = 2*self.xc.kernel.ravel()
        if self.metric_error > 2e-6 or self.ks_error > 5e-5:
            raise ValueError(f"Ground-state replay mismatch: C†SC {self.metric_error:.3g}, KS residual {self.ks_error:.3g} Ry")

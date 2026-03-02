"""Runtime configuration and physical constants for the fibre simulation.

This code contains a *reduced* "shift interaction" demo where the
probe evolves in a sech^2 potential (a toy model for a moving refractive-index
front). That code path is kept for backwards compatibility.

For the Hawking / backreaction simulation in the paper we need the *full* Kerr picture
in terms of the analytic signal and the UPPE (Methods, Eq. (A.1)-(A.3)). The key points
implemented in the updated solver:

- We propagate the analytic signal a(t) that contains only positive laboratory
  frequencies (Methods, Eq. (A.2)).
  
- The Kerr nonlinearity is not reduced to the NLSE. We keep the full cubic structure
  that appears after projecting to positive frequencies (Methods, Eq. (A.3)):

	(a^3 + 3|a|^2 a + 3|a|^2 a*)_{+}

  corresponding to THG, SPM and the conjugated Kerr term (SPM*).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


@dataclass
class Config:
	"""Simulation configuration.

	Units convention used throughout this repo:
	- time: fs
	- length: um
	- angular frequency: rad/fs
	- c: um/fs

	Notes
	- `n(omega)` is an *effective* refractive index of the fibre mode.
	  In the paper this is a phenomenological PCF model (see Methods).
	  Here we keep a simple dispersive model hook `n_func`.
	"""

	# Physical constants
	c: float = 299792458.0 * 1e6 / 1e15			# speed of light [um/fs]
	eps0: float = 8.8541878128e-12				# vacuum permittivity [F/m]
	mu0: float = 1.25663706212e-6				# vacuum permeability [H/m]

	# Effective refractive index / dispersion
	n0: float = 1.45							# constant fallback index
	n_func: Optional[Callable[[np.ndarray], np.ndarray]] = None	# override hook

	# A minimal Lorentz-like dispersive correction (used if n_func is None).
	# This is *not* meant to be a faithful PCF model; it is just a smooth n(omega)
	# with a tunable curvature so the code can produce UV partner bands.
	chi: float = 0.02							# strength of the correction
	w_res: float = 2.0 * np.pi * 0.299792458 / 0.110	# resonance scale [rad/fs] (≈ 110 nm)

	# Hawking experiment parameters

	# Paper (Appendix B/C) values:
	# - pump:  lambda1 = 800 nm, FWHM1 = 8 fs
	# - probe:  lambda2 = 1400 nm, FWHM2 = 30 fs
	lambda_pump: float = 0.800						# um
	lambda_probe: float = 1.400						# um

	fwhm_pump: float = 8.0							# fs (intensity FWHM)
	fwhm_probe: float = 30.0						# fs (intensity FWHM)

	# Average powers in the paper (used only for *relative* amplitudes here).
	P_pump_mW: float = 45.0
	P_probe_mW: float = 4.0
	pump_coupling_eff: float = 0.50

	# Pulse delays in retarded time tau (fs)
	pump_delay: float = 0.0
	probe_delay: float = 0.0

	# Numerical grid (paper-inspired)
	# Paper uses Nt = 2^15 and a temporal window ~3176 fs (Appendix C).
	Nt: int = 2**14								# use 2**15 for the paper setting
	T_window: float = 1600.0						# fs (use 3176.0 for the paper setting)

	# Propagation length: z = 7 mm (paper). Paper step size: dz = 0.5 um.
	z_total: float = 7000.0						# um
	dz: float = 5.0								# um (set 0.5 for paper-like stepping)

	# Kerr strength (effective). In Methods Eq. (A.3): theta(omega)=omega*chi^(3)/(16 c n(omega)).
	chi3: float = 1.0
	chi3_scale: float = 5e-4						# global knob (dimensionless in this repo)

	# Frame / filtering
	n_g: float = 1.45								# pump group index (c/u); used for the co-moving frame
	use_comoving_frame: bool = True				# beta -> beta - omega/u_pump
	enforce_analytic: bool = True					# apply positive-frequency filter each step

	# Integrator
	method: str = "SSFM"							# "SSFM" or "RK4" (fixed-step)
	verbose: bool = False

	# Legacy (reduced model) settings
	truncate_beta: bool = True
	beta2: float = -21.0							# fs^2/um (toy)
	I_probe: float = 1.0							# (toy)
	I_pump: float = 10.0							# (toy)
	n2: float = 4e-2								# (toy)
	T0probe: float = 30.0							# fs (toy)
	T0pulse: float = 8.0							# fs (toy)
	tau0: float = -0.05							# fs (toy)


	#  Derived quantities
	def dt(self) -> float:
		"""Return the time step dt from the current window and Nt."""
		return float(self.T_window) / float(self.Nt)


	def zsteps(self) -> int:
		"""Return the number of z-steps from z_total and dz."""
		if self.dz <= 0:
			return 1
		return int(np.round(self.z_total / self.dz))


	def omega0(self, lambda_um: float) -> float:
		"""Convert wavelength [um] to angular frequency [rad/fs]."""
		return 2.0 * np.pi * self.c / float(lambda_um)


	def lambda_from_omega(self, omega: float | np.ndarray) -> float | np.ndarray:
		"""Convert angular frequency [rad/fs] to wavelength [um]."""
		omega = np.asarray(omega, dtype=float)
		lam = np.full_like(omega, np.inf, dtype=float)
		mask = omega != 0.0
		lam[mask] = 2.0 * np.pi * self.c / omega[mask]
		return lam


	def fwhm_to_T0_sech(self, fwhm_fs: float) -> float:
		"""Return the sech envelope parameter T0 from an intensity FWHM.

		For I(t) = sech^2(t/T0), FWHM = 2*arcosh(sqrt(2))*T0 ≈ 1.763*T0.
		"""
		return float(fwhm_fs) / 1.763


	def n(self, omega: float | np.ndarray) -> float | np.ndarray:
		"""Return effective refractive index n(omega)."""
		omega = np.asarray(omega, dtype=float)
		if self.n_func is not None:
			return self.n_func(omega)

		# simple dispersive correction around a resonance scale (phenomenological)
		denom = (self.w_res ** 2 - omega ** 2)
		# avoid hard singularities by clipping extremely small denominators
		denom = np.where(np.abs(denom) < 1e-6 * self.w_res ** 2, np.sign(denom) * 1e-6 * self.w_res ** 2, denom)
		return self.n0 + self.chi / denom


	def beta(self, omega: float | np.ndarray) -> float | np.ndarray:
		"""Return propagation constant beta(omega).

		- In the full model: beta(omega) = n(omega)*omega/c.
		- In the legacy reduced model: use a quadratic truncation around omega=0.
		"""
		omega = np.asarray(omega, dtype=float)
		if self.truncate_beta:
			# legacy toy dispersion used by the older RK4 demo
			return 0.5 * self.beta2 * omega ** 2
		return self.n(omega) * omega / self.c


	def u_pump(self) -> float:
		"""Return the pump group velocity u = c/n_g [um/fs]."""
		return self.c / float(self.n_g)


	def omega_comoving(self, omega: float | np.ndarray) -> float | np.ndarray:
		"""Return the Doppler-shifted (co-moving) frequency omega' (Eq. (1)).

		Eq. (1): omega' = (1 - n(omega) * u/c) * omega = omega - u*beta(omega).
		"""
		omega = np.asarray(omega, dtype=float)
		u = self.u_pump()
		return (1.0 - self.n(omega) * u / self.c) * omega


	def kerr_theta(self, omega: np.ndarray) -> np.ndarray:
		"""Return theta(omega) used in Methods Eq. (A.3).

		theta(omega) = omega * chi^(3) / (16 c n(omega)).

		In this repo chi^(3) is an *effective* coefficient; use chi3_scale to tune.
		"""
		omega = np.asarray(omega, dtype=float)
		n = self.n(omega)
		theta = omega * (self.chi3 * self.chi3_scale) / (16.0 * self.c * n)
		theta = np.where(omega == 0.0, 0.0, theta)
		return theta


	def pump_probe_amplitudes(self) -> tuple[float, float]:
		"""Return (pump_amp, probe_amp) using the paper power ratio.

		We do *not* calibrate the absolute field amplitude to SI units here.
		We only use the square-root power ratio as a reasonable relative scaling.
		"""
		P1 = float(self.P_pump_mW) * float(self.pump_coupling_eff)
		P2 = float(self.P_probe_mW)
		if P1 <= 0:
			return 1.0, 0.0
		ratio = np.sqrt(max(P2, 0.0) / P1)
		return 1.0, float(ratio)


	def generate_time_gaussian(self, t: np.ndarray,
								   amplitude: float = 1.0,
								   delay: float = 0.0,
								   width: float = 1.0) -> np.ndarray:
		"""Return a complex time-domain Gaussian envelope."""
		t = np.asarray(t)
		return amplitude * np.exp(-0.5 * ((t - delay) / width) ** 2)


	def generate_time_soliton_squared(self, t: np.ndarray,
									 etha: float = 1.0,
									 delay: float = 0.0,
									 width: float = 1.0) -> np.ndarray:
		"""Legacy helper: sech^2 intensity profile used as a static potential."""
		t = np.asarray(t)
		return etha * np.cosh(np.sqrt(etha) * (t - delay) / width) ** (-2)


	def generate_n_func(self) -> Callable[[np.ndarray], np.ndarray]:
		"""Return a simple dispersive n(omega) hook.

		This matches the repo's original idea of a Lorentz-like correction, but
		keeps it as an *effective index* suitable for beta(omega)=n(omega)*omega/c.
		"""
		def n_of_omega(omega: np.ndarray) -> np.ndarray:
			omega = np.asarray(omega, dtype=float)
			denom = (self.w_res ** 2 - omega ** 2)
			denom = np.where(np.abs(denom) < 1e-6 * self.w_res ** 2, np.sign(denom) * 1e-6 * self.w_res ** 2, denom)
			return self.n0 + self.chi / denom
		return n_of_omega


def paper_config(fast: bool = True) -> Config:
	"""Return a Config matching the paper's numerical section.

	If fast=True we reduce Nt and dz so the demo runs quickly on a laptop.
	Set fast=False to get closer to the paper (Nt=2^15, T_window=3176 fs, dz=0.5 um).
	"""
	cfg = Config()
	cfg.truncate_beta = False
	cfg.n_func = cfg.generate_n_func()
	cfg.lambda_pump = 0.800
	cfg.lambda_probe = 1.400
	cfg.fwhm_pump = 8.0
	cfg.fwhm_probe = 30.0
	cfg.z_total = 7000.0
	# Choose n_g close to the pump index so that ω'(ω) changes sign across the spectrum (horizon condition).
	cfg.n_g = float(cfg.n(cfg.omega0(cfg.lambda_pump)) + 5e-6)
	cfg.use_comoving_frame = True
	cfg.enforce_analytic = True

	if fast:
		cfg.Nt = 2**13
		cfg.T_window = 1600.0
		cfg.dz = 10.0
	else:
		cfg.Nt = 2**15
		cfg.T_window = 3176.0
		cfg.dz = 0.5

	return cfg


def default_config() -> Config:
	"""Return the default configuration used by `main.py`."""
	return paper_config(fast=True)

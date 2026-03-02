"""Numerical solvers for pulse propagation.

There are two conceptually different propagation models in this repository:

1) old "shift interaction" demo:
   - truncated quadratic dispersion
   - probe evolves in a prescribed potential u(t)

2) Full analytic-signal UPPE with Kerr nonlinearity (paper Methods, Eq. (A.3)):
   - full dispersion beta(omega)=n(omega)*omega/c
   - analytic signal a(t) contains only positive laboratory frequencies
   - Kerr term is evaluated as

	(a^3 + 3|a|^2 a + 3|a|^2 a*)_{+}

   where (...)_{+} denotes a positive-frequency projection (Heaviside filter).

The Hawking / backreaction simulations use (2).
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Tuple

from config import Config

# Helpers: grids and projections

def make_time_grid(cfg: Config) -> np.ndarray:
	"""Return the time grid t (fs) centered at 0."""
	dt = cfg.dt()
	# endpoint=False keeps FFT periodicity clean
	t = (np.arange(cfg.Nt) - cfg.Nt // 2) * dt
	return t


def make_omega_grid(t: np.ndarray) -> np.ndarray:
	"""Return the FFT angular-frequency grid omega (rad/fs)."""
	dt = float(t[1] - t[0])
	freqs = np.fft.fftfreq(t.size, d=dt)
	omega = 2.0 * np.pi * freqs
	return omega


def positive_frequency_mask(omega: np.ndarray) -> np.ndarray:
	"""Return a boolean mask selecting positive frequencies (omega >= 0)."""
	omega = np.asarray(omega)
	return omega >= 0.0


def project_positive(A_w: np.ndarray, omega: np.ndarray) -> np.ndarray:
	"""Zero out negative-frequency components."""
	mask = positive_frequency_mask(omega)
	out = np.zeros_like(A_w)
	out[mask] = A_w[mask]
	return out

# Full analytic-signal UPPE model

def kerr_nonlinearity_time(a_t: np.ndarray) -> np.ndarray:
	"""Return the cubic Kerr term in time as in Methods Eq. (A.3).

	NL(t) = a^3 + 3|a|^2 a + 3|a|^2 a*

	The positive-frequency projection is applied after Fourier transform.
	"""
	abs2 = np.abs(a_t) ** 2
	return a_t ** 3 + 3.0 * abs2 * a_t + 3.0 * abs2 * np.conj(a_t)


def rhs_uppe(A_w: np.ndarray, omega: np.ndarray, beta_eff: np.ndarray, theta: np.ndarray,
			 cfg: Config) -> np.ndarray:
	"""Right-hand side for the analytic-signal UPPE in the spectral domain.

	dA_w/dz = -i beta_eff(omega) A_w - i theta(omega) NL_w,+
	"""
	# time-domain field
	a_t = np.fft.ifft(A_w)
	NL_t = kerr_nonlinearity_time(a_t)
	NL_w = np.fft.fft(NL_t)
	if cfg.enforce_analytic:
		NL_w = project_positive(NL_w, omega)
	return -1j * (beta_eff * A_w + theta * NL_w)


def propagate_uppe(a0_t: np.ndarray, cfg: Config) -> Dict[str, np.ndarray]:
	"""Propagate an initial analytic signal a0(t) through the fibre.

	Parameters
	- a0_t: complex analytic signal at z=0 (time domain)
	- cfg: Config

	Returns a dictionary with keys:
	- t, omega: grids
	- a0_t, a0_w: input fields
	- a1_t, a1_w: output fields
	"""
	t = make_time_grid(cfg)
	omega = make_omega_grid(t)
	A_w = np.fft.fft(np.asarray(a0_t, dtype=complex))

	# enforce analytic signal at the input (positive laboratory frequencies only)
	if cfg.enforce_analytic:
		A_w = project_positive(A_w, omega)

	beta = cfg.beta(omega)
	if cfg.use_comoving_frame:
		beta = beta - omega / cfg.u_pump()

	theta = cfg.kerr_theta(omega)

	zsteps = cfg.zsteps()
	dz = float(cfg.z_total) / float(max(zsteps, 1))

	if cfg.verbose:
		print(f"Nt={cfg.Nt}, dt={cfg.dt():.4f} fs, zsteps={zsteps}, dz={dz:.3f} um")

	if cfg.method.upper() == "RK4":
		# fixed-step classical RK4 on the full RHS (4 FFT pairs per step)
		for _ in range(zsteps):
			k1 = rhs_uppe(A_w, omega, beta, theta, cfg)
			k2 = rhs_uppe(A_w + 0.5 * dz * k1, omega, beta, theta, cfg)
			k3 = rhs_uppe(A_w + 0.5 * dz * k2, omega, beta, theta, cfg)
			k4 = rhs_uppe(A_w + dz * k3, omega, beta, theta, cfg)
			A_w = A_w + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
			if cfg.enforce_analytic:
				A_w = project_positive(A_w, omega)

	else:
		# Strang-like split step: linear half-step in frequency + nonlinear Euler step
		lin_half = np.exp(-1j * beta * dz * 0.5)
		for _ in range(zsteps):
			A_w = A_w * lin_half

			# nonlinear step (evaluated via FFTs, equivalent to frequency-domain convolution)
			a_t = np.fft.ifft(A_w)
			NL_t = kerr_nonlinearity_time(a_t)
			NL_w = np.fft.fft(NL_t)
			if cfg.enforce_analytic:
				NL_w = project_positive(NL_w, omega)
			A_w = A_w + (-1j * dz) * (theta * NL_w)
			if cfg.enforce_analytic:
				A_w = project_positive(A_w, omega)

			A_w = A_w * lin_half

	# output
	a1_t = np.fft.ifft(A_w)
	out = {
		"t": t,
		"omega": omega,
		"a0_t": np.asarray(a0_t, dtype=complex),
		"a0_w": np.fft.fft(np.asarray(a0_t, dtype=complex)),
		"a1_t": a1_t,
		"a1_w": A_w,
	}
	return out


# Legacy entry point (kept intact)

def propagate_Probe_Pulse(t: np.ndarray, omega: np.ndarray,
						  in0_t: np.ndarray, out0_t: np.ndarray, in0_w: np.ndarray, out0_w: np.ndarray,
						  cfg: Config, d: float = 1.0, iteration_index: int = 0, u_t: np.ndarray = None,
						  method: str = "Linear", return_time: bool = True):
	"""Legacy wrapper used by the original demo.

	The Hawking simulation uses `propagate_uppe` instead.
	"""
	# Minimal fix: keep the old behaviour for the Linear case.
	if method == "Linear":
		beta = cfg.beta(omega)
		phi = np.exp(1j * beta * d)
		in1_w = in0_w * phi
		out1_w = out0_w * phi
		if return_time:
			return in1_w, out1_w, np.fft.ifft(in1_w), np.fft.ifft(out1_w)
		return None


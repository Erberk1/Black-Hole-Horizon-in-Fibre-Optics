"""Forward Maxwell Equation (FME) helpers.

This module is not required for the Hawking/backreaction simulation (we use the
analytic-signal UPPE directly), but it is kept because the original repository
contained a spectral propagation demo.

The FME approximation is included for completeness:

	K_z^(FME)(omega, k_perp) = k(omega) - k_perp^2 / (2 k(omega))
	Q^(FME)(omega, k_perp) = omega / (c n(omega))

with k(omega)=beta(omega)=n(omega)*omega/c.
"""

from __future__ import annotations

import numpy as np

from config import Config


def k_of_omega(omega: float | np.ndarray, cfg: Config) -> float | np.ndarray:
	"""Wavevector k(omega) = beta(omega) = n(omega)*omega/c."""
	return cfg.n(omega) * np.asarray(omega) / cfg.c


def Kz_FME(omega: float | np.ndarray, k_perp: float | np.ndarray, cfg: Config) -> np.ndarray:
	"""Compute K_z for the FME approximation."""
	k = k_of_omega(omega, cfg)
	k = np.asarray(k)
	k_perp = np.asarray(k_perp)
	den = np.where(k == 0.0, np.inf, k)
	return k - (k_perp ** 2) / (2.0 * den)


def Q_FME(omega: float | np.ndarray, k_perp: float | np.ndarray, cfg: Config) -> np.ndarray:
	"""Compute Q for the FME approximation: Q = omega / (c n(omega))."""
	omega = np.asarray(omega)
	n = np.asarray(cfg.n(omega))
	den = np.where(n == 0.0, np.inf, n)
	return omega / (cfg.c * den)


def rhs_dE_dz(Ehat: np.ndarray,
			  omega: float | np.ndarray,
			  k_perp: float | np.ndarray,
			  P_hat: np.ndarray | None,
			  cfg: Config) -> np.ndarray:
	"""Compute RHS dEhat/dz for the unidirectional equation (FME)."""
	Kz = Kz_FME(omega, k_perp, cfg)
	term_field = 1j * Kz * Ehat
	if P_hat is None:
		return term_field
	Q = Q_FME(omega, k_perp, cfg)
	source = 1j * Q * P_hat / (2.0 * cfg.eps0)
	return term_field + source

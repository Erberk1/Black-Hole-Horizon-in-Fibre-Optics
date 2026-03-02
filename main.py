"""
This script runs a paper-inspired simulation of stimulated Hawking radiation and its
backreaction in an optical fibre analogue.

What it does

- Builds a two-colour analytic signal a(t)=a_pump(t)+a_probe(t) with sech envelopes.
- Propagates with the analytic-signal UPPE including the full Kerr term (Methods Eq. (A.3)).
- Computes the *theory* Doppler-shifted (co-moving) frequencies and the expected
  Hawking (NHR) and backreaction (DRR) bands using Appendix B:

	ω'_NHR = -ω'_2
	ω'_DRR =  ω'_1 - 2 ω'_2

  together with the Doppler relation (Eq. (1)):

	ω' = (1 - n(ω) u/c) ω.

- Compares simulation vs theory in a 4-panel figure (see plots.Hawking_plots).

Notes

- The paper uses a detailed PCF dispersion model. includes a simple
  n(ω) (config.generate_n_func) so the simulation remains self contained.
  The *comparison* is still meaningful because we use the same n(ω) in both
  theory and simulation.

- The paper's numerical settings (Nt=2^15, dz=0.5 um) are heavy. By default we use
  a faster demo configuration; you can switch to the paper-like settings in
  `paper_config(fast=False)`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from config import default_config, paper_config, Config
from solver import propagate_uppe, make_time_grid, make_omega_grid, project_positive
from plots import Hawking_plots


def sech(x: np.ndarray) -> np.ndarray:
	return 1.0 / np.cosh(x)


def build_initial_fields(cfg: Config, t: np.ndarray) -> dict:
	"""Return pump/probe analytic signals at z=0."""
	pump_amp, probe_amp = cfg.pump_probe_amplitudes()

	T0_1 = cfg.fwhm_to_T0_sech(cfg.fwhm_pump)
	T0_2 = cfg.fwhm_to_T0_sech(cfg.fwhm_probe)

	w1 = cfg.omega0(cfg.lambda_pump)
	w2 = cfg.omega0(cfg.lambda_probe)

	env1 = pump_amp * sech((t - cfg.pump_delay) / T0_1)
	env2 = probe_amp * sech((t - cfg.probe_delay) / T0_2)

	a1 = env1 * np.exp(1j * w1 * t)
	a2 = env2 * np.exp(1j * w2 * t)

	return {
		"a0_pump_t": a1,
		"a0_probe_t": a2,
		"a0_both_t": a1 + a2,
		"w_pump": w1,
		"w_probe": w2,
	}


def solve_lab_omega_from_comoving(cfg: Config, omega_prime_target: float,
							 omega_max: float,
							 ngrid: int = 20000) -> list[float]:
	"""Solve Eq. (1) for omega given a target co-moving frequency omega'.

	We find all roots of f(omega) = omega'(omega) - omega'_target on (0, omega_max).
	"""
	w = np.linspace(1e-6, float(omega_max), int(ngrid))
	f = cfg.omega_comoving(w) - float(omega_prime_target)
	f = np.asarray(f, dtype=float)

	# sign changes indicate a bracket for brentq
	s = np.sign(f)
	jumps = np.where(np.diff(s) != 0)[0]

	roots: list[float] = []
	for j in jumps:
		a = w[j]
		b = w[j + 1]
		fa = f[j]
		fb = f[j + 1]
		if not np.isfinite(fa) or not np.isfinite(fb):
			continue
		if fa == 0.0:
			roots.append(float(a))
			continue
		try:
			root = brentq(lambda ww: float(cfg.omega_comoving(ww) - omega_prime_target), a, b, maxiter=200)
			roots.append(float(root))
		except ValueError:
			pass

	# de-duplicate close roots
	roots = sorted(roots)
	unique: list[float] = []
	for r in roots:
		if not unique or abs(r - unique[-1]) > 1e-4:
			unique.append(r)
	return unique


def hawking_theory(cfg: Config, lambda_probe_um: float) -> dict:
	"""Compute theory NHR/DRR lab frequencies for a given probe wavelength."""
	w1 = cfg.omega0(cfg.lambda_pump)
	w2 = cfg.omega0(lambda_probe_um)

	w1_p = float(cfg.omega_comoving(w1))
	w2_p = float(cfg.omega_comoving(w2))

	# Appendix B (B.10)-(B.11)
	wN_p = -w2_p
	wB_p = w1_p - 2.0 * w2_p

	omega_max = np.pi / cfg.dt() * 0.98
	roots_N = solve_lab_omega_from_comoving(cfg, wN_p, omega_max)
	roots_B = solve_lab_omega_from_comoving(cfg, wB_p, omega_max)

	# choose UV-like solutions (highest omega -> smallest wavelength)
	wN = max(roots_N) if len(roots_N) else np.nan
	wB = max(roots_B) if len(roots_B) else np.nan

	lamN = float(cfg.lambda_from_omega(wN)) if np.isfinite(wN) else np.nan
	lamB = float(cfg.lambda_from_omega(wB)) if np.isfinite(wB) else np.nan

	return {
		"w_pump": w1,
		"w_probe": w2,
		"wprime_pump": w1_p,
		"wprime_probe": w2_p,
		"wprime_NHR": wN_p,
		"wprime_DRR": wB_p,
		"omega_NHR": wN,
		"omega_DRR": wB,
		"lambda_NHR_um": lamN,
		"lambda_DRR_um": lamB,
		"c": cfg.c,
	}


def extract_peak_near(omega: np.ndarray, spectrum: np.ndarray, omega0: float, width: float = 0.25) -> float:
	"""Return the omega position of the maximum of `spectrum` near omega0."""
	if not np.isfinite(omega0):
		return np.nan
	mask = (omega > 0.0) & (omega > omega0 - width) & (omega < omega0 + width)
	if not np.any(mask):
		return np.nan
	j = np.argmax(spectrum[mask])
	return float(omega[mask][j])


def gaussian_template(omega: np.ndarray, centers: list[float], sigma: float = 0.25) -> np.ndarray:
	"""Return a simple sum-of-Gaussians template in omega."""
	tmp = np.zeros_like(omega, dtype=float)
	for c in centers:
		if np.isfinite(c):
			tmp += np.exp(-0.5 * ((omega - c) / sigma) ** 2)
	return tmp


def spectral_correlation(sim: np.ndarray, ref: np.ndarray) -> float:
	"""Return a normalized zero-lag correlation coefficient between two spectra."""
	sim = np.asarray(sim, dtype=float)
	ref = np.asarray(ref, dtype=float)
	m = np.isfinite(sim) & np.isfinite(ref)
	if np.sum(m) < 10:
		return np.nan
	a = sim[m] - np.mean(sim[m])
	b = ref[m] - np.mean(ref[m])
	den = np.sqrt(np.sum(a * a) * np.sum(b * b))
	if den == 0.0:
		return np.nan
	return float(np.sum(a * b) / den)


def time_xcorr(x: np.ndarray, y: np.ndarray, dt: float) -> dict:
	"""FFT-based linear cross-correlation."""
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=float)
	x = x - np.mean(x)
	y = y - np.mean(y)

	n = x.size
	m = 2 * n
	X = np.fft.fft(x, n=m)
	Y = np.fft.fft(y, n=m)
	corr = np.fft.ifft(X * np.conj(Y)).real

	# shift to lags in [-(n-1), ..., +(n-1)]
	corr = np.concatenate((corr[-(n - 1):], corr[:n]))
	lags = np.arange(-(n - 1), n)
	delay = lags * dt

	if np.max(np.abs(corr)) > 0:
		corr_n = corr / np.max(np.abs(corr))
	else:
		corr_n = corr

	return {
		"delay_fs": delay,
		"corr": corr,
		"corr_norm": corr_n,
	}


def spectral_xcorr(x: np.ndarray, y: np.ndarray, domega: float) -> dict:
	"""FFT-based spectral cross-correlation as a function of Δω (rad/fs)."""
	out = time_xcorr(x, y, domega)
	return {
		"shift_radfs": out["delay_fs"],
		"corr_spec": out["corr"],
		"corr_spec_norm": out["corr_norm"],
	}


def run_single(cfg: Config) -> tuple[dict, dict, dict]:
	"""Run a single pump-only and pump+probe simulation."""

	t = make_time_grid(cfg)
	omega = make_omega_grid(t)

	init = build_initial_fields(cfg, t)

	# propagate pump-only
	res_pump = propagate_uppe(init["a0_pump_t"], cfg)
	A_pump_w = res_pump["a1_w"]

	# propagate pump+probe
	res_both = propagate_uppe(init["a0_both_t"], cfg)
	A_both_w = res_both["a1_w"]

	# theory for this probe wavelength
	theory = hawking_theory(cfg, cfg.lambda_probe)

	# build theory template in omega and store for plotting
	template = gaussian_template(omega, [theory["omega_NHR"], theory["omega_DRR"]], sigma=0.25)
	theory["template_uv"] = template

	# stimulated spectrum (intensity difference)
	S_stim = np.maximum(np.abs(A_both_w) ** 2 - np.abs(A_pump_w) ** 2, 0.0)

	# approximate stimulated field (complex) by subtraction for time-domain filtering
	A_stim_w = A_both_w - A_pump_w
	if cfg.enforce_analytic:
		A_stim_w = project_positive(A_stim_w, omega)

	# bandpass around theory UV bands (NHR and DRR)
	fN = np.exp(-0.5 * ((omega - theory["omega_NHR"]) / 0.40) ** 2)
	fB = np.exp(-0.5 * ((omega - theory["omega_DRR"]) / 0.40) ** 2)

	aN_t = np.fft.ifft(A_stim_w * fN)
	aB_t = np.fft.ifft(A_stim_w * fB)

	IN = np.abs(aN_t) ** 2
	IB = np.abs(aB_t) ** 2

	corr = time_xcorr(IN, IB, cfg.dt())

	# collect for plotting
	result = {
		"t": t,
		"omega": omega,
		"a0_pump_t": init["a0_pump_t"],
		"a0_probe_t": init["a0_probe_t"],
		"a0_both_t": init["a0_both_t"],
		"A_pump_w": A_pump_w,
		"A_both_w": A_both_w,
		"S_stim": S_stim,
		"A_stim_w": A_stim_w,
	}

	# compute a single-number spectral similarity (stimulated UV vs theory template)
	pos = omega > 0.0
	corr["spectral_corr"] = spectral_correlation(S_stim[pos], template[pos])
	# Cross-correlation curve: stimulated UV spectrum vs the theory template (expected Hawking partners).
	if np.isfinite(theory.get("omega_NHR", np.nan)) and np.isfinite(theory.get("omega_DRR", np.nan)):
		wmin = min(theory["omega_NHR"], theory["omega_DRR"]) - 2.0
		wmax = max(theory["omega_NHR"], theory["omega_DRR"]) + 2.0
		spec_mask = (omega > 0.0) & (omega > wmin) & (omega < wmax)
	else:
		lam = cfg.lambda_from_omega(omega)
		spec_mask = (omega > 0.0) & (lam > 0.18) & (lam < 0.50)

	if np.any(spec_mask):
		domega = float(omega[1] - omega[0])
		spec = spectral_xcorr(S_stim[spec_mask], template[spec_mask], domega)
		corr.update(spec)
		jmax = int(np.argmax(spec["corr_spec_norm"]))
		corr["spec_shift_at_max"] = float(spec["shift_radfs"][jmax])
		corr["spec_maxcorr"] = float(spec["corr_spec_norm"][jmax])


	return result, theory, corr


def run_sweep(cfg: Config, lambda_list_um: list[float]) -> dict:
	"""Sweep probe wavelengths and compare peak locations to theory."""

	t = make_time_grid(cfg)
	omega = make_omega_grid(t)

	# propagate pump-only once
	init0 = build_initial_fields(cfg, t)
	res_pump = propagate_uppe(init0["a0_pump_t"], cfg)
	A_pump_w = res_pump["a1_w"]

	out = {
		"lambda_probe_um": [],
		"theory_NHR_um": [],
		"theory_DRR_um": [],
		"sim_NHR_um": [],
		"sim_DRR_um": [],
		"spectral_corr": [],
	}

	for lam2 in lambda_list_um:
		cfg.lambda_probe = float(lam2)

		init = build_initial_fields(cfg, t)
		res_both = propagate_uppe(init["a0_both_t"], cfg)
		A_both_w = res_both["a1_w"]

		theory = hawking_theory(cfg, lam2)
		S_stim = np.maximum(np.abs(A_both_w) ** 2 - np.abs(A_pump_w) ** 2, 0.0)

		# peaks near theory (use non-overlapping windows set by the theory separation)
		sep = abs(theory["omega_NHR"] - theory["omega_DRR"])
		w_width = max(0.03, 0.45 * sep)
		wN_sim = extract_peak_near(omega, S_stim, theory["omega_NHR"], width=w_width)
		wB_sim = extract_peak_near(omega, S_stim, theory["omega_DRR"], width=w_width)

		lamN_sim = float(cfg.lambda_from_omega(wN_sim)) if np.isfinite(wN_sim) else np.nan
		lamB_sim = float(cfg.lambda_from_omega(wB_sim)) if np.isfinite(wB_sim) else np.nan

		template = gaussian_template(omega, [theory["omega_NHR"], theory["omega_DRR"]], sigma=0.25)
		pos = omega > 0.0
		c_spec = spectral_correlation(S_stim[pos], template[pos])

		out["lambda_probe_um"].append(float(lam2))
		out["theory_NHR_um"].append(float(theory["lambda_NHR_um"]))
		out["theory_DRR_um"].append(float(theory["lambda_DRR_um"]))
		out["sim_NHR_um"].append(lamN_sim)
		out["sim_DRR_um"].append(lamB_sim)
		out["spectral_corr"].append(c_spec)

	return out


if __name__ == "__main__":
	# Use the fast demo config by default.
	cfg = default_config()

	# Single run at the current cfg.lambda_probe for panels (1)-(3)
	result, theory, corr = run_single(cfg)

	# Probe sweep for panel (4). Use the paper list; shorten it if you want a faster run.
	probe_list = [1.10, 1.20, 1.30, 1.40, 1.45, 1.60]

	# a paper-like resolution, use:
	# cfg = paper_config(fast=False)
	# probe_list = [1.10, 1.20, 1.30, 1.40, 1.45, 1.60]

	sweep = run_sweep(cfg, probe_list)

	# Compose the figure
	Hawking_plots(
		result_single={
			"t": result["t"],
			"omega": result["omega"],
			"a0_pump_t": result["a0_pump_t"],
			"a0_probe_t": result["a0_probe_t"],
			"a0_both_t": result["a0_both_t"],
			"A_pump_w": result["A_pump_w"],
			"A_both_w": result["A_both_w"],
		},
		theory_single=theory,
		corr_single=corr,
		sweep=sweep,
		filename="hawking_output.png",
	)

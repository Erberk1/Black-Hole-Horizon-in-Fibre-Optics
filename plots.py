import numpy as np
import matplotlib.pyplot as plt


def _omega_to_lambda_um(omega: np.ndarray, c_um_per_fs: float) -> np.ndarray:
	"""Convert omega (rad/fs) to wavelength (um) for omega>0."""
	omega = np.asarray(omega, dtype=float)
	lam = np.full_like(omega, np.inf, dtype=float)
	mask = omega > 0.0
	lam[mask] = 2.0 * np.pi * c_um_per_fs / omega[mask]
	return lam


def _normalize(x: np.ndarray) -> np.ndarray:
	x = np.asarray(x, dtype=float)
	x = x - np.nanmin(x)
	m = np.nanmax(x)
	if m == 0.0:
		return x
	return x / m


def Hawking_plots(result_single: dict,
				  theory_single: dict,
				  corr_single: dict,
				  sweep: dict | None = None,
				  filename: str = "hawking_output.png"):
	"""Create the 4-panel Hawking/backreaction summary figure.

	Panels:
	1) Input pump+probe in time
	2) Output spectra (pump-only vs pump+probe) with theory markers
	3) Cross-correlation of bandpassed time envelopes (NHR vs DRR)
	4) Theory vs simulation peak locations vs probe wavelength (if sweep provided)
	   or, if no sweep: UV spectrum overlay with the theory template.
	"""

	t = result_single["t"]
	omega = result_single["omega"]
	c = theory_single["c"]

	lam = _omega_to_lambda_um(omega, c)
	pos = omega > 0.0

	# Spectra
	S_pump = np.abs(result_single["A_pump_w"]) ** 2
	S_both = np.abs(result_single["A_both_w"]) ** 2
	S_stim = np.maximum(S_both - S_pump, 0.0)

	# Sort by wavelength (more intuitive axis)
	idx = np.argsort(lam[pos])
	lam_p = lam[pos][idx]
	Sp = S_pump[pos][idx]
	Sb = S_both[pos][idx]
	Ss = S_stim[pos][idx]

	# Theory markers (um)
	lam_NHR = theory_single.get("lambda_NHR_um", None)
	lam_DRR = theory_single.get("lambda_DRR_um", None)

	fig, axes = plt.subplots(4, 1, figsize=(10, 12), constrained_layout=True)

	# (1) Time domain
	axes[0].plot(t, np.real(result_single["a0_pump_t"]), label="Re[pump] @ z=0")
	axes[0].plot(t, np.real(result_single["a0_probe_t"]), label="Re[probe] @ z=0")
	axes[0].plot(t, np.real(result_single["a0_both_t"]), label="Re[pump+probe] @ z=0", alpha=0.7)
	axes[0].set_xlabel("retarded time τ (fs)")
	axes[0].set_ylabel("Re[a(τ)]")
	axes[0].grid(True, alpha=0.3)
	axes[0].legend(loc="upper right")

	# (2) Output spectra (UV)
	# Focus on the UV window where the Hawking / backreaction partners appear.
	uv_mask = (lam_p >= 0.18) & (lam_p <= 0.50)
	lam_uv = lam_p[uv_mask]
	Sp_uv = Sp[uv_mask]
	Sb_uv = Sb[uv_mask]
	Ss_uv = Ss[uv_mask]

	axes[1].plot(lam_uv, _normalize(Sp_uv), label="pump-only |A(ω)|² (UV norm)")
	axes[1].plot(lam_uv, _normalize(Sb_uv), label="pump+probe |A(ω)|² (UV norm)")
	axes[1].plot(lam_uv, _normalize(Ss_uv), label="stimulated (diff) (UV norm)")
	axes[1].set_xlim(0.18, 0.50)
	axes[1].set_xlabel("wavelength λ (um)")
	axes[1].set_ylabel("normalized spectral intensity (UV)")
	axes[1].grid(True, alpha=0.3)
	if lam_NHR is not None:
		axes[1].axvline(lam_NHR, linestyle="--", linewidth=1.2, label="theory NHR")
	if lam_DRR is not None:
		axes[1].axvline(lam_DRR, linestyle=":", linewidth=1.2, label="theory DRR")
	axes[1].legend(loc="upper right")
	# Inset: spectral cross-correlation between the stimulated UV spectrum and the theory template.
	if ("shift_radfs" in corr_single) and ("corr_spec_norm" in corr_single):
		axins = axes[1].inset_axes([0.62, 0.10, 0.35, 0.35])
		axins.plot(corr_single["shift_radfs"], corr_single["corr_spec_norm"])
		if "spec_shift_at_max" in corr_single:
			axins.axvline(corr_single["spec_shift_at_max"], linestyle="--", linewidth=1.0)
		axins.set_title("spectral xcorr", fontsize=8)
		axins.set_xlabel("Δω (rad/fs)", fontsize=7)
		axins.set_ylabel("xcorr", fontsize=7)
		axins.tick_params(axis="both", labelsize=7)
		axins.grid(True, alpha=0.3)


	# (3) Time-envelope correlation
	
	axes[2].plot(corr_single["delay_fs"], corr_single["corr_norm"], label="xcorr(I_NHR, I_DRR)")
	axes[2].set_xlabel("delay (fs)")
	axes[2].set_ylabel("normalized cross-correlation")
	axes[2].grid(True, alpha=0.3)
	axes[2].legend(loc="upper right")

	# (4) Theory vs simulation (sweep or overlay)
	if sweep is not None:
		# peak locations vs probe wavelength
		lam_probe = np.asarray(sweep["lambda_probe_um"], dtype=float)
		th_N = np.asarray(sweep["theory_NHR_um"], dtype=float)
		th_B = np.asarray(sweep["theory_DRR_um"], dtype=float)
		sim_N = np.asarray(sweep["sim_NHR_um"], dtype=float)
		sim_B = np.asarray(sweep["sim_DRR_um"], dtype=float)

		axes[3].plot(lam_probe, th_N, marker="o", linestyle="--", label="theory NHR")
		axes[3].plot(lam_probe, th_B, marker="o", linestyle=":", label="theory DRR")
		axes[3].plot(lam_probe, sim_N, marker="x", linestyle="-", label="sim NHR")
		axes[3].plot(lam_probe, sim_B, marker="x", linestyle="-", label="sim DRR")
		axes[3].set_xlabel("probe wavelength λ₂ (um)")
		axes[3].set_ylabel("UV peak wavelength (um)")
		axes[3].grid(True, alpha=0.3)
		axes[3].legend(loc="upper right")

		# correlation coefficient as a quick similarity check
		def _corr(a, b):
			m = np.isfinite(a) & np.isfinite(b)
			if np.sum(m) < 2:
				return np.nan
			A = a[m] - np.mean(a[m])
			B = b[m] - np.mean(b[m])
			den = np.sqrt(np.sum(A * A) * np.sum(B * B))
			if den == 0:
				return np.nan
			return float(np.sum(A * B) / den)

		rN = _corr(sim_N, th_N)
		rB = _corr(sim_B, th_B)
		axes[3].set_title(f"peak-location similarity: corr(NHR)={rN:.3f}, corr(DRR)={rB:.3f}")

	else:
		# overlay UV stimulated spectrum with a simple theory template
		template = theory_single.get("template_uv", None)
		if template is None:
			template = np.zeros_like(Ss)

		Tt = _normalize(template[pos][idx])
		axes[3].plot(lam_p, _normalize(Ss), label="stimulated UV spectrum (norm)")
		axes[3].plot(lam_p, Tt, label="theory template (norm)")
		axes[3].set_xlim(0.18, 0.35)
		axes[3].set_xlabel("wavelength λ (um)")
		axes[3].set_ylabel("normalized amplitude")
		axes[3].grid(True, alpha=0.3)
		axes[3].legend(loc="upper right")

	fig.savefig(filename, dpi=200)
	print(f"Saved {filename}")
	plt.show()


# Old plotting helpers


def Linear_plots(t, w, A_t, A_w, A_Ltheory, A_w_Ltheory, cfg):
	fig, axes = plt.subplots(3, 1, figsize=(9, 6), constrained_layout=True)

	axes[0].plot(t, A_t[0,0].real, label="Input E(z0)")
	axes[0].plot(t, A_Ltheory.real, label=f"E_theory(z=max) after {1} mm from the pump")
	axes[0].set_xlabel("time (fs)")
	axes[0].set_ylabel("Real E")
	axes[0].legend()
	axes[0].grid(True, alpha=0.3)

	I0 = np.abs(A_t[0,0].real) ** 2
	I1 = np.abs(A_t[0,-1].real) ** 2
	axes[1].plot(t, I0 / I0.max(), label="Input |E(z0)|^2 (norm)")
	axes[1].plot(t, I1 / I0.max(), label=f"After {1} mm |Eout(z=max)|^2 (norm)")
	axes[1].set_xlabel("time (fs)")
	axes[1].set_ylabel("Normalized intensity")
	axes[1].legend()
	axes[1].grid(True, alpha=0.3)

	freq_PHz = w / (2.0 * np.pi)
	axes[2].plot(freq_PHz, A_w[0,0].real, label="a(ω) before propagation")
	axes[2].plot(freq_PHz, A_w_Ltheory, label="a_theory(ω) before propagation")
	axes[2].plot(freq_PHz, A_w[0,-1].real, label="a(ω) after propagation")
	axes[2].set_xlabel("frequency (PHz)")
	axes[2].set_ylabel("Real Spectral amplitude")
	axes[2].legend()
	axes[2].grid(True, alpha=0.3)

	fig.savefig("demo_output.png", dpi=200)
	print("Saved demo_output.png")
	plt.show()

import numpy as np
from scipy.special import eval_jacobi
from config import Config



def Pump_intesity_omegadomain(omega, cfg: Config):
    """Return the intensity of the pump pulse in the omega domain"""
    omega = np.asarray(omega)
    I_w = np.zeros_like(omega)
    for i, w in enumerate(omega):
        if w == 0:
            I_w[i] = 0
        else:
            I_w[i] = cfg.I_pump * cfg.tau0 * (np.pi * cfg.tau0 * omega[i]) / (np.sinh(np.pi * cfg.tau0 * omega[i] * 0.5))
    return I_w


def Probe_envelope(omega: float | np.ndarray, zeta, in0, out0, I_w):
    """Return the envelope of the probe pulse in the omega domain"""
    omega = np.asarray(omega)
    zeta = np.asarray(zeta)
    in_w = in0 * np.cos(I_w * zeta) - out0 * np.sin(I_w * zeta)
    out_w = out0 * np.cos(I_w * zeta) + in0 * np.sin(I_w * zeta)
    return in_w, out_w

def omega_prime(omega: float | np.ndarray, cfg: Config):
    """Return the shifted angular frequency omega'"""
    # Use the config's refractive-index accessor which falls back to n0
    # when no dispersive function is provided.
    if cfg.truncate_beta:
        # For the truncated case, we assume the spectrum is narrow and use a Taylor expansion around omega=0
        return cfg.sign * cfg.L_source * omega ** 2
    return omega * (1 + cfg.n(omega) / cfg.n_g)


def RK4(omega_prime: float | np.ndarray, A0_w, u_t,zeta, h, cfg: Config):
    """Return the envelope of the probe pulse in the omega domain using RK45 method"""


    omega_prime = np.asarray(omega_prime)


    def RHS(A_w, zeta):
        A_t = np.fft.ifft(A_w)
        NL_t = u_t * A_t
        NL_w = np.fft.fft(NL_t)
        return 1j * omega_prime * A_w + 1j * cfg.NL_source * NL_w

    k1 = RHS(A0_w, zeta)
    k2 = RHS(A0_w + 0.5*h*k1, zeta + 0.5*h)
    k3 = RHS(A0_w + 0.5*h*k2, zeta + 0.5*h)
    k4 = RHS(A0_w + h*k3, zeta + h)

    A1_w = A0_w + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

    return A1_w


# For the analytic solution of the truncated case where omega spectrum in small
def energy(cfg: Config, n: int):
    return -(cfg.L * cfg.I_ratio/ (2*cfg.L_d)) * (cfg.s - n)**2
    
def psi(cfg: Config, n, x):
    return (1 / np.cosh(np.sqrt(cfg.I_ratio)*x)**(cfg.s - n) * \
           eval_jacobi(n, cfg.s - n, cfg.s - n, np.tanh(np.sqrt(cfg.I_ratio)*x)))
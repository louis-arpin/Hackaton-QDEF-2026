"""Magnétomètre fluxgate triaxial. Entrée et sortie en teslas, temps en secondes."""
import math
import random

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


def init_fluxgate(b_pink=3.5e-12, f_min=1e-4, f_max=20., n_poles=12, seed=None):
    """Initialise les pôles du bruit rose à l'équilibre et la dérive à zéro."""
    if not (0 < f_min < f_max and isinstance(n_poles, int) and n_poles >= 2 and b_pink >= 0):
        raise ValueError("Il faut 0 < f_min < f_max, au moins deux pôles et b_pink >= 0.")
    rng = random.Random(seed)
    rapport = (f_max / f_min) ** (1 / (n_poles - 1))
    variance = b_pink ** 2 * math.log(rapport)
    etat = dict(rng=rng, dx=0., dy=0., dz=0., var_pole=variance, b_pink_ref=b_pink,
                taus=[rapport**m / (2 * math.pi * f_max) for m in range(n_poles)])
    for axe in "xyz":
        etat["pink_" + axe] = [math.sqrt(variance) * rng.gauss(0, 1) for _ in range(n_poles)]
    return etat


def avancer_etat_fluxgate(etat, dt, b_pink=3.5e-12, k_rw=0.08e-12):
    """Fait avancer l'état interne (bruit rose et dérive) sur un intervalle dt sans mesure."""
    if dt <= 0:
        raise ValueError("dt doit être strictement positif.")
    gauss = etat["rng"].gauss
    if b_pink > 0 and etat["b_pink_ref"] > 0:
        for m, tau in enumerate(etat["taus"]):
            a = math.exp(-dt / tau)
            sigma = math.sqrt(etat["var_pole"] * (-math.expm1(-2 * dt / tau)))
            for axe in "xyz":
                poles = etat["pink_" + axe]
                poles[m] = a * poles[m] + sigma * gauss(0, 1)
    for axe in "xyz":
        etat["d" + axe] += math.sqrt(3 * dt) * k_rw * gauss(0, 1)


def mesurer_fluxgate(dt, Bx, By, Bz, delta_T, etat, alpha_scale=8.2e-6,
                     beta_offset=(0.3e-9, -0.25e-9, 0.35e-9), alpha_ortho_deg=0.0005,
                     b_white=3e-12, b_pink=3.5e-12, k_rw=0.08e-12,
                     full_scale=100e-6, adc_bits=None,
                     offset_statique=(0.0, 0.0, 0.0),
                     echelle_statique=(0.0, 0.0, 0.0),
                     ortho_statique_deg=(0.0, 0.0, 0.0)):
    """Une lecture. delta_T est l'écart de température (K). L'état évolue à chaque appel."""
    if dt <= 0 or full_scale <= 0 or (adc_bits is not None and
            (not isinstance(adc_bits, int) or adc_bits < 1)):
        raise ValueError("Vérifier dt, full_scale et la résolution du convertisseur.")
    gauss = etat["rng"].gauss
    th_yx = math.radians(ortho_statique_deg[0] + alpha_ortho_deg * delta_T)
    th_zx = math.radians(ortho_statique_deg[1] + alpha_ortho_deg * delta_T)
    th_zy = math.radians(ortho_statique_deg[2] + alpha_ortho_deg * delta_T)
    c_zx = math.cos(th_zx)
    entree = (
        Bx,
        math.sin(th_yx) * Bx + math.cos(th_yx) * By,
        math.sin(th_zx) * Bx + math.sin(th_zy) * c_zx * By + c_zx * math.cos(th_zy) * Bz,
    )
    blanc = [b_white / math.sqrt(2 * dt) * gauss(0, 1) for _ in entree]

    # Les pôles AR(1) ont des échelles de temps distinctes, leur somme approche un bruit rose.
    rose = [0., 0., 0.]
    if b_pink > 0 and etat["b_pink_ref"] > 0:
        for m, tau in enumerate(etat["taus"]):
            a = math.exp(-dt / tau)
            sigma = math.sqrt(etat["var_pole"] * (-math.expm1(-2 * dt / tau)))
            for i, axe in enumerate("xyz"):
                poles = etat["pink_" + axe]
                poles[m] = a * poles[m] + sigma * gauss(0, 1)
                rose[i] += poles[m]
        rose = [p * b_pink / etat["b_pink_ref"] for p in rose]

    mesures = []
    for i, axe in enumerate("xyz"):
        etat["d" + axe] += math.sqrt(3 * dt) * k_rw * gauss(0, 1)
        gain = 1.0 + echelle_statique[i] + alpha_scale * delta_T
        val = (gain * entree[i] + offset_statique[i] + beta_offset[i] * delta_T
               + blanc[i] + rose[i] + etat["d" + axe])
        val = max(-full_scale, min(full_scale, val))
        if adc_bits is not None:
            pas = 2 * full_scale / 2**adc_bits
            val = round(val / pas) * pas
        mesures.append(val)
    return tuple(mesures)


@njit(cache=True)
def _boucle_fluxgate_serie(
    B_xyz_T: np.ndarray,
    deltas_T: np.ndarray,
    dt: float,
    pink_state: np.ndarray,
    d_state: np.ndarray,
    a_poles: np.ndarray,
    sigma_poles: np.ndarray,
    pink_scale: float,
    has_pink: bool,
    z_white: np.ndarray,
    z_pink: np.ndarray,
    z_rw: np.ndarray,
    alpha_scale: float,
    beta_offset: np.ndarray,
    alpha_ortho_deg: float,
    sigma_white: float,
    sigma_rw: float,
    full_scale: float,
    adc_bits: int,
    offset_statique: np.ndarray,
    echelle_statique: np.ndarray,
    ortho_statique_deg: np.ndarray,
) -> np.ndarray:
    n = B_xyz_T.shape[0]
    n_poles = pink_state.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    deg2rad = math.pi / 180.0
    pas_adc = (2.0 * full_scale / (2.0 ** adc_bits)) if adc_bits > 0 else 0.0

    for k in range(n):
        dT = deltas_T[k]
        Bx = B_xyz_T[k, 0]
        By = B_xyz_T[k, 1]
        Bz = B_xyz_T[k, 2]

        th_yx = (ortho_statique_deg[0] + alpha_ortho_deg * dT) * deg2rad
        th_zx = (ortho_statique_deg[1] + alpha_ortho_deg * dT) * deg2rad
        th_zy = (ortho_statique_deg[2] + alpha_ortho_deg * dT) * deg2rad
        c_zx = math.cos(th_zx)
        e0 = Bx
        e1 = math.sin(th_yx) * Bx + math.cos(th_yx) * By
        e2 = math.sin(th_zx) * Bx + math.sin(th_zy) * c_zx * By + c_zx * math.cos(th_zy) * Bz

        r0 = 0.0
        r1 = 0.0
        r2 = 0.0
        if has_pink:
            for m in range(n_poles):
                am = a_poles[m]
                sm = sigma_poles[m]
                p0 = am * pink_state[m, 0] + sm * z_pink[k, m, 0]
                p1 = am * pink_state[m, 1] + sm * z_pink[k, m, 1]
                p2 = am * pink_state[m, 2] + sm * z_pink[k, m, 2]
                pink_state[m, 0] = p0
                pink_state[m, 1] = p1
                pink_state[m, 2] = p2
                r0 += p0
                r1 += p1
                r2 += p2
            r0 *= pink_scale
            r1 *= pink_scale
            r2 *= pink_scale

        d_state[0] += sigma_rw * z_rw[k, 0]
        d_state[1] += sigma_rw * z_rw[k, 1]
        d_state[2] += sigma_rw * z_rw[k, 2]

        g0 = 1.0 + echelle_statique[0] + alpha_scale * dT
        g1 = 1.0 + echelle_statique[1] + alpha_scale * dT
        g2 = 1.0 + echelle_statique[2] + alpha_scale * dT

        v0 = g0 * e0 + offset_statique[0] + beta_offset[0] * dT + sigma_white * z_white[k, 0] + r0 + d_state[0]
        v1 = g1 * e1 + offset_statique[1] + beta_offset[1] * dT + sigma_white * z_white[k, 1] + r1 + d_state[1]
        v2 = g2 * e2 + offset_statique[2] + beta_offset[2] * dT + sigma_white * z_white[k, 2] + r2 + d_state[2]

        if v0 > full_scale:
            v0 = full_scale
        elif v0 < -full_scale:
            v0 = -full_scale
        if v1 > full_scale:
            v1 = full_scale
        elif v1 < -full_scale:
            v1 = -full_scale
        if v2 > full_scale:
            v2 = full_scale
        elif v2 < -full_scale:
            v2 = -full_scale

        if adc_bits > 0:
            v0 = round(v0 / pas_adc) * pas_adc
            v1 = round(v1 / pas_adc) * pas_adc
            v2 = round(v2 / pas_adc) * pas_adc

        out[k, 0] = v0
        out[k, 1] = v1
        out[k, 2] = v2

    return out


def mesurer_fluxgate_serie(
    dt,
    B_xyz_T,
    deltas_T,
    etat,
    alpha_scale=8.2e-6,
    beta_offset=(0.3e-9, -0.25e-9, 0.35e-9),
    alpha_ortho_deg=0.0005,
    b_white=3e-12,
    b_pink=3.5e-12,
    k_rw=0.08e-12,
    full_scale=100e-6,
    adc_bits=None,
    offset_statique=(0.0, 0.0, 0.0),
    echelle_statique=(0.0, 0.0, 0.0),
    ortho_statique_deg=(0.0, 0.0, 0.0),
):
    """Version vectorisée / compilée de mesurer_fluxgate pour un segment continu (N, 3) en Teslas."""
    if dt <= 0 or full_scale <= 0 or (
        adc_bits is not None and (not isinstance(adc_bits, int) or adc_bits < 1)
    ):
        raise ValueError("Vérifier dt, full_scale et la résolution du convertisseur.")

    B_arr = np.ascontiguousarray(B_xyz_T, dtype=np.float64)
    if B_arr.ndim != 2 or B_arr.shape[1] != 3:
        raise ValueError(f"B_xyz_T doit être de shape (N, 3), reçu {B_arr.shape}")
    n = B_arr.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)

    dT_arr = np.broadcast_to(np.asarray(deltas_T, dtype=np.float64), (n,))
    dT_arr = np.ascontiguousarray(dT_arr, dtype=np.float64)

    np_rng = etat.get("np_rng")
    if np_rng is None:
        np_rng = np.random.default_rng(etat["rng"].randrange(2 ** 63))
        etat["np_rng"] = np_rng

    has_pink = bool(b_pink > 0 and etat["b_pink_ref"] > 0)
    n_poles = len(etat["taus"])
    pink_state = np.ascontiguousarray(
        np.column_stack([np.asarray(etat["pink_" + axe], dtype=np.float64) for axe in "xyz"]),
        dtype=np.float64,
    )
    d_state = np.array([etat["dx"], etat["dy"], etat["dz"]], dtype=np.float64)
    a_poles = np.array([math.exp(-dt / tau) for tau in etat["taus"]], dtype=np.float64)
    sigma_poles = np.array(
        [math.sqrt(etat["var_pole"] * (-math.expm1(-2 * dt / tau))) for tau in etat["taus"]],
        dtype=np.float64,
    )
    pink_scale = float(b_pink / etat["b_pink_ref"]) if has_pink else 0.0

    z_white = np_rng.standard_normal((n, 3))
    z_pink = np_rng.standard_normal((n, n_poles, 3)) if has_pink else np.empty((0, 0, 0), dtype=np.float64)
    z_rw = np_rng.standard_normal((n, 3))

    out = _boucle_fluxgate_serie(
        B_arr,
        dT_arr,
        float(dt),
        pink_state,
        d_state,
        a_poles,
        sigma_poles,
        pink_scale,
        has_pink,
        z_white,
        z_pink,
        z_rw,
        float(alpha_scale),
        np.asarray(beta_offset, dtype=np.float64),
        float(alpha_ortho_deg),
        float(b_white / math.sqrt(2.0 * dt)),
        float(math.sqrt(3.0 * dt) * k_rw),
        float(full_scale),
        -1 if adc_bits is None else int(adc_bits),
        np.asarray(offset_statique, dtype=np.float64),
        np.asarray(echelle_statique, dtype=np.float64),
        np.asarray(ortho_statique_deg, dtype=np.float64),
    )

    for i, axe in enumerate("xyz"):
        etat["pink_" + axe] = pink_state[:, i].tolist()
    etat["dx"], etat["dy"], etat["dz"] = float(d_state[0]), float(d_state[1]), float(d_state[2])
    return out

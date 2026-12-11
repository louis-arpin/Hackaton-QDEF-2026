from dataclasses import dataclass
import numpy as np
from scipy.signal import savgol_filter


@dataclass(frozen=True)
class ParametresBruitDrone:
    """Modèle physique du champ magnétique rayonné par le drone en 1/d³."""

    distance_m: float = 2.2
    distance_ref_m: float = 1.0
    permanent_ref_nT: tuple[float, float, float] = (100.0, -70.0, 80.0)
    induit_ref: tuple[tuple[float, float, float], ...] = (
        (1.2e-3, 0.5e-3, -0.4e-3),
        (0.5e-3, -1.0e-3, 0.6e-3),
        (-0.4e-3, 0.6e-3, 1.4e-3),
    )
    foucault_ref_s: tuple[tuple[float, float, float], ...] = (
        (2.4e-3, -1.0e-3, 0.8e-3),
        (1.2e-3, 2.0e-3, -0.6e-3),
        (-0.8e-3, 0.6e-3, 1.6e-3),
    )

    def __post_init__(self) -> None:
        if not np.isfinite(self.distance_m) or self.distance_m <= 0.0:
            raise ValueError(f"distance_m doit être fini et > 0, reçu {self.distance_m}.")
        if not np.isfinite(self.distance_ref_m) or self.distance_ref_m <= 0.0:
            raise ValueError(f"distance_ref_m doit être fini et > 0, reçu {self.distance_ref_m}.")


@dataclass(frozen=True)
class ResultatTollesLawson:
    """Résultat de la calibration de compensation Tolles-Lawson (18 coefficients)."""

    coefficients: np.ndarray     # (18,) : 3 permanents + 6 induits + 9 Foucault [nT]
    fond_ref_nT: float
    rmse_avant_nT: float
    rmse_apres_nT: float
    facteur_amelioration: float  # Ratio RMSE avant / RMSE après (Figure of Merit)
    alpha_ridge: float
    n_points_utilises: int


def _derivee_segmentee(
    t_s: np.ndarray,
    Y: np.ndarray,
    *,
    fenetre_s: float = 0.05,
    seuil_saut_dt_s: float = 0.5,
) -> np.ndarray:
    """Dérive temporellement Y(t) segment par segment sans traverser les sauts de ligne."""
    t = np.asarray(t_s, dtype=float)
    y = np.asarray(Y, dtype=float)
    if t.ndim != 1 or y.shape[0] != t.shape[0]:
        raise ValueError(f"Dimensions incompatibles : t={t.shape}, Y={y.shape}.")

    out = np.zeros_like(y, dtype=float)
    if t.size < 2:
        return out

    coupures = np.flatnonzero(np.diff(t) > seuil_saut_dt_s) + 1
    bornes = np.concatenate(([0], coupures, [t.size]))

    for debut, fin in zip(bornes[:-1], bornes[1:]):
        n_seg = int(fin - debut)
        if n_seg < 2:
            continue
        t_seg = t[debut:fin]
        y_seg = y[debut:fin]
        if n_seg >= 7:
            dt_med = float(np.median(np.diff(t_seg)))
            if dt_med > 0.0:
                w = int(round(fenetre_s / dt_med))
                if w % 2 == 0:
                    w += 1
                w_max = n_seg if n_seg % 2 == 1 else n_seg - 1
                w = max(5, min(w, w_max))
                if w >= 5:
                    out[debut:fin] = savgol_filter(
                        y_seg,
                        window_length=w,
                        polyorder=2,
                        deriv=1,
                        delta=dt_med,
                        axis=0,
                        mode="interp",
                    )
                    continue
        out[debut:fin] = np.gradient(y_seg, t_seg, axis=0)

    return out


def simuler_champ_drone(
    t_s: np.ndarray,
    B_corps_nT: np.ndarray,
    params_drone: ParametresBruitDrone | None = None,
    *,
    fenetre_derivee_s: float = 0.05,
    seuil_saut_dt_s: float = 0.5,
) -> np.ndarray:
    """Simule le champ perturbateur 3 axes du drone dans le repère corps (loi en 1/d³)."""
    if params_drone is None:
        params_drone = ParametresBruitDrone()

    t = np.asarray(t_s, dtype=float)
    B = np.asarray(B_corps_nT, dtype=float)
    if B.ndim != 2 or B.shape != (t.shape[0], 3):
        raise ValueError(f"B_corps_nT doit être de shape ({t.shape[0]}, 3), reçu {B.shape}.")

    facteur = (params_drone.distance_ref_m / params_drone.distance_m) ** 3
    perm = np.asarray(params_drone.permanent_ref_nT, dtype=float)
    M_ind = np.asarray(params_drone.induit_ref, dtype=float)
    M_eddy = np.asarray(params_drone.foucault_ref_s, dtype=float)

    dB_dt = _derivee_segmentee(
        t, B, fenetre_s=fenetre_derivee_s, seuil_saut_dt_s=seuil_saut_dt_s
    )
    return facteur * (perm[None, :] + B @ M_ind.T + dB_dt @ M_eddy.T)


def construire_matrice_tolles_lawson(
    t_s: np.ndarray,
    B_corps_nT: np.ndarray,
    *,
    fenetre_derivee_s: float = 0.05,
    seuil_saut_dt_s: float = 0.5,
) -> np.ndarray:
    """Construit la matrice des 18 régresseurs de Tolles-Lawson à partir de B_corps."""
    t = np.asarray(t_s, dtype=float)
    B = np.asarray(B_corps_nT, dtype=float)
    if B.ndim != 2 or B.shape != (t.shape[0], 3):
        raise ValueError(f"B_corps_nT doit être de shape ({t.shape[0]}, 3), reçu {B.shape}.")

    norme = np.linalg.norm(B, axis=1, keepdims=True)
    u = B / np.maximum(norme, 1e-9)
    du = _derivee_segmentee(
        t, u, fenetre_s=fenetre_derivee_s, seuil_saut_dt_s=seuil_saut_dt_s
    )

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    dux, duy, duz = du[:, 0], du[:, 1], du[:, 2]

    return np.column_stack(
        [
            # 3 termes permanents
            ux, uy, uz,
            # 6 termes induits
            ux * ux, uy * uy, uz * uz,
            ux * uy, ux * uz, uy * uz,
            # 9 termes courants de Foucault
            ux * dux, ux * duy, ux * duz,
            uy * dux, uy * duy, uy * duz,
            uz * dux, uz * duy, uz * duz,
        ]
    )


def calibrer_tolles_lawson(
    t_s: np.ndarray,
    B_corps_nT: np.ndarray,
    module_mes_nT: np.ndarray,
    fond_nT: float,
    *,
    masque_valide: np.ndarray | None = None,
    alpha_ridge: float = 1e-3,
    fenetre_derivee_s: float = 0.05,
    seuil_saut_dt_s: float = 0.5,
) -> ResultatTollesLawson:
    """Estime les 18 coefficients Tolles-Lawson par régression Ridge sur une manœuvre 3D."""
    mod = np.asarray(module_mes_nT, dtype=float)
    Phi = construire_matrice_tolles_lawson(
        t_s, B_corps_nT, fenetre_derivee_s=fenetre_derivee_s, seuil_saut_dt_s=seuil_saut_dt_s
    )
    if mod.shape != (Phi.shape[0],):
        raise ValueError(f"module_mes_nT doit être de shape ({Phi.shape[0]},), reçu {mod.shape}.")

    valide = np.all(np.isfinite(Phi), axis=1) & np.isfinite(mod)
    if masque_valide is not None:
        mv = np.asarray(masque_valide, dtype=bool)
        if mv.shape != mod.shape:
            raise ValueError(f"masque_valide doit être de shape {mod.shape}, reçu {mv.shape}.")
        valide = valide & mv

    n_val = int(np.sum(valide))
    if n_val < 50:
        raise ValueError(f"Pas assez de points valides pour calibrer Tolles-Lawson ({n_val} < 50).")

    Phi_v = Phi[valide]
    y = mod[valide] - float(fond_nT)

    gram = Phi_v.T @ Phi_v + float(alpha_ridge) * np.eye(18, dtype=float)
    coef = np.linalg.solve(gram, Phi_v.T @ y)

    rmse_avant = float(np.sqrt(np.mean(y ** 2)))
    residus = y - Phi_v @ coef
    rmse_apres = float(np.sqrt(np.mean(residus ** 2)))
    facteur = float(rmse_avant / max(rmse_apres, 1e-12))

    return ResultatTollesLawson(
        coefficients=coef,
        fond_ref_nT=float(fond_nT),
        rmse_avant_nT=rmse_avant,
        rmse_apres_nT=rmse_apres,
        facteur_amelioration=facteur,
        alpha_ridge=float(alpha_ridge),
        n_points_utilises=n_val,
    )


def appliquer_tolles_lawson(
    t_s: np.ndarray,
    B_corps_nT: np.ndarray,
    module_mes_nT: np.ndarray,
    cal_tl: ResultatTollesLawson,
    *,
    fenetre_derivee_s: float = 0.05,
    seuil_saut_dt_s: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Soustrait la perturbation estimée du drone au module mesuré."""
    mod = np.asarray(module_mes_nT, dtype=float)
    Phi = construire_matrice_tolles_lawson(
        t_s, B_corps_nT, fenetre_derivee_s=fenetre_derivee_s, seuil_saut_dt_s=seuil_saut_dt_s
    )
    if mod.shape != (Phi.shape[0],):
        raise ValueError(f"module_mes_nT doit être de shape ({Phi.shape[0]},), reçu {mod.shape}.")
    perturbation = Phi @ cal_tl.coefficients
    return mod - perturbation, perturbation

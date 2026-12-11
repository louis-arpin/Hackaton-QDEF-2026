from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

@dataclass(frozen=True)
class ResultatCalibration3D:
    """Résultat de la calibration statique 9 paramètres (Fluxgate + OPM)."""

    # Paramètres estimés : B_cal = L @ (B_fg - b0), avec A = L^-1
    b0: np.ndarray                  # (3,) biais estimé du Fluxgate [nT]
    L: np.ndarray                   # (3, 3) matrice de correction triangulaire inférieure [-]
    A: np.ndarray                   # (3, 3) matrice directe du modèle Fluxgate (L^-1) [-]

    # Qualité de l'ajustement
    rmse_avant_nT: float            # RMSE de ||B_fg|| - B_opm avant calibration [nT]
    rmse_apres_nT: float            # RMSE de ||B_cal|| - B_opm après calibration [nT]
    mad_apres_nT: float             # Médiane des |résidus| après calibration (robuste aux outliers) [nT]

    # Diagnostic d'observabilité (SVD de la Jacobienne normalisée)
    valeurs_singulieres: np.ndarray # (9,) valeurs singulières triées décroissantes [-]
    conditionnement: float          # ratio sigma_max / sigma_min [-]
    observable: bool                # True si conditionnement < seuil

    # Métadonnées d'exécution
    n_points_utilises: int          # nombre de couples (B_fg, B_opm) valides hors NaN
    succes: bool                    # statut de convergence de scipy.optimize.least_squares

def deplier_parametres(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convertit le vecteur de 9 paramètres en (b0, L).

    Convention de theta (shape (9,)) :
        [bx, by, bz, l00, l11, l22, l10, l20, l21]
    """
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (9,):
        raise ValueError(f"theta doit être de shape (9,), reçu {theta.shape}")

    b0 = theta[0:3].copy()
    l00, l11, l22, l10, l20, l21 = theta[3:9]
    L = np.array(
        [
            [l00, 0.0, 0.0],
            [l10, l11, 0.0],
            [l20, l21, l22],
        ],
        dtype=float,
    )
    return b0, L

def appliquer_calibration(
    B_fg: np.ndarray,
    L: np.ndarray,
    b0: np.ndarray,
) -> np.ndarray:
    """Applique la correction B_cal = L @ (B_fg - b0).

    Accepte un seul vecteur (3,) ou une série temporelle (N, 3).
    """
    B_fg = np.asarray(B_fg, dtype=float)
    L = np.asarray(L, dtype=float)
    b0 = np.asarray(b0, dtype=float)

    if B_fg.ndim == 1:
        if B_fg.shape != (3,):
            raise ValueError(f"B_fg 1D doit être de shape (3,), reçu {B_fg.shape}")
        return L @ (B_fg - b0)

    if B_fg.ndim == 2 and B_fg.shape[1] == 3:
        return (B_fg - b0) @ L.T

    raise ValueError(f"B_fg doit être de shape (3,) ou (N, 3), reçu {B_fg.shape}")

def calibrer_fluxgate_3d(
    B_fg: np.ndarray,
    B_opm: np.ndarray,
    seuil_huber_nT: float = 2.0,
    seuil_conditionnement: float = 1e3,
) -> ResultatCalibration3D:
    """Estime les 9 paramètres (b0, L) du Fluxgate à l'aide de l'OPM scalaire.

    Minimise les résidus || L @ (B_fg - b0) || - B_opm par moindres carrés
    non linéaires robustes (perte de Huber), avec L triangulaire inférieure.
    """
    # 1. Validation des dimensions et filtrage des NaN (zones mortes OPM)
    B_fg = np.asarray(B_fg, dtype=float)
    B_opm = np.asarray(B_opm, dtype=float)

    if B_fg.ndim != 2 or B_fg.shape[1] != 3:
        raise ValueError(f"B_fg doit être de shape (N, 3), reçu {B_fg.shape}")
    if B_opm.ndim != 1 or B_opm.shape[0] != B_fg.shape[0]:
        raise ValueError(
            f"B_opm doit être de shape ({B_fg.shape[0]},), reçu {B_opm.shape}"
        )

    valide = np.all(np.isfinite(B_fg), axis=1) & np.isfinite(B_opm) & (B_opm > 0.0)
    B_fg_val = B_fg[valide]
    B_opm_val = B_opm[valide]
    n_val = int(B_opm_val.shape[0])

    if n_val < 20:
        raise ValueError(
            f"Pas assez de points valides pour calibrer 9 paramètres ({n_val} < 20)."
        )

    # 2. RMSE avant calibration
    residus_avant = np.linalg.norm(B_fg_val, axis=1) - B_opm_val
    rmse_avant_nT = float(np.sqrt(np.mean(residus_avant**2)))

    # 3. Normalisation par B_ref (~47 000 nT) pour équilibrer la Jacobienne
    B_ref = float(np.median(B_opm_val))
    z_fg_tilde = B_fg_val / B_ref
    z_opm_tilde = B_opm_val / B_ref

    # 4. Initialisation neutre (b=0, L=I) et bornes physiques (diagonale > 0)
    theta0 = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
    lb = np.array([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5], dtype=float)
    ub = np.array([0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5], dtype=float)

    # 5. Résolution non linéaire robuste (Huber) avec Jacobienne analytique
    def residus(theta: np.ndarray) -> np.ndarray:
        b_tilde, L = deplier_parametres(theta)
        B_cal_tilde = (z_fg_tilde - b_tilde) @ L.T
        return np.linalg.norm(B_cal_tilde, axis=1) - z_opm_tilde

    def jacobienne(theta: np.ndarray) -> np.ndarray:
        b_tilde, L = deplier_parametres(theta)
        d = z_fg_tilde - b_tilde
        B_cal_tilde = d @ L.T
        r = np.maximum(np.linalg.norm(B_cal_tilde, axis=1, keepdims=True), 1e-12)
        u = B_cal_tilde / r
        J = np.empty((n_val, 9), dtype=float)
        J[:, 0:3] = -(u @ L)
        J[:, 3] = u[:, 0] * d[:, 0]
        J[:, 4] = u[:, 1] * d[:, 1]
        J[:, 5] = u[:, 2] * d[:, 2]
        J[:, 6] = u[:, 1] * d[:, 0]
        J[:, 7] = u[:, 2] * d[:, 0]
        J[:, 8] = u[:, 2] * d[:, 1]
        return J

    res = least_squares(
        residus,
        theta0,
        jac=jacobienne,
        bounds=(lb, ub),
        method="trf",
        loss="huber",
        f_scale=seuil_huber_nT / B_ref,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )

    # 6. Diagnostic d'observabilité par SVD de la Jacobienne normalisée
    s = np.linalg.svd(res.jac, compute_uv=False)
    cond = float(np.inf) if s[-1] <= 0.0 else float(s[0] / s[-1])
    observable = bool(cond < seuil_conditionnement)

    # 7. Dénormalisation et métriques finales en nT
    b_tilde_opt, L_opt = deplier_parametres(res.x)
    b0_opt = b_tilde_opt * B_ref
    A_opt = np.linalg.inv(L_opt)

    B_cal = appliquer_calibration(B_fg_val, L_opt, b0_opt)
    residus_apres = np.linalg.norm(B_cal, axis=1) - B_opm_val
    rmse_apres_nT = float(np.sqrt(np.mean(residus_apres**2)))
    mad_apres_nT = float(np.median(np.abs(residus_apres)))

    return ResultatCalibration3D(
        b0=b0_opt,
        L=L_opt,
        A=A_opt,
        rmse_avant_nT=rmse_avant_nT,
        rmse_apres_nT=rmse_apres_nT,
        mad_apres_nT=mad_apres_nT,
        valeurs_singulieres=s,
        conditionnement=cond,
        observable=observable,
        n_points_utilises=n_val,
        succes=bool(res.success),
    )












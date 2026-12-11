"""
champ.py — Champ magnétique de dipôles (mines, débris, ...) vu par un capteur.

Conventions (valables pour tout le module) :
    - Repère : x = Est, y = Nord, z = Haut. Sol en z = 0, mines en z < 0.
    - Unités SI dans les calculs : mètres, tesla, A·m². Conversion en nT seulement à la sortie.
    - Angles en degrés dans les paramètres.

Ce module ne contient que de la physique : pas de temps, pas de drone, pas de bruit capteur.
"""

import numpy as np

MU0_SUR_4PI = 1e-7      # μ0 / 4π en T·m/A
T_EN_NT = 1e9           # 1 T = 1e9 nT


def b0_vecteur(F_nT=47000.0, inclinaison_deg=62.0, declinaison_deg=1.5):
    """Champ terrestre B0 (vecteur, en tesla) dans le repère Est-Nord-Haut.

    F_nT            : intensité totale en nT (≈ 47 000 nT en France)
    inclinaison_deg : angle sous l'horizontale (≈ 62° en France)
    declinaison_deg : écart entre nord magnétique et nord géographique, positif vers l'Est

    B0 = F · (cos I · sin D,  cos I · cos D,  −sin I)
    """
    I = np.radians(inclinaison_deg)
    D = np.radians(declinaison_deg)
    F = F_nT / T_EN_NT
    return F * np.array([np.cos(I) * np.sin(D),
                         np.cos(I) * np.cos(D),
                         -np.sin(I)])


def champ_dipoles(points, positions, moments, distance_min=1e-3):
    """Somme des champs de plusieurs dipôles magnétiques.

    points    : (N, 3) positions où l'on calcule le champ, en m
    positions : (M, 3) positions des dipôles, en m
    moments   : (M, 3) moments magnétiques des dipôles, en A·m²

    Retour : ΔB, tableau (N, 3) en tesla.

    Formule pour un dipôle :  B(r) = μ0/4π · [3 (m·r̂) r̂ − m] / r³

    On boucle sur les dipôles (peu nombreux) et on vectorise sur les points
    (très nombreux) : la mémoire reste en N × 3.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    moments = np.atleast_2d(np.asarray(moments, dtype=float))
    if positions.shape != moments.shape:
        raise ValueError("positions et moments doivent avoir la même forme (M, 3)")

    delta_B = np.zeros_like(points)
    for position, moment in zip(positions, moments):
        r_vec = points - position                       # (N, 3)
        r = np.linalg.norm(r_vec, axis=1)               # (N,)
        if np.any(r < distance_min):
            raise ValueError(f"Un point est à moins de {distance_min} m d'un dipôle "
                             f"en {position} : le champ diverge.")
        r_hat = r_vec / r[:, None]                      # vecteurs unitaires (N, 3)
        m_scal_r = r_hat @ moment                       # m·r̂ pour chaque point (N,)
        delta_B += MU0_SUR_4PI * (3 * m_scal_r[:, None] * r_hat - moment) / r[:, None] ** 3
    return delta_B


def champ_total(delta_B, B0):
    """Champ total vu par le capteur.

    delta_B : (N, 3) anomalie en tesla (sortie de champ_dipoles)
    B0      : (3,) champ terrestre en tesla

    Retour :
        B_vec   : (N, 3) vecteur total B0 + ΔB, en tesla (ce que verrait un capteur vectoriel)
        B_scal  : (N,)   norme |B0 + ΔB|, en tesla (ce que verrait un capteur scalaire)
        dB_scal : (N,)   anomalie scalaire |B0 + ΔB| − |B0|, en tesla
    """
    B_vec = np.asarray(B0)[None, :] + delta_B
    B_scal = np.linalg.norm(B_vec, axis=1)
    dB_scal = B_scal - np.linalg.norm(B0)
    return B_vec, B_scal, dB_scal


if __name__ == "__main__":
    # Petite démonstration : une M19 (0,48 A·m², induite) enterrée à 10 cm,
    # survolée sur une ligne nord-sud à 1 m de hauteur.
    B0 = b0_vecteur()
    m = 0.48 * B0 / np.linalg.norm(B0)                  # moment aligné sur B0
    y = np.linspace(-3, 3, 13)
    points = np.column_stack([np.zeros_like(y), y, np.full_like(y, 1.0)])
    dB = champ_dipoles(points, [[0, 0, -0.10]], [m])
    _, _, anomalie = champ_total(dB, B0)
    print("B0 (µT) :", np.round(B0 * 1e6, 2))
    for yi, a in zip(y, anomalie * T_EN_NT):
        print(f"y = {yi:+.1f} m   anomalie = {a:7.2f} nT")
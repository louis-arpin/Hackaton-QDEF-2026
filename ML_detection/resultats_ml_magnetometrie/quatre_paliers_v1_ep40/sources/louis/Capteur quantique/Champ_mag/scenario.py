"""
scenario.py — Générateur de scénarios : terrain + vol du drone + champ → fichiers pour l'équipe.

Il n'ajoute aucune physique : il assemble
    1. mines.generer_terrain       → les objets enterrés (vérité terrain)
    2. trajectoire.serpentin       → les positions du capteur dans le temps
    3. champ.champ_dipoles / total → le champ des mines en chaque position VRAIE du capteur
    4. sol.CarteSol                → le bruit géologique (optionnel, sigma_sol_nT > 0)
    5. externe.VariationExterne    → la variation du champ terrestre dans le temps (diurne,
                                     micropulsations), et la station de base qui l'enregistre
    6. attitude du drone (option)  → roulis, tangage, lacet VRAIS du drone (le capteur
                                     vectoriel fixé au drone voit le champ dans SON repère :
                                     Bx_corps, By_corps, Bz_corps), et angles MESURÉS par la
                                     centrale inertielle (vrais + erreur résiduelle). Bx, By, Bz
                                     sont les composantes Est-Nord-Haut « redressées » avec les
                                     angles mesurés. Le module (B_total, dB_total) n'est pas touché.
puis sauvegarde :
    <nom>_serie.csv        CE QUE VOIT L'ÉQUIPE DÉTECTION : t, x_mes, y_mes, z_mes, cap, ligne,
                           Bx, By, Bz, B_total, dB_total  (positions mesurées, champ en nT),
                           puis roulis_deg, tangage_deg, lacet_deg (angles mesurés par la centrale)
                           et Bx_corps, By_corps, Bz_corps (champ dans le repère du drone)
    <nom>_serie_verite.csv La vérité le long du vol : t, x, y, z (positions vraies),
                           dB_mines (anomalie due aux seuls objets), sol_nT (bruit géologique),
                           externe_nT (variation temporelle du champ terrestre),
                           roulis_vrai_deg, tangage_vrai_deg, lacet_vrai_deg (attitude vraie),
                           Bx_vrai, By_vrai, Bz_vrai (composantes Est-Nord-Haut exactes)
    <nom>_base.csv         Station de base (mesure réelle disponible pour l'équipe) : t, dB_base
    <nom>_verite.csv       une ligne par objet enterré
    <nom>_params.json      tous les paramètres, pour refaire le scénario à l'identique
et, en option, <nom>_carte.npz : l'anomalie scalaire (objets + sol) sur une grille à hauteur h.

Le bruit géologique est gardé à part (colonne sol_nT) : changer_niveau_sol() permet de changer
son amplitude APRÈS COUP, sans refaire la simulation.
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from champ import b0_vecteur, champ_dipoles, champ_total, T_EN_NT
from mines import generer_terrain, tableaux
from externe import VariationExterne, station_de_base
from sol import CarteSol
from trajectoire import bruit_lisse, serpentin

VERSION = "0.5"

PARAMETRES_PAR_DEFAUT = {
    # Champ terrestre (France)
    "F_nT": 47000.0, "inclinaison_deg": 62.0, "declinaison_deg": 1.5,
    # Terrain
    "zone": [0.0, 20.0, 0.0, 20.0], "n_mines": 10, "types_mines": ["M15", "M16", "M19"],
    "n_debris": 0, "disposition": "aleatoire", "espacement_min": 1.0, "facteur_Q": 1.0,
    "proportions_debris": None, "espacement_debris": 0.2,
    "regroupement_debris": False, "n_impacts": 3, "rayon_impact": 1.5,
    # Vol
    "h": 1.0, "v": 1.0, "fs": 250.0, "espacement": 1.0, "direction": "NS",
    "duree_demi_tour": 5.0, "debord": 0.0,
    "mesure_demi_tours": False,   # True : on enregistre aussi les virages (demi_tour = True, cap continu)
    # Incertitudes du vol (0 = vol parfait) — en m et en s
    "sigma_h": 0.0, "tau_h": 2.0, "sigma_alti": 0.0, "biais_alti": 0.0,
    "sigma_xy": 0.0, "tau_xy": 1.0,
    # Bruit géologique (sigma_sol_nT = 0 → pas de bruit)
    "sigma_sol_nT": 0.0, "h_ref_sol": 1.0, "hurst_sol": 0.3, "echelle_max_sol": 10.0,
    # Variation du champ terrestre dans le temps (0 = champ parfaitement stable)
    "amplitude_diurne_nT": 0.0, "heure_debut_h": 10.0,
    "sigma_pulsations_nT": 0.0, "tau_pulsations_s": 60.0,
    # Station de base
    "fs_base": 1.0, "sigma_base_nT": 0.01,
    # Attitude VRAIE du drone : fluctuations de roulis, tangage, lacet autour du vol nominal
    # (écart-types en degrés, hypothèses à sourcer ; 0 = drone parfaitement stable).
    "sigma_roulis_deg": 0.0, "sigma_tangage_deg": 0.0, "sigma_lacet_deg": 0.0,
    "tau_attitude_s": 2.0,
    # Erreur RÉSIDUELLE de la centrale inertielle sur ces angles (0 = centrale parfaite).
    # Repères (fiches constructeur, précision dynamique roulis/tangage) : ≈ 0,05–0,1° haut de
    # gamme, ≈ 0,4–0,5° milieu de gamme ; le cap (lacet) est en général moins précis.
    # En vol NS, 0,1° d'erreur de tangage ≈ 38 nT sur Bz redressé.
    "sigma_err_roulis_tangage_deg": 0.0, "sigma_err_lacet_deg": 0.0, "tau_err_attitude_s": 10.0,
    # Reproductibilité : une graine par source d'aléa
    "seed": 0, "seed_vol": 0, "seed_sol": 0, "seed_externe": 0, "seed_attitude": 0,
}

COLONNES_MESURES = ["t", "x_mes", "y_mes", "z_mes", "cap", "ligne", "demi_tour",
                    "Bx", "By", "Bz", "B_total", "dB_total",
                    "roulis_deg", "tangage_deg", "lacet_deg", "Bx_corps", "By_corps", "Bz_corps"]
COLONNES_VERITE_SERIE = ["t", "x", "y", "z", "dB_mines", "sol_nT", "externe_nT",
                         "roulis_vrai_deg", "tangage_vrai_deg", "lacet_vrai_deg",
                         "Bx_vrai", "By_vrai", "Bz_vrai"]


def axes_corps(lacet_deg, tangage_deg, roulis_deg):
    """Axes du drone exprimés en Est-Nord-Haut. Repère du drone : x = avant, y = gauche,
    z = haut (repère direct, z vers le haut comme le repère du terrain).

    lacet  : cap du nez, en degrés, 0 = Nord, 90 = Est (même convention que `cap`)
    tangage: positif = nez vers le haut ; roulis : positif = aile droite vers le bas.
    Ordre : lacet, puis tangage, puis roulis. Tous les arguments : tableaux (n,).
    Retour : avant, gauche, haut, trois tableaux (n, 3).
    """
    def tourner(v, axe, angle):                    # rotation de v autour de axe (Rodrigues)
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        return v * c + np.cross(axe, v) * s + axe * np.sum(axe * v, axis=1, keepdims=True) * (1 - c)
    psi = np.radians(np.asarray(lacet_deg, dtype=float))
    zero = np.zeros_like(psi)
    avant = np.column_stack([np.sin(psi), np.cos(psi), zero])
    droite = np.column_stack([np.cos(psi), -np.sin(psi), zero])
    haut = np.column_stack([zero, zero, zero + 1.0])
    theta = np.radians(np.asarray(tangage_deg, dtype=float))
    avant, haut = tourner(avant, droite, theta), tourner(haut, droite, theta)
    phi = np.radians(np.asarray(roulis_deg, dtype=float))
    droite, haut = tourner(droite, avant, phi), tourner(haut, avant, phi)
    return avant, -droite, haut


def enu_vers_corps(B, lacet_deg, tangage_deg, roulis_deg):
    """Composantes (n, 3) Est-Nord-Haut → repère du drone (avant, gauche, haut)."""
    axes = axes_corps(lacet_deg, tangage_deg, roulis_deg)
    return np.column_stack([np.sum(a * B, axis=1) for a in axes])


def corps_vers_enu(B_corps, lacet_deg, tangage_deg, roulis_deg):
    """Opération inverse : repère du drone → Est-Nord-Haut, avec les angles donnés."""
    a, g, h = axes_corps(lacet_deg, tangage_deg, roulis_deg)
    return a * B_corps[:, :1] + g * B_corps[:, 1:2] + h * B_corps[:, 2:3]


def attitude_depuis_params(p, t, cap_deg):
    """Attitude vraie et mesurée (degrés) aux instants t. Mêmes graines → mêmes angles.

    Retour : (roulis, tangage, lacet) vrais, puis (roulis, tangage, lacet) mesurés.
    Le lacet est le cap complet du nez : cap nominal + fluctuation (+ erreur pour la mesure).
    """
    rng = np.random.default_rng([p["seed_attitude"], 1])       # attitude vraie
    vrai = (bruit_lisse(t, p["sigma_roulis_deg"], p["tau_attitude_s"], rng),
            bruit_lisse(t, p["sigma_tangage_deg"], p["tau_attitude_s"], rng),
            cap_deg + bruit_lisse(t, p["sigma_lacet_deg"], p["tau_attitude_s"], rng))
    rng = np.random.default_rng([p["seed_attitude"], 2])       # erreur de la centrale
    s_rt, s_l, tau = p["sigma_err_roulis_tangage_deg"], p["sigma_err_lacet_deg"], p["tau_err_attitude_s"]
    mesure = (vrai[0] + bruit_lisse(t, s_rt, tau, rng),
              vrai[1] + bruit_lisse(t, s_rt, tau, rng),
              vrai[2] + bruit_lisse(t, s_l, tau, rng))
    return vrai, mesure


def _appliquer_attitude(serie):
    """Calcule Bx_corps.. (angles vrais) et Bx, By, Bz redressés (angles mesurés)
    à partir de Bx_vrai.. et des colonnes d'angles déjà présentes dans la série."""
    B = serie[["Bx_vrai", "By_vrai", "Bz_vrai"]].to_numpy()
    vrai = [serie[c].to_numpy() for c in ("lacet_vrai_deg", "tangage_vrai_deg", "roulis_vrai_deg")]
    mes = [serie[c].to_numpy() for c in ("lacet_deg", "tangage_deg", "roulis_deg")]
    B_corps = enu_vers_corps(B, *vrai)
    serie["Bx_corps"], serie["By_corps"], serie["Bz_corps"] = B_corps.T
    serie["Bx"], serie["By"], serie["Bz"] = corps_vers_enu(B_corps, *mes).T


def carte_sol_depuis_params(p):
    """Recrée la carte du sol d'un scénario (même graine → même carte)."""
    marge = p["debord"] + 2.0          # la carte doit couvrir le débord des lignes
    return CarteSol(p["zone"], sigma_nT=p["sigma_sol_nT"], h_ref=p["h_ref_sol"],
                    hurst=p["hurst_sol"], echelle_max=p["echelle_max_sol"],
                    marge=marge, seed=p["seed_sol"])


def variation_depuis_params(p, duree_s):
    """Recrée la variation externe d'un scénario (mêmes graines → même variation)."""
    return VariationExterne(duree_s, amplitude_diurne_nT=p["amplitude_diurne_nT"],
                            heure_debut_h=p["heure_debut_h"],
                            sigma_pulsations_nT=p["sigma_pulsations_nT"],
                            tau_pulsations_s=p["tau_pulsations_s"], seed=p["seed_externe"])


def station_de_base_depuis_params(p, duree_s):
    """Enregistrement de la station de base du scénario. Retour : (t_base, dB_base en nT)."""
    return station_de_base(variation_depuis_params(p, duree_s), duree_s, fs_base=p["fs_base"],
                           sigma_base_nT=p["sigma_base_nT"], seed=p["seed_externe"] + 1)


def generer_scenario(*, types_imposes=None, **parametres):
    """Génère un scénario complet. Tout paramètre non donné prend sa valeur par défaut.

    Exemple : serie, terrain, p = generer_scenario(n_mines=5, h=0.5, sigma_sol_nT=2, seed=12)

    Retour :
        serie   : DataFrame, une ligne par mesure (toutes les colonnes : mesures ET vérité)
        terrain : DataFrame, la vérité terrain (une ligne par objet)
        p       : dict des paramètres effectivement utilisés
    """
    inconnus = set(parametres) - set(PARAMETRES_PAR_DEFAUT)
    if inconnus:
        raise ValueError(f"Paramètres inconnus : {sorted(inconnus)}")
    p = {**PARAMETRES_PAR_DEFAUT, **parametres}

    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    b0_dir = B0 / np.linalg.norm(B0)
    terrain = generer_terrain(B0, zone=tuple(p["zone"]), n_mines=p["n_mines"],
                              types_mines=tuple(p["types_mines"]), n_debris=p["n_debris"],
                              disposition=p["disposition"], espacement_min=p["espacement_min"],
                              facteur_Q=p["facteur_Q"], seed=p["seed"], types_imposes=types_imposes,
                              proportions_debris=p["proportions_debris"], espacement_debris=p["espacement_debris"],
                              regroupement_debris=p["regroupement_debris"], n_impacts=p["n_impacts"],
                              rayon_impact=p["rayon_impact"])
    serie = serpentin(zone=tuple(p["zone"]), h=p["h"], v=p["v"], fs=p["fs"],
                      espacement=p["espacement"], direction=p["direction"],
                      duree_demi_tour=p["duree_demi_tour"], debord=p["debord"],
                      sigma_h=p["sigma_h"], tau_h=p["tau_h"], sigma_alti=p["sigma_alti"],
                      biais_alti=p["biais_alti"], sigma_xy=p["sigma_xy"], tau_xy=p["tau_xy"],
                      seed_vol=p["seed_vol"], mesure_demi_tours=p["mesure_demi_tours"])

    # 1. Champ des objets enterrés, aux positions VRAIES du capteur
    points = serie[["x", "y", "z"]].to_numpy()
    positions, moments = tableaux(terrain)
    delta_B = champ_dipoles(points, positions, moments) if len(positions) else np.zeros_like(points)
    B_vec, B_scal, dB_scal = champ_total(delta_B, B0)

    # 2. Bruit géologique, lui aussi aux positions vraies
    if p["sigma_sol_nT"] > 0:
        sol_nT = carte_sol_depuis_params(p).valeurs(serie["x"], serie["y"], serie["z"])
    else:
        sol_nT = np.zeros(len(serie))

    # 3. Variation du champ terrestre dans le temps (identique partout sur la zone)
    externe_nT = variation_depuis_params(p, serie["t"].iloc[-1]).valeurs(serie["t"])

    # 4. Total = objets + sol + externe (ajoutés le long de B0, ce que voit le capteur scalaire)
    serie["dB_mines"] = dB_scal * T_EN_NT
    serie["sol_nT"] = sol_nT
    serie["externe_nT"] = externe_nT
    ajout = sol_nT + externe_nT
    B_vec_nT = B_vec * T_EN_NT + ajout[:, None] * b0_dir[None, :]
    serie["Bx_vrai"], serie["By_vrai"], serie["Bz_vrai"] = B_vec_nT.T
    # Module = norme EXACTE du vecteur : capteur scalaire et vectoriel voient le même champ
    # (l'ancienne formule B_scal + ajout en différait d'environ 1 pT au second ordre).
    serie["B_total"] = np.linalg.norm(B_vec_nT, axis=1)
    serie["dB_total"] = serie["B_total"] - np.linalg.norm(B0) * T_EN_NT

    # 5. Attitude du drone : ne change que les composantes vues par un capteur vectoriel
    vrai, mesure = attitude_depuis_params(p, serie["t"].to_numpy(), serie["cap"].to_numpy())
    serie["roulis_vrai_deg"], serie["tangage_vrai_deg"], serie["lacet_vrai_deg"] = vrai
    serie["roulis_deg"], serie["tangage_deg"], serie["lacet_deg"] = mesure
    _appliquer_attitude(serie)

    p["B0_nT"] = (B0 * T_EN_NT).round(3).tolist()
    p["version"] = VERSION
    p["date"] = datetime.now().isoformat(timespec="seconds")
    p["n_mesures"] = len(serie)
    return serie, terrain, p


def changer_niveau_sol(serie, p, nouveau_sigma_nT):
    """Change l'amplitude du bruit géologique APRÈS COUP, sans refaire la simulation.

    La carte du sol est proportionnelle à sigma : on multiplie la colonne sol_nT et on
    recalcule les colonnes de champ. Même terrain, même vol, même forme de sol.

    Retour : (nouvelle série, nouveaux paramètres). Les originaux ne sont pas modifiés.
    Exemple : serie2, p2 = changer_niveau_sol(serie, p, 0.5)   # sol plus calme
    """
    ancien = p["sigma_sol_nT"]
    if ancien == 0:
        raise ValueError("Ce scénario a été généré sans bruit géologique (sigma_sol_nT = 0) : "
                         "le regénérer avec sigma_sol_nT > 0 (par exemple 1).")
    b0_dir = np.asarray(p["B0_nT"]) / np.linalg.norm(p["B0_nT"])
    s = serie.copy()
    nouveau_sol = s["sol_nT"].to_numpy() * (nouveau_sigma_nT / ancien)
    ecart = nouveau_sol - s["sol_nT"].to_numpy()
    s["sol_nT"] = nouveau_sol
    for composante, b in zip(["Bx_vrai", "By_vrai", "Bz_vrai"], b0_dir):
        s[composante] += ecart * b
    B = s[["Bx_vrai", "By_vrai", "Bz_vrai"]].to_numpy()
    s["B_total"] = np.linalg.norm(B, axis=1)
    s["dB_total"] = s["B_total"] - p["F_nT"]
    _appliquer_attitude(s)                          # mêmes angles, champ mis à jour
    p2 = {**p, "sigma_sol_nT": float(nouveau_sigma_nT)}
    return s, p2


def carte_anomalie(terrain, p, pas=0.05, avec_sol=True):
    """Anomalie scalaire (nT) sur une grille régulière à la hauteur h, sur toute la zone.

    avec_sol : ajoute le bruit géologique (si le scénario en a un).
    Retour : X, Y (grilles en m) et A (anomalie en nT), de même forme.
    """
    xmin, xmax, ymin, ymax = p["zone"]
    X, Y = np.meshgrid(np.arange(xmin, xmax + 1e-9, pas), np.arange(ymin, ymax + 1e-9, pas))
    points = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, p["h"])])
    B0 = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    positions, moments = tableaux(terrain)
    delta_B = champ_dipoles(points, positions, moments) if len(positions) else np.zeros_like(points)
    _, _, dB_scal = champ_total(delta_B, B0)
    A = (dB_scal * T_EN_NT).reshape(X.shape)
    if avec_sol and p["sigma_sol_nT"] > 0:
        A = A + carte_sol_depuis_params(p).valeurs(X.ravel(), Y.ravel(),
                                                   np.full(X.size, p["h"])).reshape(X.shape)
    return X, Y, A


def sauvegarder(serie, terrain, p, dossier="sorties", nom="scenario", avec_carte=False, pas_carte=0.05):
    """Écrit les fichiers du scénario dans `dossier`. Retourne la liste des chemins écrits."""
    os.makedirs(dossier, exist_ok=True)
    base = os.path.join(dossier, nom)
    chemins = [base + "_serie.csv", base + "_serie_verite.csv", base + "_verite.csv",
               base + "_params.json", base + "_base.csv"]
    serie[COLONNES_MESURES].to_csv(chemins[0], index=False, float_format="%.10g")
    serie[COLONNES_VERITE_SERIE].to_csv(chemins[1], index=False, float_format="%.10g")
    terrain.to_csv(chemins[2], index=False, float_format="%.10g")
    with open(chemins[3], "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)
    t_base, dB_base = station_de_base_depuis_params(p, serie["t"].iloc[-1])
    pd.DataFrame({"t": t_base, "dB_base": dB_base}).to_csv(chemins[4], index=False, float_format="%.10g")
    if avec_carte:
        X, Y, A = carte_anomalie(terrain, p, pas_carte)
        chemins.append(base + "_carte.npz")
        np.savez_compressed(chemins[-1], X=X, Y=Y, anomalie_nT=A, h=p["h"])
    return chemins


if __name__ == "__main__":
    serie, terrain, p = generer_scenario(n_mines=8, n_debris=5, sigma_sol_nT=2.0, seed=1)
    print(f"{p['n_mesures']} mesures, {serie['ligne'].nunique()} lignes, "
          f"durée {serie['t'].iloc[-1]:.0f} s")
    print(f"Anomalie : min {serie['dB_total'].min():.1f} nT, max {serie['dB_total'].max():.1f} nT ; "
          f"bruit du sol : écart-type {serie['sol_nT'].std():.2f} nT")
    for chemin in sauvegarder(serie, terrain, p, nom="exemple", avec_carte=True):
        print("écrit :", chemin)
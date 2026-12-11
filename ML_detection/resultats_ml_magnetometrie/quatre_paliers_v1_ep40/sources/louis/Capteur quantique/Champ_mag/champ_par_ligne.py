"""
champ_par_ligne.py — Extraction du champ magnétique simulé, ligne par ligne.

À placer dans le même dossier que scenario.py, champ.py, mines.py et
trajectoire.py. Aucun calcul ni affichage n'est lancé à l'import.

Usage :
    from champ_par_ligne import champ_par_ligne, REGLAGES
    lignes, carte, positions = champ_par_ligne(REGLAGES, pt=False)
    e = lignes[0][0]  # première mesure de la première ligne
    print(e.B_nT, e.position_m, e.t_s)
"""

from typing import NamedTuple

import numpy as np

from champ import T_EN_NT, b0_vecteur, champ_dipoles, champ_total
from mines import tableaux
from scenario import generer_scenario, carte_sol_depuis_params


REGLAGES = {
    "zone": [0, 10, 0, 10],
    "n_mines": 4,
    "n_debris": 3,
    "h": 0.5,
    "v": 1.0,
    "fs": 250.0,
    "espacement": 0.5,
    "direction": "NS",
    "facteur_Q": 1.0,
    "seed": None,          # Nouveau terrain à chaque appel, entier pour le reproduire
    "sigma_sol_nT": 2.0,   # Écart-type géologique à la hauteur de référence
    "seed_sol": None,      # Dérivée de la graine du terrain si non imposée
}


class MesureChamp(NamedTuple):
    """Tuple nommé : une mesure du champ en une position et à un instant."""
    B_nT: tuple[float, float, float]        # Bx, By, Bz : champ total (nT)
    position_m: tuple[float, float, float]  # x, y, z (m)
    t_s: float                            # temps absolu depuis le début (s)
    B_total_nT: float                    # norme du champ total (nT)
    dB_total_nT: float                   # anomalie scalaire (nT)
    ligne: int                           # identifiant de la ligne
    cap_deg: float                       # cap du capteur (degrés)
    seed: int                            # graine effective du terrain
    B_corps_nT: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    attitude_vraie_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    demi_tour: bool = False


class CarteChamp(NamedTuple):
    """Grille à hauteur fixe. Les tableaux sont indexés par [ligne_y, colonne_x]."""
    X_m: np.ndarray
    Y_m: np.ndarray
    h_m: float
    B_nT: np.ndarray        # (ny, nx, 3), dans l’ordre Est, Nord, Haut
    B_total_nT: np.ndarray  # Champ scalaire selon la convention de scenario.py


def _carte_champ(terrain, p, pas):
    """Champ spatial avant passage du capteur, au même niveau que carte_anomalie."""
    xmin, xmax, ymin, ymax = p["zone"]
    X, Y = np.meshgrid(np.arange(xmin, xmax + 1e-9, pas), np.arange(ymin, ymax + 1e-9, pas))
    xyz = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, p["h"])))
    fond = b0_vecteur(p["F_nT"], p["inclinaison_deg"], p["declinaison_deg"])
    sources, moments = tableaux(terrain)
    delta = champ_dipoles(xyz, sources, moments) if len(sources) else np.zeros_like(xyz)
    vecteur, _, _ = champ_total(delta, fond)
    vecteur = vecteur * T_EN_NT
    if p["sigma_sol_nT"] > 0:
        sol = carte_sol_depuis_params(p).valeurs(*xyz.T)
        vecteur += sol[:, None] * (fond / np.linalg.norm(fond))
    scalaire = np.linalg.norm(vecteur, axis=1)
    return CarteChamp(X, Y, p["h"], vecteur.reshape(*X.shape, 3), scalaire.reshape(X.shape))


def champ_par_ligne(REGLAGES, pt=False, *, pas_carte_m=0.05, types_imposes=None, avec_annotations=False):
    """
    Calcule le champ magnétique via scenario.generer_scenario, puis organise
    les mesures dans une liste de listes de tuples nommés.

    Paramètres
    ----------
    REGLAGES : dict
        Paramètres de generer_scenario. Les clés omises prennent les valeurs
        par défaut de scenario.py. Le dictionnaire fourni n'est pas modifié.
    pt : bool
        False : aucun graphique, True : affichage des cartes et d'un profil.

    Retour
    ------
    lignes : list[list[MesureChamp]]
        lignes[k][j] est la j-ième mesure de la k-ième ligne de vol.
        Les lignes et les points sont conservés dans l'ordre d'acquisition
        du serpentin. Les demi-tours ne sont pas échantillonnés : le temps
        t_s présente donc un saut entre deux lignes.
        B_nT est le champ vectoriel TOTAL, et non l'anomalie vectorielle.
        dB_total_nT = ||B|| - ||B0|| est une anomalie scalaire, pas Bz.

    carte : CarteChamp
        Carte statique objets + fond terrestre + sol, au pas pas_carte_m (m).
        Les variations temporelles restent dans les mesures du vol.
    positions : ndarray de forme (nombre_de_mines, 3)
        Coordonnées exactes (x, y, z) en mètres, z négatif sous la surface.

    Aucun fichier n'est écrit par cette fonction.
    """
    reglages = dict(REGLAGES)
    # Une graine explicite permet de reproduire un tirage même si seed=None.
    if "seed" in reglages and reglages["seed"] is None:
        reglages["seed"] = int(np.random.SeedSequence().entropy)

    if not np.isfinite(pas_carte_m) or pas_carte_m <= 0:
        raise ValueError("Le pas de la carte doit être fini et strictement positif.")
    if "seed_sol" in reglages and reglages["seed_sol"] is None:
        # Même réalisation géologique pour les points de vol et la grille.
        reglages["seed_sol"] = int(np.random.SeedSequence([reglages.get("seed", 0), 1])
                                   .generate_state(1)[0])

    if types_imposes is not None:
        reglages["types_imposes"] = types_imposes
    serie, terrain, p = generer_scenario(**reglages)
    seed = int(p["seed"])

    lignes = []
    colonnes = [
        "Bx", "By", "Bz", "x", "y", "z", "t",
        "B_total", "dB_total", "ligne", "cap",
        "Bx_corps", "By_corps", "Bz_corps",
        "roulis_deg", "tangage_deg", "lacet_deg",
        "roulis_vrai_deg", "tangage_vrai_deg", "lacet_vrai_deg",
        "demi_tour",
    ]

    # sort=False : ne pas modifier l'ordre du parcours.
    # Trier chaque groupe par t garantit l'ordre des mesures, y compris
    # sur les lignes parcourues en sens inverse.
    for _, groupe in serie.groupby("ligne", sort=False):
        groupe = groupe.sort_values("t", kind="stable")
        mesures = []
        for (
            bx, by, bz, x, y, z, t, norme, anomalie, k, cap,
            bxc, byc, bzc, roulis, tangage, lacet,
            roulis_v, tangage_v, lacet_v, demi_tour,
        ) in groupe[colonnes].itertuples(index=False, name=None):
            mesures.append(MesureChamp(
                B_nT=(float(bx), float(by), float(bz)),
                position_m=(float(x), float(y), float(z)),
                t_s=float(t),
                B_total_nT=float(norme),
                dB_total_nT=float(anomalie),
                ligne=int(k),
                cap_deg=float(cap),
                seed=seed,
                B_corps_nT=(float(bxc), float(byc), float(bzc)),
                attitude_deg=(float(roulis), float(tangage), float(lacet)),
                attitude_vraie_deg=(float(roulis_v), float(tangage_v), float(lacet_v)),
                demi_tour=bool(demi_tour),
            ))
        lignes.append(mesures)

    carte = _carte_champ(terrain, p, pas_carte_m)
    positions = terrain.loc[terrain["mine"], ["x", "y", "z"]].to_numpy(dtype=float)
    if pt:
        _afficher(serie, terrain, p, carte)

    if avec_annotations:
        objets = terrain[["id", "type", "mine", "x", "y", "z"]].copy()
        objets["categorie"] = np.where(objets["mine"], "mine", "parasite_magnetique")
        return lignes, carte, objets
    return lignes, carte, positions


def _afficher(serie, terrain, p, carte):
    """Affichage facultatif inspiré de simulation.py (NS ou EO)."""
    import matplotlib.pyplot as plt

    X, Y = carte.X_m, carte.Y_m
    A = carte.B_total_nT - p["F_nT"]
    lim = max(float(np.percentile(np.abs(A), 99.5)), 1e-12)

    if "demi_tour" in serie.columns and (~serie["demi_tour"]).any():
        i_max = serie.loc[~serie["demi_tour"], "dB_total"].abs().idxmax()
    else:
        i_max = serie["dB_total"].abs().idxmax()
    ligne_max = serie.loc[i_max, "ligne"]
    une_ligne = serie[serie["ligne"] == ligne_max]

    fig = plt.figure(figsize=(13, 9.5), layout="constrained")
    ax_carte = fig.add_subplot(2, 2, 1)
    ax_vol = fig.add_subplot(2, 2, 2)
    ax_profil = fig.add_subplot(2, 1, 2)

    im = ax_carte.pcolormesh(
        X, Y, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto"
    )
    mines = terrain[terrain["mine"]]
    debris = terrain[~terrain["mine"]]
    ax_carte.scatter(mines["x"], mines["y"], marker="x", c="k",
                     s=60, label="mines")
    ax_carte.scatter(debris["x"], debris["y"], marker="+", c="0.3",
                     s=60, label="débris")
    ax_carte.set_title(f"Carte de l'anomalie à h = {p['h']} m")
    ax_carte.legend(loc="upper right", fontsize=8)

    ax_vol.pcolormesh(
        X, Y, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto"
    )
    for k, g in serie.groupby("ligne", sort=False):
        ax_vol.plot(g["x"], g["y"],
                    c="orange" if k == ligne_max else "k",
                    lw=2 if k == ligne_max else 0.6)
    ax_vol.set_title("Lignes de vol (orange : profil ci-dessous)")

    for ax in (ax_carte, ax_vol):
        ax.set_aspect("equal")
        ax.set_xlabel("x = Est (m)")
        ax.set_ylabel("y = Nord (m)")
    fig.colorbar(im, ax=[ax_carte, ax_vol], label="Anomalie (nT)", shrink=0.9)

    # Prendre l'abscisse pertinente pour le sens de vol choisi.
    longitudinal, transversal = ("y", "x") if p["direction"] == "NS" else ("x", "y")
    ax_profil.plot(une_ligne[longitudinal], une_ligne["dB_total"], c="orange")
    ax_profil.axhline(0, c="0.6", lw=0.8)
    for _, objet in terrain.iterrows():
        if abs(objet[transversal] - une_ligne[transversal].iloc[0]) < 1.5:
            ax_profil.axvline(objet[longitudinal],
                              c="k" if objet["mine"] else "0.6",
                              ls="--", lw=0.8)
    ax_profil.set_xlabel(f"{longitudinal} = "
                         f"{'Nord' if longitudinal == 'y' else 'Est'} (m)")
    ax_profil.set_ylabel("Anomalie scalaire (nT)")
    ax_profil.set_title(f"Profil de la ligne {ligne_max}")
    plt.show()


if __name__ == "__main__":
    lignes, carte, positions = champ_par_ligne(REGLAGES, pt=True)
    print(f"{len(lignes)} lignes, {sum(map(len, lignes))} mesures")
    print("Première mesure :", lignes[0][0])

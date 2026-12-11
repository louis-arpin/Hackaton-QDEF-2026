"""
mines.py — Fabrication des objets enterrés (mines et débris) et de leurs moments magnétiques.

Chaque objet = un dipôle avec :
    - une position (x, y) et une profondeur (z = −profondeur),
    - un moment induit, aligné sur le champ terrestre B0,
    - un moment rémanent, de direction aléatoire, d'intensité Q × |m_induit|.

Mêmes conventions que champ.py : x = Est, y = Nord, z = Haut ; SI (m, T, A·m²).
Tous les tirages passent par une graine (seed) : même graine → même terrain.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Catalogue des types d'objets
#   moment     : intensité du moment induit en A·m² — un nombre (mines) ou une plage (min, max)
#                tirée en échelle log (débris : autant de chances entre 0,001 et 0,01 qu'entre 0,01 et 0,1)
#   profondeur : (min, max) en m, mesurée de la surface du sol jusqu'au DESSUS de l'objet
#   hauteur    : hauteur de l'objet, en m
#   centre     : position du centre magnétique (où l'on place le dipôle), en fraction de la hauteur
#                comptée depuis le dessus (0,5 = au milieu). Profondeur du centre :
#                profondeur_centre = profondeur + centre × hauteur
#   Q          : rapport rémanent / induit (min, max), tiré uniformément
#
# Sources :
#   - moments M15/M16 : normes des moments ajustés par Lee & Lee 2024 (Remote Sensing 16(16), 2916) ;
#   - M19 (mine à métal minimal, boîtier plastique) : métal seulement dans la fusée (plaque et percuteur
#     en acier inoxydable, détonateur en cuivre). ESTIMATION d'ordre de grandeur : quelques grammes
#     d'acier → ~0,001 A·m² ; tiré entre 0,0005 et 0,005 A·m² (échelle log) pour traduire l'incertitude ;
#   - M19_test : moment publié par Lee & Lee (0,48 A·m²), 100 à 1 000 fois trop grand pour une vraie M19
#     (objet testé non précisé dans l'article) : gardé seulement pour reproduire l'article ;
#   - hauteurs des mines : fiches publiques (M15 : 150 mm ; M19 : 94 mm ; M16 : 199 mm avec la fusée) ;
#   - centre de la M19 à 0,25 : HYPOTHÈSE (boîtier plastique, métal surtout dans la fusée, en haut) ;
#   - débris : les éclats et munitions partielles ont un rémanent plus fort que les munitions
#     intactes (SERDP, étude du rémanent) ; les gros débris ont des moments comparables aux mines
#     (Camp Sibert : mortiers > 0,17 A·m², seuil de fouille 0,1 A·m²).
# Les plages des débris, leurs hauteurs, les profondeurs et les Q sont des HYPOTHÈSES cohérentes avec ces sources,
# à affiner avec des données (Pawnee, SPH).
# ---------------------------------------------------------------------------
CATALOGUE = {
    # Mines
    "M15":          {"famille": "antichar",      "mine": True,  "moment": 1.40,          "profondeur": (0.00, 0.30), "Q": (0.0, 1.0), "hauteur": 0.150, "centre": 0.50},
    "M19":          {"famille": "antichar",      "mine": True,  "moment": (0.0005, 0.005), "profondeur": (0.00, 0.30), "Q": (0.0, 1.0), "hauteur": 0.094, "centre": 0.25},
    "M19_test":     {"famille": "antichar",      "mine": True,  "moment": 0.48,          "profondeur": (0.00, 0.30), "Q": (0.0, 1.0), "hauteur": 0.094, "centre": 0.25},
    "M16":          {"famille": "antipersonnel", "mine": True,  "moment": 0.35,          "profondeur": (0.00, 0.10), "Q": (0.0, 1.0), "hauteur": 0.199, "centre": 0.50},
    # Débris (fausses alarmes)
    "eclat":        {"famille": "debris",        "mine": False, "moment": (0.0001, 0.01), "profondeur": (0.00, 0.10), "Q": (1.0, 5.0), "hauteur": 0.000, "centre": 0.50},
    "debris_moyen": {"famille": "debris",        "mine": False, "moment": (0.01, 0.1),    "profondeur": (0.00, 0.20), "Q": (0.5, 3.0), "hauteur": 0.050, "centre": 0.50},
    "gros_debris":  {"famille": "debris",        "mine": False, "moment": (0.1, 1.0),     "profondeur": (0.00, 0.30), "Q": (0.5, 2.0), "hauteur": 0.150, "centre": 0.50},
}

# Répartition par défaut des débris entre les familles (beaucoup de petits, peu de gros) — hypothèse
PROPORTIONS_DEBRIS = {"eclat": 0.70, "debris_moyen": 0.25, "gros_debris": 0.05}


def moment_sphere(rayon_m, B0):
    """Moment induit d'une sphère ferromagnétique pleine (perméabilité très grande).

    m = 4π a³ B0 / μ0  (= 1e7 · a³ · B0 en SI). Ex. : a = 10 cm, B0 = 47 µT → m ≈ 0,47 A·m².
    Retourne un vecteur (3,) en A·m², aligné sur B0.
    """
    return 4 * np.pi * rayon_m ** 3 * np.asarray(B0) / (4 * np.pi * 1e-7)


def directions_aleatoires(rng, n):
    """n vecteurs unitaires uniformément répartis sur la sphère (vecteur gaussien normalisé).

    Ne pas tirer deux angles uniformes : ça concentre les directions vers les pôles.
    """
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _tirer_positions(rng, n, zone, espacement_min, disposition, positions_existantes=None,
                     centres=None, rayon=1.0):
    """Positions (x, y) de n objets dans la zone, à au moins espacement_min de tous les autres.

    disposition : "aleatoire" (uniforme), "rangees" (grille régulière) ou "regroupee"
                  (autour des points `centres`, avec une dispersion gaussienne de `rayon` m).
    """
    xmin, xmax, ymin, ymax = zone
    deja = [] if positions_existantes is None else [tuple(q) for q in positions_existantes]

    if disposition == "rangees":
        # Rangées est-ouest régulièrement espacées, positions régulières le long de chaque rangée
        n_rangees = max(1, int(np.ceil(np.sqrt(n * (ymax - ymin) / (xmax - xmin)))))
        par_rangee = int(np.ceil(n / n_rangees))
        ys = np.linspace(ymin, ymax, n_rangees + 2)[1:-1]
        xs = np.linspace(xmin, xmax, par_rangee + 2)[1:-1]
        return np.array([(x, y) for y in ys for x in xs][:n])

    if disposition not in ("aleatoire", "regroupee"):
        raise ValueError("disposition doit valoir 'aleatoire', 'rangees' ou 'regroupee'")

    choisies = []
    essais = 0
    while len(choisies) < n:
        essais += 1
        if essais > 10000 * max(n, 1):
            raise RuntimeError("Impossible de placer tous les objets : zone trop petite "
                               "ou espacement trop grand.")
        if disposition == "aleatoire":
            p = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax))
        else:
            c = centres[rng.integers(len(centres))]
            p = (c[0] + rayon * rng.normal(), c[1] + rayon * rng.normal())
            if not (xmin <= p[0] <= xmax and ymin <= p[1] <= ymax):
                continue
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= espacement_min for q in deja + choisies):
            choisies.append(p)
    return np.array(choisies).reshape(-1, 2)


def _objet(i, type_obj, x, y, profondeur, norme_ind, Q, direction_rem, b0_dir):
    """Une ligne de la vérité terrain : position + moments induit, rémanent et total.

    profondeur : jusqu'au DESSUS de l'objet ; le dipôle est placé au centre magnétique,
                 à profondeur_centre = profondeur + centre × hauteur.
    """
    c = CATALOGUE[type_obj]
    profondeur_centre = profondeur + c["centre"] * c["hauteur"]
    m_ind = norme_ind * b0_dir
    m_rem = Q * norme_ind * direction_rem
    m_tot = m_ind + m_rem
    return {
        "id": i, "type": type_obj, "famille": c["famille"], "mine": c["mine"],
        "x": x, "y": y, "profondeur": profondeur, "hauteur": c["hauteur"],
        "profondeur_centre": profondeur_centre, "z": -profondeur_centre,
        "Q": Q, "moment_induit": norme_ind,
        "mx": m_tot[0], "my": m_tot[1], "mz": m_tot[2],
        "mx_ind": m_ind[0], "my_ind": m_ind[1], "mz_ind": m_ind[2],
        "mx_rem": m_rem[0], "my_rem": m_rem[1], "mz_rem": m_rem[2],
    }


def _tirer_proprietes(rng, type_obj, facteur_Q):
    """Profondeur, intensité du moment induit et Q d'un objet, tirés selon le catalogue."""
    c = CATALOGUE[type_obj]
    profondeur = rng.uniform(*c["profondeur"])
    if isinstance(c["moment"], tuple):                       # plage → tirage en échelle log
        norme_ind = 10 ** rng.uniform(*np.log10(c["moment"]))
    else:
        norme_ind = c["moment"]
    Q = facteur_Q * rng.uniform(*c["Q"])
    return profondeur, norme_ind, Q


def generer_terrain(B0, zone=(0.0, 20.0, 0.0, 20.0), n_mines=10, types_mines=("M15", "M16", "M19"),
                    n_debris=0, disposition="aleatoire", espacement_min=1.0, facteur_Q=1.0, seed=0,
                    proportions_debris=None, espacement_debris=0.2,
                    regroupement_debris=False, n_impacts=3, rayon_impact=1.5, types_imposes=None):
    """Génère un terrain : liste d'objets enterrés avec position et moments.

    B0                  : champ terrestre (3,) en tesla (voir champ.b0_vecteur)
    zone                : (xmin, xmax, ymin, ymax) en m
    n_mines             : nombre de mines, types tirés au hasard dans types_mines
    disposition         : "aleatoire" ou "rangees" (pour les mines)
    espacement_min      : distance minimale entre deux MINES, en m
    facteur_Q           : multiplie les Q du catalogue (mines et débris). 0 → aucun rémanent
    seed                : graine aléatoire

    Débris :
    n_debris            : nombre total de débris
    proportions_debris  : répartition entre familles, ex. {"eclat": 0.7, "debris_moyen": 0.25,
                          "gros_debris": 0.05} (par défaut : PROPORTIONS_DEBRIS)
    espacement_debris   : distance minimale entre un débris et tout autre objet, en m
    regroupement_debris : False → débris répartis uniformément ;
                          True  → débris regroupés autour de n_impacts points d'impact tirés au hasard,
                                  avec une dispersion gaussienne de rayon_impact m

    Retour : DataFrame, une ligne par objet (c'est aussi la vérité terrain).
    """
    rng = np.random.default_rng(seed)
    b0_dir = np.asarray(B0) / np.linalg.norm(B0)
    lignes = []

    # 1. Mines
    xy_mines = _tirer_positions(rng, n_mines, zone, espacement_min, disposition)
    if types_imposes is None:
        types_m = list(rng.choice(types_mines, size=n_mines)) if n_mines else []
    else:
        if len(types_imposes) != n_mines or any(not CATALOGUE[t]["mine"] for t in types_imposes):
            raise ValueError("Fournir un type de mine par mine imposée.")
        types_m = list(rng.permutation(types_imposes))
    dirs_m = directions_aleatoires(rng, n_mines)
    for type_obj, (x, y), d in zip(types_m, xy_mines, dirs_m):
        profondeur, norme_ind, Q = _tirer_proprietes(rng, type_obj, facteur_Q)
        lignes.append(_objet(len(lignes), type_obj, x, y, profondeur, norme_ind, Q, d, b0_dir))

    # 2. Débris
    if n_debris:
        props = dict(PROPORTIONS_DEBRIS if proportions_debris is None else proportions_debris)
        familles = list(props)
        poids = np.array([props[f] for f in familles], dtype=float)
        if (not familles or any(f not in PROPORTIONS_DEBRIS for f in familles)
                or not np.isfinite(poids).all() or np.any(poids < 0) or poids.sum() <= 0):
            raise ValueError("Vérifier les familles et les poids de proportions_debris.")
        if espacement_debris < 0 or (regroupement_debris and (n_impacts < 1 or rayon_impact <= 0)):
            raise ValueError("Vérifier espacement_debris, n_impacts et rayon_impact.")
        types_d = list(rng.choice(familles, size=n_debris, p=poids / poids.sum()))
        xmin, xmax, ymin, ymax = zone
        if regroupement_debris:
            centres = [(rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)) for _ in range(n_impacts)]
            xy_debris = _tirer_positions(rng, n_debris, zone, espacement_debris, "regroupee",
                                         positions_existantes=xy_mines, centres=centres, rayon=rayon_impact)
        else:
            xy_debris = _tirer_positions(rng, n_debris, zone, espacement_debris, "aleatoire",
                                         positions_existantes=xy_mines)
        dirs_d = directions_aleatoires(rng, n_debris)
        for type_obj, (x, y), d in zip(types_d, xy_debris, dirs_d):
            profondeur, norme_ind, Q = _tirer_proprietes(rng, type_obj, facteur_Q)
            lignes.append(_objet(len(lignes), type_obj, x, y, profondeur, norme_ind, Q, d, b0_dir))

    colonnes = ["id", "type", "famille", "mine", "x", "y", "profondeur", "hauteur", "profondeur_centre", "z",
                "Q", "moment_induit",
                "mx", "my", "mz", "mx_ind", "my_ind", "mz_ind", "mx_rem", "my_rem", "mz_rem"]
    return pd.DataFrame(lignes, columns=colonnes).astype({"mine": bool})


def tableaux(terrain):
    """Extrait du terrain les tableaux attendus par champ.champ_dipoles.

    Retour : positions (M, 3) en m, moments (M, 3) en A·m².
    """
    positions = terrain[["x", "y", "z"]].to_numpy(dtype=float)
    moments = terrain[["mx", "my", "mz"]].to_numpy(dtype=float)
    return positions, moments


if __name__ == "__main__":
    from champ import b0_vecteur
    B0 = b0_vecteur()
    terrain = generer_terrain(B0, n_mines=6, n_debris=40, seed=42)
    pd.set_option("display.width", 200)
    print(terrain[["id", "type", "mine", "x", "y", "profondeur", "Q", "moment_induit"]].round(3).head(15))
    print("\nNombre d'objets par type :")
    print(terrain["type"].value_counts().to_string())
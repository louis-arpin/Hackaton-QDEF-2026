"""Simulation conjointe de deux magnétomètres sur un seul passage.

simuler(d_champ, d_atomique, d_nv) retourne un dictionnaire :
  mesures       une ligne par fenêtre commune : ligne, date de fin (s), x/y/z (m),
                module atomique et Bz NV (nT). Les champs vrais au point figurent aussi.
                module_atomique_brut_nT est la lecture à t_s. t_champ_atomique_s
                est la date attribuée à cette lecture après correction du retard.
                module_atomique_nT est le module recalé sur t_s, ou NaN hors couverture.
  lignes        mesures vectorielles brutes du générateur, dans l’ordre du vol.
  carte         grille X_m, Y_m, hauteur h_m, contribution vectorielle en nT
                par rapport au fond et anomalie scalaire (objets + sol).
  objets        annotations exactes du même terrain : id, type, catégorie, x, y, z.
                Les débris éventuels portent la catégorie parasite_magnetique.
  graines       terrain, sol, vol, variation externe et bruits des deux capteurs.
  parametres    dictionnaires résolus et résumé des paramètres physiques et spatiaux.

campagne(N, variations, graine_campagne=...) rend la liste des N résultats.
Avec dossier=..., chaque tirage est aussi écrit dans son propre sous-dossier.
Les dates et positions sont réinitialisées par ligne pour le calcul local des
fenêtres. Les résultats utilisent toujours le temps absolu du scénario.
"""
from pathlib import Path
import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(1, str(Path(__file__).resolve().parent / "Champ_mag"))
from champ import b0_vecteur
from champ_par_ligne import champ_par_ligne
from capteur_atomique import GAMMA_HZ_NT, Reglages, simuler as lecture_atomique
from capteur_nv import estimer_bz


# Plages données en unités physiques. Les valeurs sont des hypothèses de simulation.
d_champ = {
    "v": 3.0,                    # vitesse (m/s), strictement positive
    "espacement": 0.10,          # distance ENTRE deux lignes de vol (m), > 0
    "fs": 4000.,                 # Hz, nombre entier d’intervalles par fenêtre commune
    "zone": [0., 10., 0., 10.],  # xmin < xmax, ymin < ymax (m)
    "h": 0.5,                    # hauteur nominale (m), > 0
    "n_m16": 1, "n_grosses": 2,  # plages de la campagne : 0–3 et 0–5
    "n_debris": 0,               # nombre total, entier >= 0 ; indépendant du nombre de mines
    "proportions_debris": {"eclat": 0.70, "debris_moyen": 0.25, "gros_debris": 0.05},
    "espacement_debris": 0.2,    # distance minimale débris–objet (m)
    "regroupement_debris": False,  # True : regrouper les débris autour de centres simulés
    "n_impacts": 3, "rayon_impact": 1.5,  # nombre de centres et dispersion (m)
    "disposition": "aleatoire",  # aleatoire ou rangees
    "espacement_min": 1.,        # séparation des mines en placement aléatoire (m), >= 0
    "facteur_Q": 1.,             # facteur de rémanence, >= 0
    "sigma_sol_nT": 2.,          # nT à h_ref_sol ; essais 0.5 à 20, 0 désactive
    "hurst_sol": 0.3,            # rugosité ; essais 0.1 à 0.3
    "h_ref_sol": 1., "echelle_max_sol": 10.,  # longueurs positives (m)
    "F_nT": 47000., "inclinaison_deg": 62., "declinaison_deg": 1.5,  # F>0, angles en degrés
    "direction": "NS", "debord": 0., "duree_demi_tour": 5.,  # NS/EO, mètres et secondes >= 0
    "mesure_demi_tours": False,  # True : enregistre aussi les virages en demi-cercle
    "sigma_h": 0., "tau_h": 2., "sigma_alti": 0., "biais_alti": 0.,
    "sigma_xy": 0., "tau_xy": 1.,  # sigmas en m >= 0, corrélations en s > 0, biais signé
    "sigma_roulis_deg": 0., "sigma_tangage_deg": 0., "sigma_lacet_deg": 0.,
    "tau_attitude_s": 2.,
    "sigma_err_roulis_tangage_deg": 0., "sigma_err_lacet_deg": 0., "tau_err_attitude_s": 10.,
    "amplitude_diurne_nT": 0., "heure_debut_h": 10.,  # amplitude en nT, heure 0–24
    "sigma_pulsations_nT": 0., "tau_pulsations_s": 60.,  # sigma >= 0, durée > 0
    "fs_base": 1., "sigma_base_nT": 0.01,  # station de base, Hz > 0 et bruit >= 0
    "pas_carte_m": 0.05,         # pas de la grille de vérité (m), > 0
    "seed": 3, "seed_sol": 37, "seed_vol": 0, "seed_externe": 0, "seed_attitude": 0,  # entiers >= 0
}

d_atomique = {
    "tau_s": 0.001,              # intervalle d’intégration en s, > 0
    "retard_s": 0.018,           # retard empirique en secondes ; 0 désactive le recalage
    "reference_nt": None,        # None : module du fond nominal ; sinon valeur positive en nT
    "demi_largeur_hz": 10.,      # demi-largeur de la résonance, Hz > 0
    "kp_hz_rad": 3., "ki_hz_rad_s": 600.,  # gains de boucle, >= 0
    "limite_hz": 100.,           # correction RF maximale, > 0 et < fréquence de référence
    "photocourant_a": 5.05e-6, "contraste": 0.01,  # courant > 0 A ; contraste dans ]0,1]
    "grenaille": True,           # True/False pour le bruit de photodétection
    "bruit_rose_pt": 1.,         # pT/sqrt(Hz) à 1 Hz, >= 0
    "graine": 13,                # entier >= 0, origine des bruits par ligne
}

d_nv = {
    "methode": "Ramsey",         # Ramsey ou Relais
    "N_total": 1_000_000,        # entier > 0, inclut les NV désalignés
    "proportion_imparfaits": 0.01,  # None ou [0,1[, effectif aligné positif
    "budget_s": 0.001, "cadence_hz": 1000.,  # fenêtre et cadence des résultats communs
    "tau_s": 100e-6, "preparation_s": 5e-6, "lecture_s": 5e-6,  # secondes, cycle dans la fenêtre
    "t2_ramsey_s": 80e-6, "t2_echo_s": 400e-6,  # temps de cohérence > 0
    "visibilite_initiale": 0.95, "exposant": 1.5,  # visibilité dans ]0,1], exposant > 0, modèle de décroissance
    "theta_rad": np.pi/2,       # radians, pente de lecture non nulle
    "f0_photons": 0.08, "f1_photons": 0.05,  # moyennes par NV et par tir, 0 <= f1 < f0
    "fractions_relais": (0.25, 0.50, 0.75, 1.),  # arrêts dans ]0,1]
    "avec_comptage": True, "graine": 21,  # True/False ; entier >= 0
}


def _fusion(defauts, fournis):
    inconnus = fournis.keys() - defauts.keys()
    if inconnus:
        raise ValueError(f"Réglages inconnus : {inconnus}")
    return {**defauts, **fournis}


def _points(ligne, temps, xyz, instants):
    positions = [np.interp(instants, temps, composante) for composante in xyz.T]
    return np.column_stack((np.full(len(instants), ligne), instants, *positions))


def simuler(champ=None, atomique=None, nv=None):
    """Un tirage. Les dictionnaires partiels surchargent les trois dictionnaires en tête."""
    c = _fusion(d_champ, champ or {})
    a = _fusion(d_atomique, atomique or {})
    n = _fusion(d_nv, nv or {})
    dt = a["tau_s"]
    fs = c["fs"]
    if not np.isfinite([dt, fs, n["budget_s"], n["cadence_hz"]]).all() or min(dt, fs) <= 0:
        raise ValueError("Durées et cadences doivent être finies et positives.")
    pas = round(dt * fs)
    if (pas < 1 or not np.isclose(pas, dt * fs, rtol=0, atol=1e-10)
            or not np.isclose(n["budget_s"], dt, rtol=0, atol=1e-12)
            or not np.isclose(n["cadence_hz"] * dt, 1., rtol=0, atol=1e-12)):
        raise ValueError("Il faut tau atomique = budget NV = 1/cadence NV et fs*tau entier >= 1.")

    # Tirer la répartition des grosses avant la physique : les étiquettes et les
    # moments magnétiques appartiennent ainsi toujours au même objet.
    terrain = c.copy()
    petits, grosses = terrain.pop("n_m16"), terrain.pop("n_grosses")
    if any(not isinstance(k, (int, np.integer)) or k < 0 for k in (petits, grosses, c["n_debris"])):
        raise ValueError("Les effectifs doivent être des entiers positifs ou nuls.")
    repartition = np.random.default_rng(np.random.SeedSequence([c["seed"], 15, 19]))
    types = ["M16"] * petits + repartition.choice(["M15", "M19"], size=grosses).tolist()
    terrain["n_mines"] = len(types)
    pas_carte = terrain.pop("pas_carte_m")
    lignes, carte, objets = champ_par_ligne(terrain, pas_carte_m=pas_carte,
                                           types_imposes=types, avec_annotations=True)
    fond = 1e9 * b0_vecteur(c["F_nT"], c["inclinaison_deg"], c["declinaison_deg"])
    if a["reference_nt"] is None:
        a["reference_nt"] = float(np.linalg.norm(fond))
    retard = a["retard_s"]
    if not np.isfinite(retard) or retard < 0:
        raise ValueError("Le retard atomique doit être fini et positif ou nul.")
    reg = Reglages(**{k: v for k, v in a.items() if k != "retard_s"})
    optique = n.copy()
    methode, total = optique.pop("methode"), optique.pop("N_total")
    prop = n["proportion_imparfaits"]
    if not isinstance(total, (int, np.integer)) or total < 1 or (prop is not None and not 0 <= prop < 1):
        raise ValueError("Vérifier N_total et proportion_imparfaits.")
    alignes = round(total * (1 - (prop or 0)))
    rng_nv = np.random.default_rng(optique.pop("graine"))
    mesures = []
    for ligne in lignes:
        if len(ligne) <= pas:
            continue
        ident = ligne[0].ligne
        t = np.array([m.t_s for m in ligne])
        xyz = np.array([m.position_m for m in ligne])
        b = np.array([m.B_nT for m in ligne])
        if not np.allclose(np.diff(t), 1/fs, atol=1e-10, rtol=0):
            raise ValueError(f"Cadence source irrégulière sur la ligne {ident}.")
        # Intégration trapézoïdale de la norme du même vecteur que celui envoyé au NV.
        # Chaque bloc utilise pas+1 échantillons, avec une borne partagée.
        module = np.linalg.norm(b, axis=1)
        fin = np.arange(pas, len(t), pas)
        milieux = (module[:-1] + module[1:]) / 2
        entree = milieux[:fin[-1]].reshape(-1, pas).mean(axis=1)
        dates_at = t[fin]
        # Le champ manque pendant les demi-tours. Redémarrage de la boucle et
        # du bruit par ligne, avec une sous-graine distincte et reproductible.
        seed_ligne = int(np.random.SeedSequence([a["graine"], ident]).generate_state(1)[0])
        at = lecture_atomique(entree, replace(reg, graine=seed_ligne),
                              temps_s=dates_at, fin_fenetre=True)
        dates_nv, bz = estimer_bz([ligne], methode, optique, alignes, rng=rng_nv,
                                  reference_vect_nt=fond, avec_dates=True)
        # Contrôle des dates effectivement renvoyées par le NV face aux bornes
        # du champ d’entrée atomique. Aucune troncature pour masquer un décalage.
        pa = _points(ident, t, xyz, dates_at)
        pn = _points(ident, t, xyz, dates_nv)
        if (len(at) != len(bz) or pa.shape != pn.shape
                or not np.allclose(pa, pn, atol=1e-9, rtol=0)):
            raise ValueError(f"Lectures désynchronisées sur la ligne {ident}.")
        table = pd.DataFrame(pa, columns=["ligne", "t_s", "x_m", "y_m", "z_m"])
        table["ligne"] = ident
        table["module_atomique_brut_nT"] = at
        table["t_champ_atomique_s"] = dates_at - retard
        # Pour estimer le champ à t, utiliser la lecture à t + retard sur cette
        # seule ligne. La grille régulière en unités de fenêtres évite les erreurs
        # d'arrondi dues aux dates absolues. Hors de la ligne, laisser NaN.
        indices = np.arange(len(at))
        idx_decale = indices + retard / dt
        module_recale = np.interp(idx_decale, indices, at, left=np.nan, right=np.nan)
        table["module_atomique_nT"] = module_recale
        limite_nt = reg.limite_hz / GAMMA_HZ_NT
        sat_brut = np.abs(np.asarray(at) - reg.reference_nt) >= (limite_nt - 0.05)
        table["atomique_sature_brut"] = sat_brut
        sat_recale = np.zeros(len(at), dtype=bool)
        valide = np.isfinite(module_recale) & (idx_decale >= 0) & (idx_decale <= len(at) - 1)
        if np.any(valide):
            i0 = np.floor(idx_decale[valide]).astype(int)
            i1 = np.ceil(idx_decale[valide]).astype(int)
            sat_recale[valide] = sat_brut[i0] | sat_brut[i1]
        table["atomique_sature"] = sat_recale
        table["Bz_nv_nT"] = bz
        table["module_vrai_nT"], table["Bz_vrai_nT"] = module[fin], b[fin, 2]
        b_corps = np.array([m.B_corps_nT for m in ligne])
        att_mes = np.array([m.attitude_deg for m in ligne])
        att_vrai = np.array([m.attitude_vraie_deg for m in ligne])
        table["demi_tour"] = [bool(ligne[i].demi_tour) for i in fin]
        table["cap_deg"] = [float(ligne[i].cap_deg) for i in fin]
        table["roulis_deg"], table["tangage_deg"], table["lacet_deg"] = att_mes[fin].T
        table["roulis_vrai_deg"], table["tangage_vrai_deg"], table["lacet_vrai_deg"] = att_vrai[fin].T
        table["Bx_corps_vrai_nT"], table["By_corps_vrai_nT"], table["Bz_corps_vrai_nT"] = b_corps[fin].T
        mesures.append(table)
    if not mesures:
        raise ValueError("Aucune ligne assez longue pour une fenêtre commune.")
    graines = {k: c[k] for k in ("seed", "seed_sol", "seed_vol", "seed_externe", "seed_attitude")}
    graines.update(atomique=a["graine"], nv=n["graine"], orientation_nv=2026)
    debris = objets.loc[~objets["mine"], "type"]
    resume = dict(n_debris=len(debris), debris_par_type=debris.value_counts().to_dict(),
                  n_mines=len(types), n_M16=petits, n_M15=types.count("M15"), n_M19=types.count("M19"),
                  sigma_sol_nT=c["sigma_sol_nT"], hurst_sol=c["hurst_sol"], vitesse_m_s=c["v"],
                  distance_lignes_m=c["espacement"], pas_entree_m=c["v"]/fs,
                  pas_mesure_m=c["v"]*dt, fenetre_s=dt, cadence_hz=n["cadence_hz"],
                  N_nv_total=total, N_nv_alignes=alignes, proportion_imparfaits=prop,
                  methode_nv=methode, reference_vect_nt=fond.tolist(), champ=c, atomique=a, nv=n)
    return dict(mesures=pd.concat(mesures, ignore_index=True), lignes=lignes, objets=objets,
                carte=dict(X_m=carte.X_m, Y_m=carte.Y_m, h_m=carte.h_m,
                           delta_B_nT=carte.B_nT-fond, anomalie_nT=carte.B_total_nT-c["F_nT"]),
                graines=graines, parametres=resume)


def campagne(N, variations=None, *, graine_campagne=2026, fraction_vides=0.2,
             champ=None, atomique=None, nv=None, dossier=None):
    """Tire indépendamment chaque réglage dans sa liste, uniformément avec remise.

    variations = {"champ": {"sigma_sol_nT": [1., 2.]}, "nv": {"methode": ["Ramsey"]}}.
    Les nombres de M16 et de grosses varient par défaut dans les intervalles convenus.
    fraction_vides réserve une fraction de terrains sans mine (les débris y restent présents) (arrondie à l’entier
    le plus proche). Les autres tirages peuvent aussi être vides par hasard.
    """
    if not isinstance(N, int) or N < 1 or not 0 <= fraction_vides <= 1:
        raise ValueError("N entier >= 1 et fraction_vides dans [0,1] requis.")
    options = dict(champ=dict(sigma_sol_nT=[0.5, 1, 2, 5, 10, 20], hurst_sol=[0.1, 0.2, 0.3],
                              n_m16=list(range(4)), n_grosses=list(range(6))), atomique={}, nv={})
    bases = dict(champ=_fusion(d_champ, champ or {}), atomique=_fusion(d_atomique, atomique or {}),
                 nv=_fusion(d_nv, nv or {}))
    for groupe, choix in (variations or {}).items():
        if groupe not in options:
            raise ValueError(f"Groupe inconnu : {groupe}")
        options[groupe].update(choix)
    for groupe, choix in options.items():
        _fusion(bases[groupe], choix)
        for cle, valeurs in choix.items():
            if cle.startswith("seed") or cle == "graine" or not len(valeurs):
                raise ValueError(f"Liste vide ou graine réservée : {groupe}.{cle}")
    # Flux séparés : choisir les numéros vides ne consomme aucun tirage de physique.
    ordre = np.random.default_rng(np.random.SeedSequence([graine_campagne, 0]))
    vides = set(ordre.permutation(N)[:int(np.floor(N*fraction_vides + 0.5))])
    resultats = []
    for i in range(N):
        # L’index détermine les sous-graines, indépendamment de l’ordre d’exécution.
        flux = np.random.SeedSequence([graine_campagne, 1, i]).spawn(7)
        rng = np.random.default_rng(flux[0])
        configs = {k: v.copy() for k, v in bases.items()}
        for groupe, choix in options.items():
            for cle, valeurs in sorted(choix.items()):
                configs[groupe][cle] = valeurs[rng.integers(len(valeurs))]
        if i in vides:
            configs["champ"].update(n_m16=0, n_grosses=0)
        cles = (("champ","seed"), ("champ","seed_sol"), ("champ","seed_vol"),
                ("champ","seed_externe"), ("atomique","graine"), ("nv","graine"))
        for (groupe, cle), source in zip(cles, flux[1:]):
            configs[groupe][cle] = int(source.generate_state(1)[0])
        r = simuler(**configs)
        r["graines"].update(campagne=graine_campagne, numero=i)
        if dossier is not None:
            dest = Path(dossier) / f"{i:04d}"
            dest.mkdir(parents=True, exist_ok=False)
            (dest/"parametres.json").write_text(json.dumps(
                dict(parametres=r["parametres"], graines=r["graines"]), indent=2), encoding="utf-8")
            r["mesures"].to_csv(dest/"mesures.csv", index=False)
            r["objets"].to_csv(dest/"objets.csv", index=False)
            np.savez_compressed(dest/"carte.npz", **r["carte"])
            pd.DataFrame.from_records(
                ((m.ligne, m.t_s, *m.position_m, *m.B_nT, m.B_total_nT) for l in r["lignes"] for m in l),
                columns=["ligne","t_s","x_m","y_m","z_m","Bx_nT","By_nT","Bz_nT","B_total_nT"]
            ).to_csv(dest/"champ_entree.csv", index=False)
        resultats.append(r)
    if dossier is not None:
        index = [dict(numero=r["graines"]["numero"], graine_campagne=graine_campagne,
                      seed=r["graines"]["seed"],
                      dossier=f"{i:04d}", n_mines=r["parametres"]["n_mines"], n_debris=r["parametres"]["n_debris"],
                      mesures=len(r["mesures"])) for i, r in enumerate(resultats)]
        pd.DataFrame(index).to_csv(Path(dossier)/"index.csv", index=False)
    return resultats

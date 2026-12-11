"""Campagne à trois capteurs sur le même champ et les mêmes positions.

Le résultat garde les entrées mesures, lignes, objets, carte, graines et parametres.
mesures ajoute les composantes et le module du fluxgate (nT). Les graines et
réglages du fluxgate figurent aussi dans les exports de chaque tirage.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from campagne_capteurs import d_champ, d_nv, d_atomique, _fusion, simuler as simuler_paire
from fluxgate import avancer_etat_fluxgate, init_fluxgate, mesurer_fluxgate, mesurer_fluxgate_serie


d_fluxgate = dict(
    delta_T=0.1,                    # Écart à la température de référence (K) ou callable(t_s)
    derive_T_K_par_s=0.0,           # Dérive linéaire de température (K/s)
    f_min=1.e-4, f_max=20., n_poles=12,  # Bande du bruit rose (Hz), nombre de pôles
    b_white=3.e-12, b_pink=3.5e-12, # T/√Hz (bruit rose référencé à 1 Hz)
    k_rw=0.08e-12,                  # Marche aléatoire (T/√s)
    alpha_scale=8.2e-6, alpha_ortho_deg=0.0005,  # 1/K et degrés/K
    beta_offset=(0.3e-9, -0.25e-9, 0.35e-9),  # T/K pour x, y, z
    offset_statique=(0.0, 0.0, 0.0),      # Biais fixe par axe (T)
    echelle_statique=(0.0, 0.0, 0.0),     # Erreur relative de gain fixe (-)
    ortho_statique_deg=(0.0, 0.0, 0.0),   # Désalignements statiques (degrés)
    full_scale=100e-6, adc_bits=None,  # Saturation ±100 µT, quantification facultative
    repere="corps",                 # "corps" (repère drone) ou "enu"
    continuer_etat=True,            # True : état continu entre lignes ; False : réinitialisé par ligne
    graine=2026,
)


def _json_serialisable(obj):
    if callable(obj):
        return getattr(obj, "__name__", "<callable>")
    raise TypeError(f"Objet non sérialisable en JSON : {type(obj).__name__}")


def simuler(champ=None, atomique=None, nv=None, fluxgate=None):
    """Ajoute le fluxgate au tirage existant, sans regénérer le terrain ni les parasites."""
    f = _fusion(d_fluxgate, fluxgate or {})
    if f["repere"] not in ("corps", "enu"):
        raise ValueError("repere doit valoir 'corps' ou 'enu'.")
    if not isinstance(f["continuer_etat"], bool):
        raise ValueError("continuer_etat doit être un booléen.")
    r = simuler_paire(champ, atomique, nv)
    dt = r["parametres"]["fenetre_s"]
    if f["b_pink"] and f["f_max"] >= 0.5 / dt:
        raise ValueError("f_max doit être inférieur à la demi-cadence des lectures fluxgate.")
    table = r["mesures"]
    colonnes = ["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]
    champs = np.empty((len(table), 3))
    deltas_T = np.empty(len(table))
    sources = {ligne[0].ligne: ligne for ligne in r["lignes"] if len(ligne)}
    exclus = {"f_min", "f_max", "n_poles", "graine", "delta_T", "derive_T_K_par_s", "repere", "continuer_etat"}
    lecture = {k: v for k, v in f.items() if k not in exclus}
    t_debut = float(table["t_s"].iloc[0])
    etat = None
    t_prec = None
    if f["continuer_etat"]:
        seed = int(np.random.SeedSequence([f["graine"], 0]).generate_state(1)[0])
        etat = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], seed)
    for ident, indices in table.groupby("ligne", sort=False).indices.items():
        ligne = sources[ident]
        # Le modèle lit le vecteur instantané à la fin de chaque fenêtre commune.
        if not f["continuer_etat"]:
            seed = int(np.random.SeedSequence([f["graine"], int(ident)]).generate_state(1)[0])
            etat = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], seed)
        pas = round(dt * r["parametres"]["champ"]["fs"])
        points = ligne[pas::pas]
        commun = table.iloc[indices][["t_s", "x_m", "y_m", "z_m"]].to_numpy()
        source = np.asarray([(p.t_s, *p.position_m) for p in points])
        if source.shape != commun.shape or not np.allclose(source, commun, atol=1e-9, rtol=0):
            raise ValueError(f"Fluxgate désynchronisé sur la ligne {ident}.")
        t_ligne = np.asarray([p.t_s for p in points], dtype=float)
        if f["continuer_etat"] and t_prec is not None and t_ligne[0] - t_prec > 1.5 * dt:
            avancer_etat_fluxgate(etat, (t_ligne[0] - t_prec) - dt, b_pink=f["b_pink"], k_rw=f["k_rw"])
        if callable(f["delta_T"]):
            dT_ligne = np.asarray([float(f["delta_T"](t_val)) for t_val in t_ligne], dtype=float)
        else:
            dT_ligne = float(f["delta_T"]) + float(f["derive_T_K_par_s"]) * (t_ligne - t_debut)
        deltas_T[indices] = dT_ligne
        b_t_ligne = np.asarray(
            [p.B_corps_nT if f["repere"] == "corps" else p.B_nT for p in points],
            dtype=float,
        ) * 1e-9
        champs[indices] = mesurer_fluxgate_serie(
            dt, b_t_ligne, dT_ligne, etat=etat, **lecture
        ) * 1e9
        t_prec = float(t_ligne[-1])
    table[colonnes] = champs
    table["module_fluxgate_nT"] = np.linalg.norm(champs, axis=1)
    table["delta_T_K"] = deltas_T
    r["parametres"]["fluxgate"] = f
    r["graines"]["fluxgate"] = f["graine"]
    return r


def campagne(N, variations=None, *, graine_campagne=2026, fraction_vides=0.2,
             champ=None, atomique=None, nv=None, fluxgate=None, dossier=None):
    """Tire indépendamment chaque réglage dans sa liste, uniformément avec remise.

    variations = {"champ": {"sigma_sol_nT": [1., 2.]}, "nv": {"methode": ["Ramsey"]}}.
    Les nombres de M16 et de grosses varient par défaut dans les intervalles convenus.
    fraction_vides réserve une fraction de terrains sans mine (les débris y restent présents) (arrondie à l’entier
    le plus proche). Les autres tirages peuvent aussi être vides par hasard.
    """
    if not isinstance(N, int) or N < 1 or not 0 <= fraction_vides <= 1:
        raise ValueError("N entier >= 1 et fraction_vides dans [0,1] requis.")
    options = dict(champ=dict(sigma_sol_nT=[0.5, 1, 2, 5, 10, 20], hurst_sol=[0.1, 0.2, 0.3],
                              n_m16=list(range(4)), n_grosses=list(range(6))), atomique={}, nv={}, fluxgate={})
    bases = dict(champ=_fusion(d_champ, champ or {}), atomique=_fusion(d_atomique, atomique or {}),
                 nv=_fusion(d_nv, nv or {}), fluxgate=_fusion(d_fluxgate, fluxgate or {}))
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
        flux = np.random.SeedSequence([graine_campagne, 1, i]).spawn(8)
        rng = np.random.default_rng(flux[0])
        configs = {k: v.copy() for k, v in bases.items()}
        for groupe, choix in options.items():
            for cle, valeurs in sorted(choix.items()):
                configs[groupe][cle] = valeurs[rng.integers(len(valeurs))]
        # Le dernier groupe de variations est celui du fluxgate. Sa graine de bruit
        # utilise un huitième flux, sans déplacer les six sous-graines historiques.
        if i in vides:
            configs["champ"].update(n_m16=0, n_grosses=0)
        cles = (("champ","seed"), ("champ","seed_sol"), ("champ","seed_vol"),
                ("champ","seed_externe"), ("atomique","graine"), ("nv","graine"), ("fluxgate","graine"))
        for (groupe, cle), source in zip(cles, flux[1:]):
            configs[groupe][cle] = int(source.generate_state(1)[0])
        r = simuler(**configs)
        r["graines"].update(campagne=graine_campagne, numero=i)
        if dossier is not None:
            dest = Path(dossier) / f"{i:04d}"
            dest.mkdir(parents=True, exist_ok=False)
            (dest/"parametres.json").write_text(json.dumps(
                dict(parametres=r["parametres"], graines=r["graines"]),
                indent=2, default=_json_serialisable), encoding="utf-8")
            r["mesures"].to_csv(dest/"mesures.csv", index=False)
            r["objets"].to_csv(dest/"objets.csv", index=False)
            np.savez_compressed(dest/"carte.npz", **r["carte"])
            pd.DataFrame.from_records(
                (
                    (
                        m.ligne, m.t_s, *m.position_m, *m.B_nT, m.B_total_nT,
                        *m.B_corps_nT, *m.attitude_deg, m.demi_tour,
                    )
                    for l in r["lignes"] for m in l
                ),
                columns=[
                    "ligne", "t_s", "x_m", "y_m", "z_m", "Bx_nT", "By_nT", "Bz_nT", "B_total_nT",
                    "Bx_corps_nT", "By_corps_nT", "Bz_corps_nT",
                    "roulis_deg", "tangage_deg", "lacet_deg", "demi_tour",
                ],
            ).to_csv(dest/"champ_entree.csv", index=False)
        resultats.append(r)
    if dossier is not None:
        index = [dict(numero=r["graines"]["numero"], graine_campagne=graine_campagne,
                      seed=r["graines"]["seed"],
                      dossier=f"{i:04d}", n_mines=r["parametres"]["n_mines"], n_debris=r["parametres"]["n_debris"],
                      mesures=len(r["mesures"])) for i, r in enumerate(resultats)]
        pd.DataFrame(index).to_csv(Path(dossier)/"index.csv", index=False)
    return resultats

"""Campagne unifiée incluant le capteur hybride (OPM + Fluxgate + Kalman/RTS + Tolles-Lawson).

Interface et format de sortie alignés sur `Capteur quantique/campagne_capteur_2.py`
(`d_champ`, `d_atomique`, `d_nv`, `d_fluxgate`, `d_hybride`, `simuler`, `campagne`).
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_RACINE = Path(__file__).resolve().parents[1]
_CAPTEUR_DIR = _RACINE / "Capteur quantique"
_CHAMP_DIR = _CAPTEUR_DIR / "Champ_mag"
for _p in (str(_RACINE), str(_CAPTEUR_DIR), str(_CHAMP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from campagne_capteur_2 import _json_serialisable, d_fluxgate
from campagne_capteurs import _fusion, _points, d_atomique, d_champ as _d_champ_base, d_nv
from capteur_atomique import GAMMA_HZ_NT, Reglages, simuler as lecture_atomique
from capteur_nv import estimer_bz
from champ import b0_vecteur
from champ_par_ligne import champ_par_ligne
from fluxgate import avancer_etat_fluxgate, init_fluxgate, mesurer_fluxgate_serie
from scenario import corps_vers_enu

from hybridation.calibration_3d import ResultatCalibration3D, appliquer_calibration, calibrer_fluxgate_3d
from hybridation.kalman_hybride import ParametresKalman, filtrer_kalman_hybride, lisseur_rts
from hybridation.tolles_lawson import (
    ParametresBruitDrone,
    ResultatTollesLawson,
    appliquer_tolles_lawson,
    calibrer_tolles_lawson,
    simuler_champ_drone,
)

d_champ = {
    **_d_champ_base,
    "mesure_demi_tours": True,
    "sigma_roulis_deg": 2.0,
    "sigma_tangage_deg": 2.0,
    "sigma_lacet_deg": 2.0,
}

d_hybride = dict(
    avec_bruit_drone=True,
    distance_drone_m=2.2,
    avec_tolles_lawson=True,
    avec_rts=True,
    avec_nv=True,
    sigma_fg_nT=0.1,
    sigma_opm_nT=0.01,
    sigma_B_rw=2e4,
    sigma_derive_b=0.1,
    sigma_b0_nT=None,
    seuil_mahalanobis_sq=16.0,
    seuil_saut_dt_s=0.5,
    alpha_ridge_tl=1e-3,
)


@dataclass(frozen=True)
class CalibrationHybride:
    """Calibration statique complète du capteur hybride (B1 + B5)."""

    cal_3d: ResultatCalibration3D
    cal_tl: ResultatTollesLawson | None
    fond_nT: float
    params_drone: ParametresBruitDrone | None
    delta_T_cal: float


def _simuler_brut_capteurs(c, a, n, f, params_drone, *, avec_nv: bool):
    dt = a["tau_s"]
    fs = c["fs"]
    if not np.isfinite([dt, fs, n["budget_s"], n["cadence_hz"]]).all() or min(dt, fs) <= 0:
        raise ValueError("Durées et cadences doivent être finies et positives.")
    pas = round(dt * fs)
    if (
        pas < 1
        or not np.isclose(pas, dt * fs, rtol=0, atol=1e-10)
        or not np.isclose(n["budget_s"], dt, rtol=0, atol=1e-12)
        or not np.isclose(n["cadence_hz"] * dt, 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError("Il faut tau atomique = budget NV = 1/cadence NV et fs*tau entier >= 1.")

    if f["repere"] not in ("corps", "enu"):
        raise ValueError("repere doit valoir 'corps' ou 'enu'.")
    if not isinstance(f["continuer_etat"], bool):
        raise ValueError("continuer_etat doit être un booléen.")
    if f["b_pink"] and f["f_max"] >= 0.5 / dt:
        raise ValueError("f_max doit être inférieur à la demi-cadence des lectures fluxgate.")

    terrain = c.copy()
    petits, grosses = terrain.pop("n_m16"), terrain.pop("n_grosses")
    if any(not isinstance(k, (int, np.integer)) or k < 0 for k in (petits, grosses, c["n_debris"])):
        raise ValueError("Les effectifs doivent être des entiers positifs ou nuls.")
    repartition = np.random.default_rng(np.random.SeedSequence([c["seed"], 15, 19]))
    types = ["M16"] * petits + repartition.choice(["M15", "M19"], size=grosses).tolist()
    terrain["n_mines"] = len(types)
    pas_carte = terrain.pop("pas_carte_m")

    lignes, carte, objets = champ_par_ligne(
        terrain, pas_carte_m=pas_carte, types_imposes=types, avec_annotations=True
    )
    fond = 1e9 * b0_vecteur(c["F_nT"], c["inclinaison_deg"], c["declinaison_deg"])
    fond_norm = float(np.linalg.norm(fond))
    a_cfg = dict(a)
    if a_cfg["reference_nt"] is None:
        a_cfg["reference_nt"] = fond_norm
    retard = a_cfg["retard_s"]
    if not np.isfinite(retard) or retard < 0:
        raise ValueError("Le retard atomique doit être fini et positif ou nul.")
    reg = Reglages(**{k: v for k, v in a_cfg.items() if k != "retard_s"})

    optique = n.copy()
    methode, total = optique.pop("methode"), optique.pop("N_total")
    prop = n["proportion_imparfaits"]
    if not isinstance(total, (int, np.integer)) or total < 1 or (prop is not None and not 0 <= prop < 1):
        raise ValueError("Vérifier N_total et proportion_imparfaits.")
    alignes = round(total * (1 - (prop or 0)))
    rng_nv = np.random.default_rng(optique.pop("graine"))

    exclus_fg = {
        "f_min", "f_max", "n_poles", "graine",
        "delta_T", "derive_T_K_par_s", "repere", "continuer_etat",
    }
    lecture_fg = {k: v for k, v in f.items() if k not in exclus_fg}
    etat_fg = None
    if f["continuer_etat"]:
        seed_fg0 = int(np.random.SeedSequence([f["graine"], 0]).generate_state(1)[0])
        etat_fg = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], seed_fg0)

    t_debut = None
    t_prec = None
    mesures = []

    for ligne in lignes:
        if len(ligne) <= pas:
            continue
        ident = ligne[0].ligne
        t = np.array([m.t_s for m in ligne], dtype=float)
        if t_debut is None:
            t_debut = float(t[0])
        xyz = np.array([m.position_m for m in ligne], dtype=float)
        b_enu = np.array([m.B_nT for m in ligne], dtype=float)
        b_corps = np.array([m.B_corps_nT for m in ligne], dtype=float)
        att_mes = np.array([m.attitude_deg for m in ligne], dtype=float)
        att_vrai = np.array([m.attitude_vraie_deg for m in ligne], dtype=float)

        if not np.allclose(np.diff(t), 1.0 / fs, atol=1e-10, rtol=0):
            raise ValueError(f"Cadence source irrégulière sur la ligne {ident}.")

        if params_drone is not None:
            b_drone = simuler_champ_drone(t, b_corps, params_drone)
            b_corps_capteurs = b_corps + b_drone
            b_enu_capteurs = b_enu + corps_vers_enu(
                b_drone, att_vrai[:, 2], att_vrai[:, 1], att_vrai[:, 0]
            )
        else:
            b_corps_capteurs = b_corps
            b_enu_capteurs = b_enu

        mod_ext = np.linalg.norm(b_corps, axis=1)
        mod_tot = np.linalg.norm(b_corps_capteurs, axis=1)
        fin = np.arange(pas, len(t), pas)
        milieux = (mod_tot[:-1] + mod_tot[1:]) / 2.0
        entree = milieux[: fin[-1]].reshape(-1, pas).mean(axis=1)
        dates_at = t[fin]

        seed_ligne = int(np.random.SeedSequence([a_cfg["graine"], ident]).generate_state(1)[0])
        at = lecture_atomique(entree, replace(reg, graine=seed_ligne), temps_s=dates_at, fin_fenetre=True)

        if avec_nv:
            dates_nv, bz = estimer_bz(
                [ligne], methode, optique, alignes, rng=rng_nv, reference_vect_nt=fond, avec_dates=True
            )
            pa = _points(ident, t, xyz, dates_at)
            pn = _points(ident, t, xyz, dates_nv)
            if len(at) != len(bz) or pa.shape != pn.shape or not np.allclose(pa, pn, atol=1e-9, rtol=0):
                raise ValueError(f"Lectures désynchronisées sur la ligne {ident}.")
        else:
            pa = _points(ident, t, xyz, dates_at)
            bz = np.full(len(at), np.nan, dtype=float)

        if not f["continuer_etat"]:
            seed_fg = int(np.random.SeedSequence([f["graine"], int(ident)]).generate_state(1)[0])
            etat_fg = init_fluxgate(f["b_pink"], f["f_min"], f["f_max"], f["n_poles"], seed_fg)
        elif t_prec is not None and dates_at[0] - t_prec > 1.5 * dt:
            avancer_etat_fluxgate(
                etat_fg, (dates_at[0] - t_prec) - dt, b_pink=f["b_pink"], k_rw=f["k_rw"]
            )

        if callable(f["delta_T"]):
            dT_ligne = np.asarray([float(f["delta_T"](tv)) for tv in dates_at], dtype=float)
        else:
            dT_ligne = float(f["delta_T"]) + float(f["derive_T_K_par_s"]) * (dates_at - t_debut)

        b_fg_entree = (b_corps_capteurs[fin] if f["repere"] == "corps" else b_enu_capteurs[fin]) * 1e-9
        fg_pts = mesurer_fluxgate_serie(dt, b_fg_entree, dT_ligne, etat=etat_fg, **lecture_fg) * 1e9
        t_prec = float(dates_at[-1])

        indices = np.arange(len(at))
        idx_decale = indices + retard / dt
        module_recale = np.interp(idx_decale, indices, at, left=np.nan, right=np.nan)
        limite_nt = reg.limite_hz / GAMMA_HZ_NT
        sat_brut = np.abs(np.asarray(at) - reg.reference_nt) >= (limite_nt - 0.05)
        sat_recale = np.zeros(len(at), dtype=bool)
        valide = np.isfinite(module_recale) & (idx_decale >= 0) & (idx_decale <= len(at) - 1)
        if np.any(valide):
            sat_recale[valide] = (
                sat_brut[np.floor(idx_decale[valide]).astype(int)]
                | sat_brut[np.ceil(idx_decale[valide]).astype(int)]
            )

        table = pd.DataFrame(pa, columns=["ligne", "t_s", "x_m", "y_m", "z_m"])
        table["ligne"] = ident
        table["module_atomique_brut_nT"] = at
        table["t_champ_atomique_s"] = dates_at - retard
        table["module_atomique_nT"] = module_recale
        table["atomique_sature_brut"] = sat_brut
        table["atomique_sature"] = sat_recale
        table["Bz_nv_nT"] = bz
        table["Bx_fluxgate_nT"] = fg_pts[:, 0]
        table["By_fluxgate_nT"] = fg_pts[:, 1]
        table["Bz_fluxgate_nT"] = fg_pts[:, 2]
        table["module_fluxgate_nT"] = np.linalg.norm(fg_pts, axis=1)
        table["delta_T_K"] = dT_ligne
        table["module_vrai_nT"] = mod_ext[fin]
        table["Bz_vrai_nT"] = b_enu[fin, 2]
        table["demi_tour"] = [bool(ligne[i].demi_tour) for i in fin]
        table["cap_deg"] = [float(ligne[i].cap_deg) for i in fin]
        table["roulis_deg"], table["tangage_deg"], table["lacet_deg"] = att_mes[fin].T
        table["roulis_vrai_deg"], table["tangage_vrai_deg"], table["lacet_vrai_deg"] = att_vrai[fin].T
        table["Bx_corps_vrai_nT"], table["By_corps_vrai_nT"], table["Bz_corps_vrai_nT"] = b_corps[fin].T
        mesures.append(table)

    if not mesures:
        raise ValueError("Aucune ligne assez longue pour une fenêtre commune.")

    df = pd.concat(mesures, ignore_index=True)
    return dict(
        mesures=df,
        lignes=lignes,
        carte=carte,
        objets=objets,
        fond=fond,
        fond_norm=fond_norm,
        types=types,
        petits=petits,
        a_cfg=a_cfg,
        alignes=alignes,
        methode=methode,
    )


def calibrer_capteur_hybride(
    fluxgate=None,
    hybride=None,
    atomique=None,
    champ_cal=None,
) -> CalibrationHybride:
    """Calibre en phase 1 le Fluxgate (B1) et Tolles-Lawson (B5) sur une manœuvre 3D sans mine."""
    h = _fusion(d_hybride, hybride or {})
    f = _fusion(d_fluxgate, fluxgate or {})
    a = _fusion(d_atomique, atomique or {})
    n = dict(d_nv)

    dT_cal = float(f["delta_T"](0.0)) if callable(f["delta_T"]) else float(f["delta_T"])
    f_cal = {**f, "delta_T": dT_cal, "derive_T_K_par_s": 0.0}

    c_cal = _fusion(
        d_champ,
        {
            "zone": [0.0, 4.0, 0.0, 4.0],
            "espacement": 1.0,
            "n_m16": 0,
            "n_grosses": 0,
            "n_debris": 0,
            "sigma_sol_nT": 0.0,
            "sigma_roulis_deg": 20.0,
            "sigma_tangage_deg": 20.0,
            "sigma_lacet_deg": 30.0,
            "tau_attitude_s": 1.5,
            "mesure_demi_tours": True,
            "duree_demi_tour": 2.0,
            "seed": 5,
            "seed_attitude": 99,
            **(champ_cal or {}),
        },
    )

    params_drone = (
        ParametresBruitDrone(distance_m=float(h["distance_drone_m"]))
        if h["avec_bruit_drone"]
        else None
    )
    brut = _simuler_brut_capteurs(c_cal, a, n, f_cal, params_drone, avec_nv=False)
    mes = brut["mesures"]

    B_fg = mes[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy()
    B_opm = mes["module_atomique_nT"].to_numpy()
    sat = mes["atomique_sature"].to_numpy()

    cal_3d = calibrer_fluxgate_3d(B_fg, B_opm)

    cal_tl = None
    if h["avec_tolles_lawson"]:
        pk = ParametresKalman(
            sigma_fg_nT=float(h["sigma_fg_nT"]),
            sigma_opm_nT=float(h["sigma_opm_nT"]),
            sigma_B_rw=float(h["sigma_B_rw"]),
            sigma_derive_b=float(h["sigma_derive_b"]),
            sigma_b0_nT=h["sigma_b0_nT"],
            seuil_mahalanobis_sq=float(h["seuil_mahalanobis_sq"]),
            seuil_saut_dt_s=float(h["seuil_saut_dt_s"]),
        )
        ekf1 = filtrer_kalman_hybride(
            mes["t_s"].to_numpy(), B_fg, B_opm, cal=cal_3d, atomique_sature=sat, params=pk
        )
        etat1 = lisseur_rts(ekf1) if h["avec_rts"] else ekf1
        cal_tl = calibrer_tolles_lawson(
            mes["t_s"].to_numpy(),
            etat1.B_est_nT,
            etat1.module_est_nT,
            brut["fond_norm"],
            masque_valide=~sat,
            alpha_ridge=float(h["alpha_ridge_tl"]),
        )

    return CalibrationHybride(
        cal_3d=cal_3d,
        cal_tl=cal_tl,
        fond_nT=brut["fond_norm"],
        params_drone=params_drone,
        delta_T_cal=dT_cal,
    )


def simuler(
    champ=None,
    atomique=None,
    nv=None,
    fluxgate=None,
    hybride=None,
    *,
    calibration: CalibrationHybride | None = None,
):
    """Simule un tirage complet avec OPM, NV, Fluxgate et capteur hybride corrigé."""
    c = _fusion(d_champ, champ or {})
    a = _fusion(d_atomique, atomique or {})
    n = _fusion(d_nv, nv or {})
    f = _fusion(d_fluxgate, fluxgate or {})
    h = _fusion(d_hybride, hybride or {})

    if calibration is None:
        calibration = calibrer_capteur_hybride(fluxgate=f, hybride=h, atomique=a)

    brut = _simuler_brut_capteurs(
        c, a, n, f, calibration.params_drone, avec_nv=bool(h["avec_nv"])
    )
    table = brut["mesures"]

    t_s = table["t_s"].to_numpy()
    B_fg = table[["Bx_fluxgate_nT", "By_fluxgate_nT", "Bz_fluxgate_nT"]].to_numpy()
    B_opm = table["module_atomique_nT"].to_numpy()
    sat = table["atomique_sature"].to_numpy()

    dT0 = float(f["delta_T"](t_s[0])) if callable(f["delta_T"]) else float(f["delta_T"])
    sigma_b0 = h["sigma_b0_nT"]
    if sigma_b0 is None and abs(dT0 - calibration.delta_T_cal) > 0.5:
        sigma_b0 = max(1.0, 0.5 * abs(dT0 - calibration.delta_T_cal))

    pk = ParametresKalman(
        sigma_fg_nT=float(h["sigma_fg_nT"]),
        sigma_opm_nT=float(h["sigma_opm_nT"]),
        sigma_B_rw=float(h["sigma_B_rw"]),
        sigma_derive_b=float(h["sigma_derive_b"]),
        sigma_b0_nT=sigma_b0,
        seuil_mahalanobis_sq=float(h["seuil_mahalanobis_sq"]),
        seuil_saut_dt_s=float(h["seuil_saut_dt_s"]),
    )

    ekf = filtrer_kalman_hybride(
        t_s, B_fg, B_opm, cal=calibration.cal_3d, atomique_sature=sat, params=pk
    )
    final = lisseur_rts(ekf) if h["avec_rts"] else ekf

    if h["avec_tolles_lawson"] and calibration.cal_tl is not None:
        module_hyb, _ = appliquer_tolles_lawson(
            t_s, final.B_est_nT, final.module_est_nT, calibration.cal_tl
        )
    else:
        module_hyb = final.module_est_nT

    B_enu_hyb = corps_vers_enu(
        final.B_est_nT,
        table["lacet_deg"].to_numpy(),
        table["tangage_deg"].to_numpy(),
        table["roulis_deg"].to_numpy(),
    )

    table["Bx_hybride_corps_nT"] = final.B_est_nT[:, 0]
    table["By_hybride_corps_nT"] = final.B_est_nT[:, 1]
    table["Bz_hybride_corps_nT"] = final.B_est_nT[:, 2]
    table["Bx_hybride_nT"] = B_enu_hyb[:, 0]
    table["By_hybride_nT"] = B_enu_hyb[:, 1]
    table["Bz_hybride_nT"] = B_enu_hyb[:, 2]
    table["module_hybride_ekf_nT"] = ekf.module_est_nT
    table["module_hybride_nT"] = module_hyb
    table["anomalie_hybride_nT"] = module_hyb - brut["fond_norm"]
    table["biais_hybride_x_nT"] = final.biais_est_nT[:, 0]
    table["biais_hybride_y_nT"] = final.biais_est_nT[:, 1]
    table["biais_hybride_z_nT"] = final.biais_est_nT[:, 2]
    table["opm_utilise_hybride"] = final.opm_utilise

    dt = a["tau_s"]
    fs = c["fs"]
    objets = brut["objets"]
    debris = objets.loc[~objets["mine"], "type"]
    types = brut["types"]
    carte = brut["carte"]
    fond = brut["fond"]

    graines = {k: c[k] for k in ("seed", "seed_sol", "seed_vol", "seed_externe", "seed_attitude")}
    graines.update(atomique=a["graine"], nv=n["graine"], fluxgate=f["graine"], orientation_nv=2026)

    resume = dict(
        n_debris=len(debris),
        debris_par_type=debris.value_counts().to_dict(),
        n_mines=len(types),
        n_M16=brut["petits"],
        n_M15=types.count("M15"),
        n_M19=types.count("M19"),
        sigma_sol_nT=c["sigma_sol_nT"],
        hurst_sol=c["hurst_sol"],
        vitesse_m_s=c["v"],
        distance_lignes_m=c["espacement"],
        pas_entree_m=c["v"] / fs,
        pas_mesure_m=c["v"] * dt,
        fenetre_s=dt,
        cadence_hz=n["cadence_hz"],
        N_nv_total=n["N_total"],
        N_nv_alignes=brut["alignes"],
        proportion_imparfaits=n["proportion_imparfaits"],
        methode_nv=brut["methode"],
        reference_vect_nt=fond.tolist(),
        champ=c,
        atomique=brut["a_cfg"],
        nv=n,
        fluxgate=f,
        hybride=h,
    )

    return dict(
        mesures=table,
        lignes=brut["lignes"],
        objets=objets,
        carte=dict(
            X_m=carte.X_m,
            Y_m=carte.Y_m,
            h_m=carte.h_m,
            delta_B_nT=carte.B_nT - fond,
            anomalie_nT=carte.B_total_nT - c["F_nT"],
        ),
        graines=graines,
        parametres=resume,
        calibration=calibration,
    )


def _cle_calibration(champ_cfg, atomique_cfg, fluxgate_cfg, hybride_cfg):
    def _norm(v):
        if isinstance(v, (list, tuple)):
            return tuple(_norm(x) for x in v)
        if callable(v):
            return id(v)
        return v

    f_key = tuple(
        (k, _norm(v))
        for k, v in sorted(fluxgate_cfg.items())
        if k not in ("delta_T", "derive_T_K_par_s", "graine")
    )
    h_key = tuple(
        (k, _norm(v))
        for k, v in sorted(hybride_cfg.items())
        if k in ("avec_bruit_drone", "distance_drone_m", "avec_tolles_lawson", "avec_rts", "alpha_ridge_tl")
    )
    a_key = tuple(
        (k, _norm(v))
        for k, v in sorted(atomique_cfg.items())
        if k != "graine"
    )
    geo_key = (
        float(champ_cfg["F_nT"]),
        float(champ_cfg["inclinaison_deg"]),
        float(champ_cfg["declinaison_deg"]),
    )
    return (geo_key, f_key, h_key, a_key)


def campagne(
    N,
    variations=None,
    *,
    graine_campagne=2026,
    fraction_vides=0.2,
    champ=None,
    atomique=None,
    nv=None,
    fluxgate=None,
    hybride=None,
    dossier=None,
):
    """Lance une campagne de N tirages avec mise en cache de la calibration hybride."""
    if not isinstance(N, int) or N < 1 or not 0 <= fraction_vides <= 1:
        raise ValueError("N entier >= 1 et fraction_vides dans [0,1] requis.")
    options = dict(
        champ=dict(
            sigma_sol_nT=[0.5, 1, 2, 5, 10, 20],
            hurst_sol=[0.1, 0.2, 0.3],
            n_m16=list(range(4)),
            n_grosses=list(range(6)),
        ),
        atomique={},
        nv={},
        fluxgate={},
        hybride={},
    )
    bases = dict(
        champ=_fusion(d_champ, champ or {}),
        atomique=_fusion(d_atomique, atomique or {}),
        nv=_fusion(d_nv, nv or {}),
        fluxgate=_fusion(d_fluxgate, fluxgate or {}),
        hybride=_fusion(d_hybride, hybride or {}),
    )
    for groupe, choix in (variations or {}).items():
        if groupe not in options:
            raise ValueError(f"Groupe inconnu : {groupe}")
        options[groupe].update(choix)
    for groupe, choix in options.items():
        _fusion(bases[groupe], choix)
        for cle, valeurs in choix.items():
            if cle.startswith("seed") or cle == "graine" or not len(valeurs):
                raise ValueError(f"Liste vide ou graine réservée : {groupe}.{cle}")

    ordre = np.random.default_rng(np.random.SeedSequence([graine_campagne, 0]))
    vides = set(ordre.permutation(N)[: int(np.floor(N * fraction_vides + 0.5))])
    cache_cal: dict[tuple, CalibrationHybride] = {}
    resultats = []

    for i in range(N):
        flux = np.random.SeedSequence([graine_campagne, 1, i]).spawn(8)
        rng = np.random.default_rng(flux[0])
        configs = {k: v.copy() for k, v in bases.items()}
        for groupe, choix in options.items():
            for cle, valeurs in sorted(choix.items()):
                configs[groupe][cle] = valeurs[rng.integers(len(valeurs))]
        if i in vides:
            configs["champ"].update(n_m16=0, n_grosses=0)
        cles = (
            ("champ", "seed"),
            ("champ", "seed_sol"),
            ("champ", "seed_vol"),
            ("champ", "seed_externe"),
            ("atomique", "graine"),
            ("nv", "graine"),
            ("fluxgate", "graine"),
        )
        for (groupe, cle), source in zip(cles, flux[1:]):
            configs[groupe][cle] = int(source.generate_state(1)[0])

        cle_cal = _cle_calibration(
            configs["champ"], configs["atomique"], configs["fluxgate"], configs["hybride"]
        )
        if cle_cal not in cache_cal:
            cache_cal[cle_cal] = calibrer_capteur_hybride(
                fluxgate=configs["fluxgate"],
                hybride=configs["hybride"],
                atomique=configs["atomique"],
                champ_cal={
                    "F_nT": configs["champ"]["F_nT"],
                    "inclinaison_deg": configs["champ"]["inclinaison_deg"],
                    "declinaison_deg": configs["champ"]["declinaison_deg"],
                },
            )

        r = simuler(**configs, calibration=cache_cal[cle_cal])
        r["graines"].update(campagne=graine_campagne, numero=i)
        if dossier is not None:
            dest = Path(dossier) / f"{i:04d}"
            dest.mkdir(parents=True, exist_ok=False)
            (dest / "parametres.json").write_text(
                json.dumps(
                    dict(parametres=r["parametres"], graines=r["graines"]),
                    indent=2,
                    default=_json_serialisable,
                ),
                encoding="utf-8",
            )
            r["mesures"].to_csv(dest / "mesures.csv", index=False)
            r["objets"].to_csv(dest / "objets.csv", index=False)
            np.savez_compressed(dest / "carte.npz", **r["carte"])
            pd.DataFrame.from_records(
                (
                    (
                        m.ligne, m.t_s, *m.position_m, *m.B_nT, m.B_total_nT,
                        *m.B_corps_nT, *m.attitude_deg, m.demi_tour,
                    )
                    for l in r["lignes"]
                    for m in l
                ),
                columns=[
                    "ligne", "t_s", "x_m", "y_m", "z_m", "Bx_nT", "By_nT", "Bz_nT", "B_total_nT",
                    "Bx_corps_nT", "By_corps_nT", "Bz_corps_nT",
                    "roulis_deg", "tangage_deg", "lacet_deg", "demi_tour",
                ],
            ).to_csv(dest / "champ_entree.csv", index=False)
        resultats.append(r)

    if dossier is not None:
        index = [
            dict(
                numero=r["graines"]["numero"],
                graine_campagne=graine_campagne,
                seed=r["graines"]["seed"],
                dossier=f"{i:04d}",
                n_mines=r["parametres"]["n_mines"],
                n_debris=r["parametres"]["n_debris"],
                mesures=len(r["mesures"]),
            )
            for i, r in enumerate(resultats)
        ]
        pd.DataFrame(index).to_csv(Path(dossier) / "index.csv", index=False)

    return resultats

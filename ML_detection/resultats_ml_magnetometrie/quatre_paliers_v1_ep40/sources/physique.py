"""Simulation appariée à 3 m/s. Deux cartes issues d'un enregistrement fluxgate commun."""
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from random import Random
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "louis"))
from hybridation import campagne_capteur_hybride as h
from hybridation.calibration_3d import appliquer_calibration
from scenario import generer_scenario
from capteur_atomique import BRUIT_ROSE_FMIN_HZ, Reglages, simuler as lecture_cs

PAS = .05
COTE = 121
GRAINE_CAMPAGNE = 64109
PARTS = ("train", "selection", "calibration", "test", "illustration")
PETIT = dict(train=256, selection=32, calibration=32, test=96)
GRAND = dict(train=1024, selection=96, calibration=96, test=256)
P3 = dict(train=4096, selection=256, calibration=256, test=768)
P4 = dict(train=8192, selection=512, calibration=512, test=1536)
PALIERS = {"petit":PETIT, "grand":GRAND, "p4096":P3, "p8192":P4}
DEFAUTS = dict(offset_statique=[120e-9, -85e-9, 210e-9],
               echelle_statique=[.015, -.012, .018], ortho_statique_deg=[.45, -.35, .30])
FG_CAL = {**h.d_fluxgate, **DEFAUTS, "delta_T":1.5, "derive_T_K_par_s":0.}
AT = {**h.d_atomique, "bruit_rose_pt":1.5, "retard_s":.025}
PK = h.ParametresKalman(sigma_b0_nT=.5, sigma_derive_b=.01, sigma_opm_nT=.10)
DRONE = h.ParametresBruitDrone(distance_m=2.2)
POIDS = .75
COMMUN = dict(zone=[0.,6.,0.,6.], v=3., fs=4000., mesure_demi_tours=True,
              debord=1., duree_demi_tour=1.5, sigma_roulis_deg=2., sigma_tangage_deg=2.,
              sigma_lacet_deg=2., sigma_xy=.01, sigma_alti=.01, amplitude_diurne_nT=0.,
              espacement_min=.5)
VARIABLES = dict(direction=["NS","EO"], h=[.5,.6,.8], espacement=[.1,.15],
                 sigma_h=[0.,.015], sigma_sol_nT=[.5,2.,5.,10.], hurst_sol=[.1,.2,.3],
                 sigma_pulsations_nT=[0.,.35], n_debris=[0,3,8,15],
                 regroupement_debris=[False,True])


def graine(part, i):
    return ((8*(6*i + PARTS.index(part)) + 1) << 32) | GRAINE_CAMPAGNE


@lru_cache(None)
def indices_vides(part):
    if part == "illustration":
        return frozenset()
    p = PARTS.index(part)
    petits, grands = PETIT[part], GRAND[part]
    rng = np.random.default_rng([GRAINE_CAMPAGNE, p, 719])
    quota = lambda n: int(.05*n + .5)
    premier = rng.permutation(petits)[:quota(petits)]
    ajout = petits + rng.permutation(grands-petits)[:quota(grands)-quota(petits)]
    vides = set(map(int, np.r_[premier, ajout]))
    debut = grands
    for tailles in (P3, P4):
        fin = tailles[part]
        vides.update(map(int, debut + rng.permutation(fin-debut)[:quota(fin)-quota(debut)]))
        debut = fin
    return frozenset(vides)


def parametres(seed):
    if seed & 0xffffffff != GRAINE_CAMPAGNE or (seed >> 32) % 8 != 1:
        raise ValueError("Graine de scène incompatible avec cette campagne.")
    ident = (seed >> 32) // 8
    i, code = divmod(ident, 6)
    part = PARTS[code]
    rng = np.random.default_rng(seed - (1 << 32))
    variantes = {k:v[int(rng.integers(len(v)))] for k,v in sorted(VARIABLES.items())}
    couples = [(a,b) for a in range(3) for b in range(5) if a+b]
    n16, ng = (0,0) if i in indices_vides(part) else couples[int(rng.integers(len(couples)))]
    champ = {**h.d_champ, **COMMUN, **variantes, "n_m16":n16, "n_grosses":ng,
             "seed":seed, "seed_sol":seed+(1<<32), "seed_vol":seed+(2<<32),
             "seed_externe":seed+(3<<32)}
    if part == "illustration" or i >= GRAND[part]:
        champ["seed_attitude"] = seed + (5 << 32)
    at = {**AT,"photocourant_a":(3.5e-6,5.05e-6)[int(rng.integers(2))],
          "graine":seed+(4<<32)}
    fg = {**FG_CAL, "delta_T":5.5, "derive_T_K_par_s":.015,
          "graine":int(np.random.SeedSequence([seed,4169]).generate_state(1)[0])}
    return champ, at, fg


def rose(n, r, t):
    """Même flux Random.gauss (paires Box-Muller), spectre et interpolation que la branche."""
    pas = r.tau_s
    indices = (t-t[0])/pas
    k0 = math.ceil((indices[-1]+1)*pas*BRUIT_ROSE_FMIN_HZ)
    duree = k0/BRUIT_ROSE_FMIN_HZ
    taille = 1 << max(2,(math.ceil(duree/pas)-1).bit_length())
    fin = min(taille//2, math.ceil(duree/(2*pas)))
    k = np.arange(k0, fin)
    rng = Random(f"bruit rose:{r.graine}")
    uniforms = np.fromiter((rng.random() for _ in range(2*len(k))),float,2*len(k)).reshape(-1,2)
    rayons = np.sqrt(-2*np.log(1-uniforms[:,1])) * (r.bruit_rose_pt*1e-3/(2*np.sqrt(k)))
    angles = math.tau * uniforms[:,0]
    spectre = np.zeros(taille//2+1,complex)
    spectre[k] = rayons*(np.cos(angles)+1j*np.sin(angles))
    y = np.fft.irfft(spectre,n=taille)*taille
    x = indices*(taille*pas/duree)
    j = x.astype(int)
    return y[j]*(1-(x-j)) + y[np.minimum(j+1,taille-1)]*(x-j)


def lectures(champ, at, fg, drone):
    """Même chaîne temporelle que la branche, lue depuis les colonnes du scénario."""
    terrain = dict(champ)
    petits, grosses = terrain.pop("n_m16"), terrain.pop("n_grosses")
    terrain.pop("pas_carte_m")
    rng = np.random.default_rng(np.random.SeedSequence([terrain["seed"],15,19]))
    types = ["M16"]*petits + rng.choice(["M15","M19"],grosses).tolist()
    serie, objets, p = generer_scenario(**terrain,n_mines=len(types),types_imposes=types)
    fond = float(np.linalg.norm(p["B0_nT"]))
    reg = Reglages(**{k:v for k,v in {**at,"reference_nt":fond}.items() if k!="retard_s"})
    dt = reg.tau_s
    pas = round(champ["fs"]*dt)
    decalage = round(at["retard_s"]/dt)
    assert np.isclose(decalage*dt,at["retard_s"])
    param_fg = {k:v for k,v in fg.items() if k not in
        ("f_min","f_max","n_poles","graine","delta_T","derive_T_K_par_s","repere","continuer_etat")}
    seed_fg = int(np.random.SeedSequence([fg["graine"],0]).generate_state(1)[0])
    etat = h.init_fluxgate(fg["b_pink"],fg["f_min"],fg["f_max"],fg["n_poles"],seed_fg)
    debut, precedent = serie.t.iloc[0], None
    blocs = []
    for ident, ligne in serie.groupby("ligne", sort=False):
        t = ligne.t.to_numpy()
        fin = np.arange(pas,len(t),pas)
        if not fin.size:
            continue
        b = ligne[["Bx_corps","By_corps","Bz_corps"]].to_numpy()
        if drone is not None:
            b = b + h.simuler_champ_drone(t,b,drone)
        module = np.linalg.norm(b,axis=1)
        fenetres = ((module[:-1] + module[1:])*.5)[:fin[-1]].reshape(-1,pas).mean(axis=1)
        dates = t[fin]
        r = replace(reg,graine=int(np.random.SeedSequence([reg.graine,int(ident)]).generate_state(1)[0]))
        at_brut = np.asarray(lecture_cs(fenetres,replace(r,bruit_rose_pt=0.),temps_s=dates,fin_fenetre=True))
        at_brut += rose(len(dates),r,dates)
        opm = np.full_like(at_brut,np.nan)
        compte = max(0,len(at_brut)-decalage)
        opm[:compte] = at_brut[decalage:]
        saturation = (np.abs(opm-r.reference_nt) >= r.limite_hz/h.GAMMA_HZ_NT-.05)
        if precedent is not None and dates[0]-precedent > 1.5*dt:
            h.avancer_etat_fluxgate(etat,(dates[0]-precedent)-dt,fg["b_pink"],fg["k_rw"])
        delta_T = fg["delta_T"] + fg["derive_T_K_par_s"]*(dates-debut)
        brut = h.mesurer_fluxgate_serie(dt,b[fin]*1e-9,delta_T,etat,**param_fg)*1e9
        gps = ligne[["x_mes","y_mes"]].to_numpy()[fin]
        blocs.append((dates,brut,opm,saturation,gps))
        precedent=dates[-1]
    return (*[np.concatenate(col) for col in zip(*blocs)], objets, fond)


def vecteurs(t,fg,opm,sat,cal):
    b = appliquer_calibration(fg,cal.L,cal.b0)
    ekf = h.filtrer_kalman_hybride(t,fg,opm,cal=cal,atomique_sature=sat,params=PK)
    return b,h.lisseur_rts(ekf).B_est_nT


@lru_cache(maxsize=1)
def etalonner():
    manoeuvre = {**h.d_champ,"zone":[0.,4.,0.,4.],"espacement":1.,"n_m16":0,"n_grosses":0,
                 "n_debris":0,"sigma_sol_nT":0.,"sigma_roulis_deg":20.,"sigma_tangage_deg":20.,
                 "sigma_lacet_deg":30.,"tau_attitude_s":1.5,"mesure_demi_tours":True,
                 "duree_demi_tour":2.,"seed":5,"seed_attitude":99}
    _,b,_,_,_,_,fond = lectures(manoeuvre,AT,FG_CAL,None)
    cal = h.calibrer_fluxgate_3d(b,np.full(len(b),fond))
    if not (cal.succes and cal.observable):
        raise RuntimeError("Étalonnage de banc non observable.")
    t,b,opm,sat,_,_,fond = lectures(manoeuvre,AT,FG_CAL,DRONE)
    tls = tuple(h.calibrer_tolles_lawson(t,v,np.linalg.norm(v,axis=1),fond,alpha_ridge=.001)
                for v in vecteurs(t,b,opm,sat,cal))
    return cal,tls


def chemin(racine, seed):
    return Path(racine)/"scenes"/f"{seed}.npz"


def produire(seed, racine, calibrations=None):
    cible = chemin(racine,seed)
    if cible.exists():
        return seed
    champ, at, fg = parametres(seed)
    cal,tls = calibrations if calibrations is not None else etalonner()
    t,b,cs,sat,gps,objets,fond = lectures(champ,at,fg,DRONE)
    dedans = ((gps>=0)&(gps<=6.)).all(axis=1)
    ix,iy = np.floor(gps[dedans]/PAS+.5).astype(int).T
    pixels = iy*COTE+ix
    n = np.bincount(pixels,minlength=COTE*COTE)
    support = n>0
    cartes=[]
    for v,tl in zip(vecteurs(t,b,cs,sat,cal),tls):
        z,_ = h.appliquer_tolles_lawson(t,v,np.linalg.norm(v,axis=1),tl)
        sommes=np.bincount(pixels,weights=z[dedans]-fond,minlength=n.size)
        cartes.append(np.divide(sommes,n,out=np.zeros(n.size),where=support))
    cartes[1]=cartes[0]+POIDS*(cartes[1]-cartes[0])
    cartes=np.asarray(cartes,dtype=np.float32).reshape(2,COTE,COTE)
    assert np.isfinite(cartes).all() and support.any()
    cible.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(seed=seed,champ=champ,cesium=at,fluxgate=fg,fenetres=len(t),
              types_mines=objets.loc[objets.mine,"type"].tolist(),
              types_debris=objets.loc[~objets.mine,"type"].tolist())
    with NamedTemporaryFile(dir=cible.parent,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f,cartes=cartes,masque=support.reshape(COTE,COTE),
                mines=objets.loc[objets.mine,["x","y","z"]].to_numpy(dtype=float),
                debris=objets.loc[~objets.mine,["x","y","z"]].to_numpy(dtype=float),
                meta=json.dumps(meta,ensure_ascii=False))
        os.replace(tmp,cible)
    finally:
        tmp.unlink(missing_ok=True)
    return seed

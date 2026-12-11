"""Simulation du magnétomètre NV issue de simulation_spin.ipynb.

estimer_bz traite directement les données horodatées de champ_par_ligne.
Les fonctions du notebook restent disponibles pour étudier un tir, une fenêtre,
la fluorescence, la reconstruction ou la précision. Aucun calcul de scénario
ni affichage n’est lancé à l’import.

Exemple avec le répertoire Champ_mag du projet sur le chemin d’import Python :

    from champ import b0_vecteur
    from champ_par_ligne import REGLAGES, champ_par_ligne
    from capteur_nv import estimer_bz

    scenario = champ_par_ligne(REGLAGES, pt=False)
    # Fond vertical signé pour les réglages géomagnétiques par défaut du scénario.
    b0z_nt = float(b0_vecteur()[2] * 1e9)
    bz_nt = estimer_bz(scenario, "Relais", {"b_ref_nt": b0z_nt}, N_nv=1_000_000)

"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Constantes physiques (fréquences ordinaires, puis angulaires).
D_HZ = 2.87e9
ZEEMAN_HZ_NT = 28.0
GAMMA = 2 * np.pi * ZEEMAN_HZ_NT  # rad/(s nT)

# Toutes les valeurs ci-dessous sont des hypothèses de démonstration.
b_ref_nt = 50_000.0
cadence_hz = 100.0
longueur = 1000
tau_s = 100e-6
preparation_s = 5e-6
lecture_s = 5e-6
t2_ramsey_s = 80e-6
t2_echo_s = 400e-6
visibilite_initiale = 0.95
exposant = 1.5
theta_rad = np.pi / 2  # dernier analyseur en quadrature positive
f0_photons, f1_photons = 0.08, 0.05  # photons détectés par tir selon l’état du NV

budget_s = 6.38e-3  # Budget par fenêtre, préparation et lecture incluses
fractions_relais = (0.25, 0.50, 0.75, 1.00)
tolerance_stabilite_nt = 0.03  # seuil de diagnostic du champ lent simulé
avec_comptage = True
dossier = Path("graphes_et_donnees")


def integrale_champ(b_nt, cadence_hz, reference_nt, *, temps_s=None):
    """Primitive de B - B_ref en nT·s : interpolation linéaire entre échantillons."""
    b = np.asarray(b_nt, dtype=float) - reference_nt
    if b.ndim != 1 or b.size < 2 or not np.all(np.isfinite(b)) or cadence_hz <= 0:
        raise ValueError("Il faut une série finie de deux points au moins et une cadence positive.")
    # Les lignes EM peuvent avoir des dates différentes de la grille du notebook.
    t = np.arange(b.size) / cadence_hz if temps_s is None else np.asarray(temps_s, dtype=float)
    if t.shape != b.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Il faut une date finie par échantillon, en ordre strictement croissant.")
    pas = np.diff(t)
    aire = np.r_[0.0, np.cumsum((b[:-1] + b[1:]) * pas / 2)]
    derivee = np.diff(b) / pas

    def primitive(instants):
        u = np.asarray(instants)
        if np.any(u < t[0]) or np.any(u > t[-1] + 1e-12):
            raise ValueError("Interrogation hors du domaine temporel du champ.")
        i = np.minimum(np.searchsorted(t, u, side="right") - 1, b.size - 2)
        dt = u - t[i]
        return aire[i] + b[i] * dt + 0.5 * derivee[i] * dt**2

    return primitive


def integrale_ac(f_hz, duree_s):
    """Intégrale complexe de exp(i 2π f t) de zéro à duree_s, y compris f=0."""
    produit = np.asarray(f_hz) * duree_s
    return duree_s * np.sinc(produit) * np.exp(1j * np.pi * produit)


@dataclass(frozen=True)
class CalendrierTirs:
    """Temps en secondes, groupes de lecture et instant de retournement du spin."""

    durees_s: np.ndarray
    groupes: np.ndarray
    departs_s: np.ndarray
    actif_s: float
    fenetre_s: float
    retournement_s: float | None

    @property
    def interrogations_s(self):
        return self.durees_s[self.groupes]


def temps_avant(duree_s, retournement_s):
    """Durée écoulée avant le retournement par l’impulsion π."""
    return duree_s if retournement_s is None else np.minimum(duree_s, retournement_s)


def temps_effectif(duree_s, retournement_s):
    """Durée signée qui multiplie un champ constant dans la phase."""
    return 2 * temps_avant(duree_s, retournement_s) - duree_s


def noyau_ac(f_hz, duree_s, retournement_s, gamma=GAMMA):
    """Réponse complexe en rad/nT, dans le repère des impulsions."""
    avant_s = temps_avant(duree_s, retournement_s)
    return gamma * (2 * integrale_ac(f_hz, avant_s) - integrale_ac(f_hz, duree_s))


def reponse_moteur(f_hz, duree_s, debut_s, retournement_s, gamma=GAMMA):
    """Réponse complexe du tir daté dans le repère du moteur."""
    return (noyau_ac(f_hz, duree_s, retournement_s, gamma)
            * np.exp(2j * np.pi * f_hz * debut_s))


def calendrier(nom, *, fenetre_s=None, durees_s=None, tau_s=tau_s,
               preparation_s=preparation_s, lecture_s=lecture_s,
               fractions_relais=fractions_relais):
    """Dates effectives des tirs et groupe de durée correspondant."""
    fenetre_s = budget_s if fenetre_s is None else fenetre_s
    if not np.isfinite([tau_s, fenetre_s, preparation_s, lecture_s]).all() or (
        min(tau_s, fenetre_s) <= 0 or min(preparation_s, lecture_s) < 0
    ):
        raise ValueError("Vérifier les temps d’acquisition.")
    if nom in ("Relais", "Hahn"):
        fractions = fractions_relais if nom == "Relais" else (1.0,)
        durees = tau_s * np.asarray(fractions)
        if durees_s is not None or np.any((durees <= 0) | (durees > tau_s)):
            raise ValueError("Vérifier les arrêts du protocole à écho.")
        retournement = tau_s / 2
    elif nom == "Ramsey":
        durees = np.asarray([tau_s] if durees_s is None else durees_s, dtype=float)
        retournement = None
    else:
        raise ValueError(f"Protocole inconnu : {nom}.")
    if durees.ndim != 1 or not durees.size or not np.isfinite(durees).all() or np.any(durees <= 0):
        raise ValueError("Les durées d’interrogation doivent être finies et positives.")
    cycle = durees + preparation_s + lecture_s
    repetitions = int(np.floor(fenetre_s / cycle.sum() + 1e-10))
    if repetitions < 1:
        raise ValueError("Budget inférieur à un cycle complet de lectures.")
    groupes = np.tile(np.arange(len(durees)), repetitions)
    departs = np.r_[0., np.cumsum(cycle[groupes])[:-1]] + preparation_s
    return CalendrierTirs(durees, groupes, departs, float(cycle.sum() * repetitions),
                         fenetre_s, retournement)


def visibilite(duree_s, retournement_s, *, visibilite_initiale=visibilite_initiale,
               t2_echo_s=t2_echo_s, t2_ramsey_s=t2_ramsey_s, exposant=exposant,
               f0_photons=f0_photons, f1_photons=f1_photons):
    """Contraste restant après les portions libres et refocalisées du tir."""
    if not (0 < visibilite_initiale <= 1 and 0 <= f1_photons < f0_photons
            and min(t2_echo_s, t2_ramsey_s, exposant) > 0):
        raise ValueError("Vérifier visibilité, cohérence et niveaux optiques.")
    libre = temps_effectif(duree_s, retournement_s)
    refocalise = duree_s - libre
    return visibilite_initiale * np.exp(
        -(libre / t2_ramsey_s)**exposant - (refocalise / t2_echo_s)**exposant
    )


def lecture(phase, vis, *, f0=f0_photons, f1=f1_photons, theta=theta_rad):
    """Population de m_s = 0 et moyenne en photons détectés par tir."""
    p0 = (1 + vis * np.cos(phase - theta)) / 2
    if np.any((p0 < 0) | (p0 > 1)):
        raise ArithmeticError("Probabilité hors de [0,1].")
    return p0, f1 + (f0 - f1) * p0


def verifier_effectif(N_nv):
    """Vérifie que le nombre de centres utiles est entier et positif."""
    if isinstance(N_nv, (bool, np.bool_)) or not isinstance(N_nv, (int, np.integer)) or N_nv < 1:
        raise ValueError("N_nv doit être un entier strictement positif.")


@dataclass(frozen=True)
class CalibrationOptique:
    """Visibilités par durée et niveaux de fluorescence de tout l’ensemble."""

    visibilites: np.ndarray
    f0: float
    f1: float
    theta: float
    gamma: float

    def lire(self, phase, groupes=slice(None)):
        return lecture(phase, self.visibilites[groupes], f0=self.f0, f1=self.f1, theta=self.theta)


def calibration_optique(tirs, N_nv=1, *, f0=f0_photons, f1=f1_photons,
                        theta=theta_rad, gamma=GAMMA, **coherence):
    """Même collecte et même visibilité pour chacun des N_nv centres alignés."""
    verifier_effectif(N_nv)
    vis = visibilite(tirs.durees_s, tirs.retournement_s, f0_photons=f0,
                     f1_photons=f1, **coherence)
    return CalibrationOptique(vis, N_nv * f0, N_nv * f1, theta, gamma)


def dates_lectures(n_points, fs, departs, fenetres_s, fenetre_s, *, temps_s=None):
    """Place les fenêtres complètes sur la série régulièrement échantillonnée."""
    t = np.arange(n_points) / fs if temps_s is None else np.asarray(temps_s)
    pas = max(1, int(np.ceil(fenetre_s * fs - 1e-12)))
    fen = t[::pas] if fenetres_s is None else np.asarray(fenetres_s, dtype=float)
    fen = fen[fen + fenetre_s <= t[-1] + 1e-12]
    if not fen.size:
        raise ValueError("Série trop courte pour une fenêtre de mesure.")
    return t, fen, fen[:, None] + departs


def phase_champ(primitive, debut, durees_s, retournement_s, gamma=GAMMA):
    """Intègre le champ avec le changement de signe éventuel à l’impulsion π."""
    avant = temps_avant(durees_s, retournement_s)
    return gamma * (2 * primitive(debut + avant) - primitive(debut) - primitive(debut + durees_s))


def simuler(b_nt, fs, tirs, calibration, rng, *, reference_nt, frequence_hz=0.,
            amplitude_nt=0., phase_rad=0., bruit_comptage=True, fenetres_s=None, temps_s=None):
    """Simule les phases et l’acquisition optique à partir des champs injectés."""
    primitive = integrale_champ(b_nt, fs, reference_nt, temps_s=temps_s)
    _, fen, debut = dates_lectures(len(b_nt), fs, tirs.departs_s, fenetres_s, tirs.fenetre_s, temps_s=temps_s)
    ds = tirs.interrogations_s
    phases = phase_champ(primitive, debut, ds, tirs.retournement_s, calibration.gamma)
    if amplitude_nt:
        phases += amplitude_nt * np.real(
            reponse_moteur(frequence_hz, ds, debut, tirs.retournement_s, calibration.gamma)
            * np.exp(1j * phase_rad)
        )
    p0, mu = calibration.lire(phases, tirs.groupes)
    photons = rng.poisson(mu) if bruit_comptage else mu.copy()
    return dict(t=fen, phases=phases, p0=p0, mu=mu, photons=photons)


def fluorescence_alignee(nom, b_nt, fs, N_nv, rng, *, bruit_comptage=True,
                        fenetres_s=None):
    """Champ projeté en nT. mu et photons ont une ligne par fenêtre et une colonne par tir."""
    return analyser(nom, b_nt, fs, rng, N_nv=N_nv, bruit_comptage=bruit_comptage,
                    fenetres_s=fenetres_s)


axes_nv = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
# Dans le repère du scénario, l’axe utile est +z et le premier axe minoritaire
# se projette vers +x. Les trois axes minoritaires font 120° en azimut.
_azimuts_nv = 2 * np.pi * np.arange(3) / 3
_axes_nv_xyz = np.vstack((
    [0., 0., 1.],
    np.column_stack((np.sqrt(8/9) * np.cos(_azimuts_nv),
                     np.sqrt(8/9) * np.sin(_azimuts_nv), np.full(3, -1/3))),
))


def fluorescence_imparfaite(nom, B_vect, fs, N_nv, taux_imperfection, rng, *,
                            graine_orientation=2026, bruit_comptage=True,
                            fenetres_s=None, fond_minoritaire=None, temps_s=None,
                            tirs=None, calibration=None, axes=axes_nv, reference_vect_nt=None):
    """Somme les photons des quatre familles de NV dans le repère de B_vect.

    N_nv compte les centres alignés et taux_imperfection rapporte les autres
    centres à l’effectif total. La calibration fournie est celle des N_nv alignés.
    """
    champ = np.asarray(B_vect, dtype=float)
    if champ.ndim != 2 or champ.shape[1] != 3 or len(champ) < 2 or not np.isfinite(champ).all():
        raise ValueError("B_vect doit contenir au moins deux vecteurs finis de trois composantes.")
    verifier_effectif(N_nv)
    if not 0 <= taux_imperfection < 1:
        raise ValueError("taux_imperfection doit appartenir à [0, 1[.")

    # Un seul tirage de population par diamant. Réutiliser la graine pour le même cristal.
    n_hors_axe = round(N_nv * taux_imperfection / (1 - taux_imperfection))
    orientations = np.random.default_rng(graine_orientation)
    autres = orientations.multinomial(n_hors_axe, [1/3, 1/3, 1/3])
    effectifs = np.r_[N_nv, autres]
    if tirs is None:
        tirs = calendrier(nom)
    if calibration is None:
        calibration = calibration_optique(tirs, N_nv)
    if reference_vect_nt is None:
        reference_vect_nt = b_ref_nt * axes[0]
    ds = tirs.interrogations_s
    _, fen, debut = dates_lectures(len(champ), fs, tirs.departs_s, fenetres_s,
                                 tirs.fenetre_s, temps_s=temps_s)
    mu = np.zeros_like(debut)
    if fond_minoritaire is not None and (not np.isfinite(fond_minoritaire) or fond_minoritaire < 0):
        raise ValueError("Le fond minoritaire doit être positif ou nul (photons par NV et par tir).")
    # Chaque famille est accordée à sa projection du champ de référence.
    for k, (axe, effectif) in enumerate(zip(axes, effectifs)):
        if k and fond_minoritaire is not None:
            mu += effectif * fond_minoritaire
            continue
        if effectif:
            primitive = integrale_champ(champ @ axe, fs, reference_vect_nt @ axe, temps_s=temps_s)
            phase = phase_champ(primitive, debut, ds, tirs.retournement_s, calibration.gamma)
            mu += (effectif / N_nv) * calibration.lire(phase, tirs.groupes)[1]
    photons = rng.poisson(mu) if bruit_comptage else mu.copy()
    return dict(t=fen, mu=mu, photons=photons, effectifs=effectifs)


def phase_dc_groupes(tirs, calibration):
    """Phase acquise par nT constant à chaque durée d’interrogation."""
    return calibration.gamma * temps_effectif(tirs.durees_s, tirs.retournement_s)


def coefficients_dc(tirs, calibration):
    """Phase DC par nT, fond par tir et pentes optiques de l’ensemble NV."""
    k = phase_dc_groupes(tirs, calibration)[tirs.groupes]
    fond = calibration.lire(0., tirs.groupes)[1]
    pente_phase = (
        (calibration.f0 - calibration.f1) * calibration.visibilites[tirs.groupes]
        * np.sin(calibration.theta) / 2
    )
    return k, fond, pente_phase, k * pente_phase


def poids_dc(pente):
    """Poids des lectures dans la reconstruction linéaire en nT."""
    norme = pente @ pente
    if norme == 0:
        raise ValueError("Le calendrier ne fournit aucune pente DC.")
    return pente / norme


def estimer(photons, tirs, calibration):
    """Estime le résidu axial en nT pour chaque ligne de comptages."""
    mesures = np.asarray(photons)
    if mesures.ndim != 2 or mesures.shape[1] != len(tirs.groupes):
        raise ValueError("Attendu : une ligne par fenêtre et une colonne par tir.")
    _, fond, _, pente = coefficients_dc(tirs, calibration)
    if not np.any(pente):
        return np.full(len(mesures), np.nan)  # écho complet seul
    return (mesures - fond) @ poids_dc(pente)


def rms(valeurs):
    """Racine de la moyenne des carrés sur les valeurs finies."""
    valides = valeurs[np.isfinite(valeurs)]
    return np.sqrt(np.mean(valides**2)) if valides.size else np.nan


def variance_comptage(mu, pente):
    """Propage les variances de Poisson indépendantes dans le champ estimé."""
    return np.asarray(mu) @ poids_dc(pente)**2


def evaluer(b_nt, fs, fen, fenetre_s, ideal, mesure, *, reference_nt, seuil_nt):
    """Compare des estimations déjà calculées au champ lent de simulation."""
    primitive = integrale_champ(b_nt, fs, reference_nt)
    fin = fen + fenetre_s
    reference = (primitive(fin) - primitive(fen)) / fenetre_s
    temps = np.arange(len(b_nt)) / fs
    delta = np.asarray(b_nt) - reference_nt
    bornes = np.interp(np.stack([fen, fin], axis=1), temps, delta)
    debuts = np.searchsorted(temps, fen)
    fins = np.searchsorted(temps, fin)
    excursion = np.array([
        np.ptp(np.r_[extremites, delta[a:b]])
        for extremites, a, b in zip(bornes, debuts, fins)
    ])
    valides = np.isfinite(ideal) & np.isfinite(mesure)
    e_ideal = ideal[valides] - reference[valides]
    e_comptage = mesure[valides] - ideal[valides]
    e_total = mesure[valides] - reference[valides]
    return dict(reference=reference, excursion=excursion, depassement=excursion > seuil_nt,
                valides=valides, rms_ideal=rms(e_ideal), rms_comptage=rms(e_comptage),
                rms_total=rms(e_total))


def analyser(nom, b_nt, fs, rng, *, frequence_hz=0., amplitude_nt=0., phase_rad=0.,
             bruit_comptage=True, fenetres_s=None, N_nv=1, fenetre_s=None, tirs=None):
    """Enchaîne simulation, deux estimations indépendantes et évaluation."""
    if tirs is None:
        tirs = calendrier(nom, fenetre_s=fenetre_s)
    calibration = calibration_optique(tirs, N_nv)
    acquisition = simuler(b_nt, fs, tirs, calibration, rng, reference_nt=b_ref_nt,
                          frequence_hz=frequence_hz, amplitude_nt=amplitude_nt, phase_rad=phase_rad,
                          bruit_comptage=bruit_comptage, fenetres_s=fenetres_s)
    ideal = estimer(acquisition["mu"], tirs, calibration)
    mesure = estimer(acquisition["photons"], tirs, calibration)
    evaluation = evaluer(b_nt, fs, acquisition["t"], tirs.fenetre_s, ideal, mesure,
                         reference_nt=b_ref_nt, seuil_nt=tolerance_stabilite_nt)
    dc, _, pente_phase, pente = coefficients_dc(tirs, calibration)
    return dict(**acquisition, **evaluation, ideal=ideal, mesure=mesure, tirs=tirs,
                calibration=calibration, durees=tirs.interrogations_s, departs=tirs.departs_s,
                actif=tirs.actif_s, dc=dc, pente=pente, pente_phase=pente_phase)


def gains_moteur(frequences_hz, tirs, calibration):
    """Gain de phase maximal des tirs et gain de champ de l’estimateur linéarisé."""
    frequences = np.asarray(frequences_hz)[:, None]
    h = reponse_moteur(frequences, tirs.interrogations_s, tirs.departs_s,
                       tirs.retournement_s, calibration.gamma)
    _, _, pente_phase, pente = coefficients_dc(tirs, calibration)
    return np.max(np.abs(h), axis=1), np.abs(h @ (pente_phase * poids_dc(pente))), h


def exporter(nom, colonnes):
    """Écrit les colonnes nommées dans un fichier CSV."""
    dossier.mkdir(parents=True, exist_ok=True)
    np.savetxt(dossier / (nom + ".csv"), np.column_stack(list(colonnes.values())),
               delimiter=",", header=",".join(colonnes), comments="", fmt="%.12g")


def sauvegarder(fig, nom):
    """Enregistre une figure Matplotlib dans le dossier des graphes."""
    dossier.mkdir(parents=True, exist_ok=True)
    fig.savefig(dossier / (nom + ".png"), dpi=170, bbox_inches="tight")


def nombre_nv_requis(fenetre_s, vitesse_m_s, L_m, sigma_cible_nt, *,
                     nom="Ramsey", biais_ideal_nt=0.0, profil_b_nt=None, fs=None):
    """Dimensionnement près de la quadrature pour une cible RMS en nT."""
    if nom not in ("Ramsey", "Relais"):
        raise ValueError("La mesure d’un champ DC exige une pente non nulle (Ramsey ou Relais).")
    if not np.isfinite([fenetre_s, vitesse_m_s, L_m, sigma_cible_nt, biais_ideal_nt]).all():
        raise ValueError("Les paramètres de dimensionnement doivent être finis.")
    if min(fenetre_s, sigma_cible_nt) <= 0 or biais_ideal_nt < 0:
        raise ValueError("Fenêtre et cible strictement positives, biais RMS positif ou nul.")

    # DÉBUT du bloc dépendant de L. Remplacer jusqu’à FIN si la signature est mieux connue.
    # L représente ici la largeur spatiale supposée du signal le long du trajet (m).
    if L_m <= 0 or vitesse_m_s < 0:
        raise ValueError("L doit être positive et la vitesse positive ou nulle.")
    limite_s = L_m / (4 * vitesse_m_s) if vitesse_m_s else np.inf
    fenetre_utile_s = min(fenetre_s, limite_s)
    # FIN du bloc dépendant de L. Le nouveau modèle doit seulement fournir fenetre_utile_s.

    tirs = calendrier(nom, fenetre_s=fenetre_utile_s)
    _, fond, _, pente = coefficients_dc(tirs, calibration_optique(tirs))
    # Sans profil, la variance est évaluée à phase nulle.
    variance_1 = np.array([variance_comptage(fond, pente)])
    biais = np.array([biais_ideal_nt])
    if profil_b_nt is not None:
        if fs is None or not np.isfinite(fs) or fs <= 0 or biais_ideal_nt != 0:
            raise ValueError("Avec un profil, fournir fs en Hz et laisser le biais à zéro pour le calculer.")
        profil = np.asarray(profil_b_nt, dtype=float)
        r = analyser(nom, profil, fs, None, bruit_comptage=False, tirs=tirs)
        valides = np.isfinite(r["ideal"])
        if not np.any(valides):
            raise ValueError("Le profil ne contient aucune fenêtre exploitable.")
        centre = np.interp(r["t"][valides] + fenetre_utile_s / 2,
                           np.arange(len(profil)) / fs, profil - b_ref_nt)
        biais = r["ideal"][valides] - centre
        variance_1 = variance_comptage(r["mu"][valides], pente)
    if np.any(abs(biais) >= sigma_cible_nt):
        raise ValueError("Le biais idéal épuise le budget d’erreur pour tout effectif fini.")
    budget_variance = (sigma_cible_nt - abs(biais)) * (sigma_cible_nt + abs(biais))
    requis = variance_1 / budget_variance
    i = np.argmax(requis)
    return dict(N_nv=max(1, int(np.ceil(requis[i]))), fenetre_utile_s=fenetre_utile_s,
                actif_s=tirs.actif_s, lectures=len(tirs.groupes), sigma_1_nt=np.sqrt(variance_1[i]),
                biais_nt=biais[i])


def duree_ramsey_optimale(fenetre_s):
    """Durée Ramsey qui maximise l’information de comptage dans une fenêtre."""
    assert np.isclose(theta_rad, np.pi / 2)
    surcharge = preparation_s + lecture_s
    repetitions = np.arange(1, int(np.ceil(fenetre_s / surcharge)))
    meilleur_tir = t2_ramsey_s * exposant**(-1 / exposant)
    candidates = np.minimum(meilleur_tir, fenetre_s / repetitions - surcharge)
    n = np.floor(fenetre_s / (candidates + surcharge) + 1e-10)
    information = n * (candidates * visibilite(candidates, None))**2
    return candidates[np.argmax(information)]


def plus_petit_k(k):
    """Coefficient de phase non nul le plus proche de zéro."""
    non_nuls = k[k != 0]
    return non_nuls[np.argmin(np.abs(non_nuls))]


def solutions_cos(champ, k, theta, domaine_nt):
    """Candidats dans le domaine avec le même cosinus pour une durée."""
    bas, haut = domaine_nt
    periode = 2 * np.pi / abs(k)
    bases = np.array([champ, 2 * theta / k - champ])
    decalages = np.arange(np.floor((bas - bases.max()) / periode),
                          np.ceil((haut - bases.min()) / periode) + 1)
    candidats = (bases[:, None] + periode * decalages).ravel()
    dans_domaine = (candidats >= bas - 1e-10) & (candidats <= haut + 1e-10)
    return np.unique(np.clip(candidats[dans_domaine], bas, haut))


def estimer_poisson(photons, tirs, cal, domaine_nt, pas_nt):
    """Maximum de vraisemblance conjoint en nT sur un domaine fixé."""
    mesures = np.asarray(photons)
    if mesures.ndim != 2 or mesures.shape[1] != len(tirs.groupes):
        raise ValueError("Attendu : une ligne par fenêtre et une colonne par tir.")
    bas, haut = domaine_nt
    indices = np.arange(np.ceil(bas / pas_nt), np.floor(haut / pas_nt) + 1)
    k = phase_dc_groupes(tirs, cal)
    k_min = plus_petit_k(k)
    bords = [solutions_cos(b, k_min, cal.theta, domaine_nt) for b in domaine_nt]
    candidats = np.unique(np.concatenate([indices * pas_nt, *bords]))
    candidats = candidats[np.lexsort((candidats, np.abs(candidats)))]
    groupes = np.arange(len(tirs.durees_s))
    appartenance = tirs.groupes[:, None] == groupes
    repetitions = appartenance.sum(axis=0)
    sommes = mesures @ appartenance.astype(float)
    mu = repetitions * cal.lire(candidats[:, None] * k)[1]
    fond = repetitions * cal.lire(0.)[1]
    # Log-vraisemblance relative à B=0, réécrite pour réduire l’annulation numérique.
    variation = mu - fond
    log_rapport = np.log1p(variation / fond)
    penalite = np.sum(variation - fond * log_rapport, axis=1)
    estime = np.empty(len(sommes))
    for debut in range(0, len(sommes), 256):
        fin = debut + 256
        scores = (sommes[debut:fin] - fond) @ log_rapport.T - penalite
        scores_ex_aequo = scores >= scores.max(axis=1, keepdims=True) - 1e-8
        estime[debut:fin] = candidats[np.argmax(scores_ex_aequo, axis=1)]
    return estime


def alias_optiques(champ, tirs, cal, domaine_nt):
    """Énumère les autres champs exactement équivalents à la quadrature."""
    assert np.isclose(cal.theta, np.pi / 2)
    k = phase_dc_groupes(tirs, cal)
    candidats = solutions_cos(champ, plus_petit_k(k), cal.theta, domaine_nt)
    candidats = candidats[np.abs(candidats - champ) > 1e-8]
    equivalent = np.all(
        np.isclose(np.sin(candidats[:, None] * k), np.sin(champ * k), atol=1e-10, rtol=0.),
        axis=1,
    )
    return candidats[equivalent]


def branche(champ, tirs, cal):
    """Indice de la branche de phase pour la lecture la plus sensible."""
    k_max = np.max(np.abs(phase_dc_groupes(tirs, cal)))
    phase_en_branches = (champ * k_max + np.pi / 2) / np.pi
    return np.floor(phase_en_branches + 1e-12)


def evaluer_plage(champs, ideal, mesure, tirs, cal):
    """Erreurs RMS et ambiguïtés de branche sur une grille de champs."""
    erreur = mesure - champs[:, None]
    return dict(
        rms_ideal=rms(ideal - champs),
        rms_mesure=rms(erreur),
        branche=np.mean(branche(mesure, tirs, cal) != branche(champs[:, None], tirs, cal)),
        erreur_50=np.mean(np.abs(erreur) > 50.),
        erreur_sur_champ=np.sqrt(np.mean(erreur**2, axis=1)),
    )


# Ordre de la liste de paramètres du notebook. Un dictionnaire permet de
# changer uniquement les valeurs souhaitées, sans compter les positions.
PARAMETRES = {
    "D_HZ": D_HZ,
    "ZEEMAN_HZ_NT": ZEEMAN_HZ_NT,
    "GAMMA": GAMMA,
    "b_ref_nt": b_ref_nt,
    "cadence_hz": cadence_hz,
    "longueur": longueur,
    "tau_s": tau_s,
    "preparation_s": preparation_s,
    "lecture_s": lecture_s,
    "t2_ramsey_s": t2_ramsey_s,
    "t2_echo_s": t2_echo_s,
    "visibilite_initiale": visibilite_initiale,
    "exposant": exposant,
    "theta_rad": theta_rad,
    "f0_photons": f0_photons,
    "f1_photons": f1_photons,
    "budget_s": budget_s,
    "fractions_relais": fractions_relais,
    "tolerance_stabilite_nt": tolerance_stabilite_nt,
    "avec_comptage": avec_comptage,
    "proportion_imparfaits": None,
}


def _parametres_capteur(parametres):
    """Résout les paramètres sans modifier les réglages des autres appels."""
    if parametres is None:
        return PARAMETRES.copy()
    if isinstance(parametres, Mapping):
        inconnus = parametres.keys() - PARAMETRES.keys()
        if inconnus:
            raise ValueError(f"Paramètres du capteur inconnus : {inconnus}")
        p = {**PARAMETRES, **parametres}
        if "ZEEMAN_HZ_NT" in parametres and "GAMMA" not in parametres:
            p["GAMMA"] = 2 * np.pi * p["ZEEMAN_HZ_NT"]
        return p
    if len(parametres) not in (len(PARAMETRES) - 1, len(PARAMETRES)):
        raise ValueError("Fournir les valeurs dans l’ordre de PARAMETRES, avec ou sans la dernière.")
    return {**PARAMETRES, **dict(zip(PARAMETRES, parametres))}


def estimer_bz(lignes, methode, parametres=None, N_nv=1, *, rng=None,
               reference_vect_nt=None, avec_dates=False):
    """Renvoie le Bz absolu reconstruit en nT, dans l’ordre des lignes et des fenêtres.

    lignes accepte le triplet (lignes, carte, positions_mines) de champ_par_ligne,
    sa liste de lignes seule, ou [une_ligne]. Seules les mesures horodatées
    alimentent le capteur. Le champ B_nT inclut déjà la contribution du sol.
    Chaque mesure fournit t_s (s) et B_nT (Bx, By, Bz en nT, moteur déjà inclus).
    L’axe NV sélectionné est supposé parallèle à +z. L’estimateur linéaire du
    notebook est valable pour de petites phases autour de b_ref_nt, qui doit
    être réglé sur la composante verticale SIGNÉE du champ de référence.

    methode accepte "Ramsey" ou "Relais". parametres accepte un dictionnaire
    partiel ou la liste complète dans l’ordre de PARAMETRES. cadence_hz règle
    la grille de départ des fenêtres. L’interpolation du champ utilise t_s.
    La longueur du champ est donnée par l’entrée. D_HZ fixe l’origine de la
    transition et tolerance_stabilite_nt sert aux diagnostics de evaluer().

    Une fenêtre complète produit une valeur. Une ligne plus courte que budget_s
    en produit zéro. Le résultat concatène les valeurs sans interpoler entre lignes.
    Avec avec_comptage=True, rng peut être une graine ou un générateur NumPy.
    proportion_imparfaits=None sélectionne le modèle aligné. Une fraction
    dans [0, 1[ sélectionne fluorescence_imparfaite. N_nv désigne toujours
    les centres alignés. Si fourni, reference_vect_nt donne (Bx, By, Bz) de
    référence en nT et sa composante z remplace b_ref_nt.
    """
    # Le deuxième élément identifie la carte et distingue le triplet de trois lignes de vol.
    if isinstance(lignes, tuple) and len(lignes) == 3 and hasattr(lignes[1], "B_nT"):
        lignes = lignes[0]
    if methode not in ("Ramsey", "Relais"):
        raise ValueError('methode doit valoir "Ramsey" ou "Relais".')
    p = _parametres_capteur(parametres)
    fs = p["cadence_hz"]
    reference = p["b_ref_nt"]
    if reference_vect_nt is None:
        reference_vect_nt = np.array([0., 0., reference])
    else:
        reference_vect_nt = np.asarray(reference_vect_nt, dtype=float)
        if reference_vect_nt.shape != (3,) or not np.isfinite(reference_vect_nt).all():
            raise ValueError("reference_vect_nt doit contenir trois composantes finies en nT.")
        reference = reference_vect_nt[2]
    proportion = p["proportion_imparfaits"]
    if proportion is not None and not 0 <= proportion < 1:
        raise ValueError("proportion_imparfaits doit appartenir à [0, 1[ ou valoir None.")
    if not np.isfinite([fs, reference, p["GAMMA"], p["theta_rad"]]).all() or fs <= 0:
        raise ValueError("Vérifier la cadence, le champ de référence, GAMMA et theta_rad.")
    tirs = calendrier(methode, fenetre_s=p["budget_s"], tau_s=p["tau_s"],
                      fractions_relais=p["fractions_relais"],
                      preparation_s=p["preparation_s"], lecture_s=p["lecture_s"])
    cal = calibration_optique(tirs, N_nv, f0=p["f0_photons"], f1=p["f1_photons"],
                              theta=p["theta_rad"], gamma=p["GAMMA"],
                              t2_ramsey_s=p["t2_ramsey_s"], t2_echo_s=p["t2_echo_s"],
                              exposant=p["exposant"], visibilite_initiale=p["visibilite_initiale"])
    if p["GAMMA"] == 0 or abs(np.sin(cal.theta)) < 1e-14:
        raise ValueError("Ces réglages donnent une pente de lecture nulle.")
    # Comme dans dates_lectures, les fenêtres démarrent sur la grille du capteur
    # au premier instant disponible après la fin de la fenêtre précédente.
    periode = max(1, int(np.ceil(tirs.fenetre_s * fs - 1e-12))) / fs
    generateur = np.random.default_rng(rng)
    resultat = []
    dates_fin = []
    for ligne in lignes:
        if len(ligne) < 2:
            continue
        temps = np.array([m.t_s for m in ligne], dtype=float)
        temps -= temps[0]
        if not np.isfinite(temps).all() or np.any(np.diff(temps) <= 0):
            raise ValueError("Les dates doivent être finies et croissantes sur chaque ligne.")
        nb = int(np.floor((temps[-1] + 1e-12 - tirs.fenetre_s) / periode)) + 1
        if nb <= 0:
            continue
        fenetres = np.arange(nb) * periode
        if proportion is None:
            bz = np.array([m.B_nT[2] for m in ligne], dtype=float)
            acquisition = simuler(bz, fs, tirs, cal, generateur, reference_nt=reference,
                                  bruit_comptage=p["avec_comptage"], temps_s=temps,
                                  fenetres_s=fenetres)
            residu = estimer(acquisition["photons"], tirs, cal)
        else:
            champ = np.array([m.B_nT for m in ligne], dtype=float)
            acquisition = fluorescence_imparfaite(
                methode, champ, fs, N_nv, proportion, generateur,
                bruit_comptage=p["avec_comptage"], fenetres_s=fenetres, temps_s=temps,
                tirs=tirs, calibration=cal, axes=_axes_nv_xyz, reference_vect_nt=reference_vect_nt,
            )
            # Au point de fonctionnement, toutes les familles ajoutent du fond.
            # La pente verticale des trois familles minoritaires vaut -1/3 par NV.
            hors_axe = int(acquisition["effectifs"][1:].sum())
            _, fond, _, pente = coefficients_dc(tirs, cal)
            facteur_pente = (3 * N_nv - hors_axe) / (3 * N_nv)
            if not facteur_pente:
                raise ValueError("Les contributions NV annulent la sensibilité linéaire en Bz.")
            residu = (acquisition["photons"] - fond * (1 + hors_axe / N_nv)) @ poids_dc(
                pente * facteur_pente
            )
        resultat.extend((reference + residu).tolist())
        if avec_dates:
            # Date effective de fin, issue des fenêtres réellement simulées.
            dates_fin.extend(ligne[0].t_s + acquisition["t"] + tirs.fenetre_s)
    return (np.asarray(dates_fin), resultat) if avec_dates else resultat

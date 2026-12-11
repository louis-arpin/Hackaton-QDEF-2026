"""
externe.py — Variations du champ terrestre dans le TEMPS (d'origine externe : ionosphère, magnétosphère).

Ces variations sont IDENTIQUES partout sur la zone : elles ne dépendent que de l'instant.
Deux composantes :
    - variation diurne : lente oscillation sur 24 h (des dizaines de nT d'amplitude les jours calmes),
      modélisée par une sinusoïde dont l'extremum tombe vers midi (heure locale) ;
    - micropulsations : fluctuations irrégulières de quelques dizaines de secondes à quelques minutes,
      modélisées par un bruit gaussien lissé (même méthode que les variations d'altitude).

Sur le terrain, on les retire avec une STATION DE BASE : un magnétomètre fixe, loin des cibles,
qui enregistre les mêmes variations. On simule aussi cette station : elle lit la MÊME variation
que le drone (même objet VariationExterne), plus son propre petit bruit de mesure.

Simplification : la variation est ajoutée le long de B0 (ce que voit un capteur scalaire).
"""

import numpy as np

from trajectoire import bruit_lisse

SECONDES_PAR_JOUR = 86400.0


class VariationExterne:
    """Une réalisation de la variation externe sur toute la durée du vol, lisible à tout instant."""

    def __init__(self, duree_s, amplitude_diurne_nT=0.0, heure_debut_h=10.0,
                 sigma_pulsations_nT=0.0, tau_pulsations_s=60.0, seed=0):
        """
        duree_s             : durée à couvrir (durée du vol), en s
        amplitude_diurne_nT : demi-amplitude de la variation diurne (ex. 15 → 30 nT crête à crête sur 24 h)
        heure_debut_h       : heure locale au début du vol
        sigma_pulsations_nT : écart-type des micropulsations
        tau_pulsations_s    : « mémoire » des micropulsations (durée typique d'une fluctuation)
        seed                : graine des micropulsations
        """
        self.amplitude_diurne_nT = amplitude_diurne_nT
        self.heure_debut_h = heure_debut_h
        # Grille de temps régulière, tirée UNE fois : drone et station lisent la même courbe
        pas = max(min(tau_pulsations_s / 20.0, 1.0), 0.05)
        self.grille = np.arange(-pas, duree_s + 2 * pas, pas)
        self.pulsations = bruit_lisse(self.grille, sigma_pulsations_nT, tau_pulsations_s,
                                      np.random.default_rng(seed))

    def _diurne(self, t):
        secondes = self.heure_debut_h * 3600.0 + np.asarray(t, dtype=float)
        # minimum vers midi : forme simplifiée de la variation « Sq » des jours calmes
        return -self.amplitude_diurne_nT * np.cos(2 * np.pi * (secondes - 12 * 3600.0) / SECONDES_PAR_JOUR)

    def valeurs(self, t):
        """Variation (nT) aux instants t (s depuis le début du vol). Vaut 0 au début du vol."""
        t = np.asarray(t, dtype=float)
        diurne = self._diurne(t) - self._diurne(0.0)
        pulsations = np.interp(t, self.grille, self.pulsations) - np.interp(0.0, self.grille, self.pulsations)
        return diurne + pulsations


def station_de_base(variation, duree_s, fs_base=1.0, sigma_base_nT=0.01, seed=1):
    """Enregistrement d'une station de base fixe pendant le vol.

    variation     : objet VariationExterne (le même que pour le drone)
    duree_s       : durée à couvrir, en s
    fs_base       : fréquence d'échantillonnage de la station (souvent 1 Hz sur le terrain)
    sigma_base_nT : bruit propre du magnétomètre de la station

    Retour : (t_base, variation mesurée par la station, en nT)
    """
    t_base = np.arange(0.0, duree_s + 1.0 / fs_base, 1.0 / fs_base)
    bruit = sigma_base_nT * np.random.default_rng(seed).normal(size=len(t_base))
    return t_base, variation.valeurs(t_base) + bruit
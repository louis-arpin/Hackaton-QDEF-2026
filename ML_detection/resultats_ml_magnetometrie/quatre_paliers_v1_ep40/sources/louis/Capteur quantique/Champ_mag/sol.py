"""
sol.py — Bruit géologique : le champ créé par les minéraux magnétiques du sol.

Ce n'est PAS un bruit qui change à chaque mesure : c'est une CARTE FIXE du terrain, que le
drone « lit » en passant (même endroit → même valeur).

Méthode (monofractale, inspirée de Nyquist & Boufadel, SERDP MM-1508, 2008) :
    1. on tire des « vagues » aléatoires de toutes les tailles (espace de Fourier) ;
    2. on donne à chaque vague une hauteur qui décroît avec sa taille selon une loi de
       puissance réglée par l'exposant de Hurst H (H petit = carte rugueuse, H grand = lisse) ;
       on supprime les vagues plus grandes que echelle_max (dérive lente, retirée en pratique) ;
    3. prolongement vers le haut : à la hauteur z, chaque vague de nombre d'onde k (cycles/m)
       est multipliée par exp(−2π k z) → les petits détails s'effacent quand on monte ;
    4. on règle l'amplitude : écart-type = sigma_nT à la hauteur de référence h_ref.

Le résultat est une anomalie SCALAIRE (en nT), c'est-à-dire la composante du champ du sol le long
de B0 (ce que voit un capteur scalaire). Simplification : on ignore ses composantes perpendiculaires.

La carte est proportionnelle à sigma_nT : changer sigma revient à multiplier la carte.
"""

import numpy as np


class CarteSol:
    """Carte de bruit géologique, évaluable en tout point (x, y) et à toute hauteur z."""

    def __init__(self, zone, sigma_nT=2.0, h_ref=1.0, hurst=0.3, echelle_max=10.0,
                 pas=0.05, marge=5.0, seed=0):
        """
        zone        : (xmin, xmax, ymin, ymax) en m
        sigma_nT    : écart-type du bruit à la hauteur h_ref, en nT
        h_ref       : hauteur à laquelle sigma_nT s'applique, en m
        hurst       : exposant de Hurst H (mesures publiées : 0,1 à 0,3)
        echelle_max : plus grande taille de variation conservée, en m
        pas         : pas de la grille de calcul, en m
        marge       : la carte déborde de la zone de cette distance (débord, erreurs GPS), en m
        seed        : graine aléatoire
        """
        self.sigma_nT, self.h_ref = float(sigma_nT), float(h_ref)
        xmin, xmax, ymin, ymax = zone
        self.x0, self.y0 = xmin - marge, ymin - marge
        self.pas = pas
        nx = int(np.ceil((xmax - xmin + 2 * marge) / pas)) + 1
        ny = int(np.ceil((ymax - ymin + 2 * marge) / pas)) + 1
        self.forme = (ny, nx)

        kx = np.fft.fftfreq(nx, d=pas)                     # nombres d'onde en cycles/m
        ky = np.fft.fftfreq(ny, d=pas)
        KX, KY = np.meshgrid(kx, ky)
        self.k = np.hypot(KX, KY)

        rng = np.random.default_rng(seed)
        bruit_blanc = np.fft.fft2(rng.normal(size=self.forme))
        filtre = np.zeros_like(self.k)
        garde = self.k >= 1.0 / echelle_max                 # on enlève les très grandes échelles (et k = 0)
        filtre[garde] = self.k[garde] ** (-(hurst + 1.0))   # loi de puissance
        self.spectre = bruit_blanc * filtre

        # Mise à l'échelle : écart-type = 1 à h_ref, puis × sigma_nT au moment de l'évaluation
        self.spectre /= self._carte_brute(self.h_ref).std()
        self._cache = {}

    def _carte_brute(self, z):
        """Carte (non mise à l'échelle) prolongée à la hauteur z."""
        return np.real(np.fft.ifft2(self.spectre * np.exp(-2 * np.pi * self.k * z)))

    def carte(self, z):
        """Carte en nT à la hauteur z (grille complète)."""
        cle = round(float(z), 6)
        if cle not in self._cache:
            self._cache[cle] = self._carte_brute(z)
        return self.sigma_nT * self._cache[cle]

    def _interp_xy(self, grille, x, y):
        """Interpolation bilinéaire de la grille aux points (x, y)."""
        fx = (np.asarray(x) - self.x0) / self.pas
        fy = (np.asarray(y) - self.y0) / self.pas
        ny, nx = self.forme
        if fx.min() < 0 or fy.min() < 0 or fx.max() > nx - 1 or fy.max() > ny - 1:
            raise ValueError("Point hors de la carte du sol : augmenter la marge.")
        i0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
        ax, ay = fx - i0, fy - j0
        return ((1 - ax) * (1 - ay) * grille[j0, i0] + ax * (1 - ay) * grille[j0, i0 + 1]
                + (1 - ax) * ay * grille[j0 + 1, i0] + ax * ay * grille[j0 + 1, i0 + 1])

    def valeurs(self, x, y, z, n_niveaux=5):
        """Bruit du sol (nT) aux points (x, y, z).

        Si la hauteur varie, on calcule la carte à quelques hauteurs entre zmin et zmax,
        puis on interpole linéairement en z.
        """
        x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
        zmin, zmax = z.min(), z.max()
        if np.isclose(zmin, zmax):
            return self._interp_xy(self.carte(zmin), x, y)
        niveaux = np.linspace(zmin, zmax, n_niveaux)
        sur_niveaux = np.array([self._interp_xy(self.carte(h), x, y) for h in niveaux])
        idx = np.clip(np.searchsorted(niveaux, z) - 1, 0, n_niveaux - 2)
        a = (z - niveaux[idx]) / (niveaux[idx + 1] - niveaux[idx])
        n = np.arange(len(z))
        return (1 - a) * sur_niveaux[idx, n] + a * sur_niveaux[idx + 1, n]
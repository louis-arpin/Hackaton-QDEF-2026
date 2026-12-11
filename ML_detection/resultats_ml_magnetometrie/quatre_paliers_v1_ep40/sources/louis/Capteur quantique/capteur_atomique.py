"""Magnétomètre atomique au césium en balayage continu.

Adaptations pour la campagne : fin_fenetre=True enregistre la correction après
la mise à jour PI. Le mode historique utilise la correction au début du pas.
Le photocourant et le contraste sont réglables ; la FFT inverse NumPy conserve
la normalisation de la transformée du code fourni.
"""

import argparse
import cmath
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from random import Random

import numpy as np


GAMMA_HZ_NT = 3.5
CHARGE_E_C = 1.602176634e-19
PHOTOCOURANT_A = 5.05e-6
CONTRASTE = 0.01
TAU_DEFAUT_MS = 4.0
BRUIT_ROSE_FMIN_HZ = 0.01
BRUIT_ROSE_DEFAUT_PT = 1.0


@dataclass(frozen=True)
class Reglages:
    tau_s: float = TAU_DEFAUT_MS / 1000
    reference_nt: float = 50_000.0
    demi_largeur_hz: float = 10.0
    kp_hz_rad: float = 3.0
    ki_hz_rad_s: float = 600.0
    limite_hz: float = 100.0
    grenaille: bool = True
    graine: int = 0
    bruit_rose_pt: float = BRUIT_ROSE_DEFAUT_PT  # Densité d'amplitude à 1 Hz, en pT/√Hz.

    photocourant_a: float = PHOTOCOURANT_A
    contraste: float = CONTRASTE

    def __post_init__(self):
        if not (math.isfinite(self.photocourant_a) and self.photocourant_a > 0
                and 0 < self.contraste <= 1):
            raise ValueError("Le photocourant doit être positif et le contraste dans ]0, 1].")
        positifs = (self.tau_s, self.reference_nt, self.demi_largeur_hz, self.limite_hz)
        if any(not math.isfinite(v) or v <= 0 for v in positifs):
            raise ValueError("Tau, référence, demi-largeur et limite doivent être finis et positifs")
        if any(not math.isfinite(v) or v < 0 for v in (self.kp_hz_rad, self.ki_hz_rad_s)):
            raise ValueError("Les gains PI doivent être finis et positifs ou nuls")
        if self.limite_hz >= GAMMA_HZ_NT * self.reference_nt:
            raise ValueError("La limite de correction doit conserver une RF strictement positive")
        if not math.isfinite(self.bruit_rose_pt) or self.bruit_rose_pt < 0:
            raise ValueError("Le niveau de bruit rose doit être fini et positif ou nul")
        if self.bruit_rose_pt and self.tau_s * BRUIT_ROSE_FMIN_HZ >= 0.5:
            raise ValueError("Le pas temporel doit permettre d'échantillonner le bruit à 0,01 Hz")


def _reponse_atomique(etat, relaxation, desaccord_hz, duree):
    """Renvoie l'état final et la moyenne complexe sur une fenêtre."""
    taux = complex(relaxation, math.tau * desaccord_hz)
    equilibre = relaxation / taux
    z = taux * duree
    decroissance = cmath.exp(-z)
    # Développement de (1 - exp(-z)) / z pour les fenêtres très courtes.
    moyenne_exp = 1 - z / 2 + z*z / 6 if abs(z) < 1e-5 else (1 - decroissance) / z
    ecart = etat - equilibre
    return equilibre + ecart * decroissance, equilibre + ecart * moyenne_exp


def _fft_inverse(spectre):
    """Transformée inverse non normalisée pour une taille puissance de deux."""
    # Même transformée inverse non normalisée que la version récursive fournie.
    # Cela réduit le coût du bruit rose lorsque la campagne contient plusieurs lignes.
    return np.fft.ifft(spectre) * len(spectre)


def _bruit_rose(nombre, reglages, temps_s):
    """Synthétise un bruit de champ en nT et l'évalue aux instants d'acquisition."""
    pas = reglages.tau_s
    indices = range(nombre)
    if temps_s is not None:
        temps = list(map(float, temps_s))
        if (len(temps) != nombre or not all(map(math.isfinite, temps))
                or any(b <= a for a, b in zip(temps, temps[1:]))):
            raise ValueError("Le bruit rose requiert un t_s fini et strictement croissant par mesure")
        indices = [(t - temps[0]) / pas for t in temps]

    # Aligner un bin sur la coupure, même si l'acquisition dure moins de 100 s.
    premier_bin = math.ceil((indices[-1] + 1) * pas * BRUIT_ROSE_FMIN_HZ)
    duree = premier_bin / BRUIT_ROSE_FMIN_HZ
    points = math.ceil(duree / pas)
    taille = 1 << max(2, (points - 1).bit_length())
    dernier_bin_exclu = min(taille // 2, math.ceil(duree / (2 * pas)))
    echelle = taille * pas / duree
    amplitude = reglages.bruit_rose_pt * 1e-3
    rng = Random(f"bruit rose:{reglages.graine}")
    spectre = [0j] * taille
    # Pour une paire ±f, S(f)*df = amplitude²/k, avec f = k*df.
    # Les deux composantes gaussiennes ont chacune le quart de cette variance.
    for k in range(premier_bin, dernier_bin_exclu):
        sigma = amplitude / (2 * math.sqrt(k))
        spectre[k] = complex(rng.gauss(0, sigma), rng.gauss(0, sigma))
        spectre[-k] = spectre[k].conjugate()
    bruit = _fft_inverse(spectre)
    valeurs = []
    for indice in indices:
        indice *= echelle
        gauche = math.floor(indice)
        fraction = indice - gauche
        droite = min(gauche + 1, taille - 1)
        valeurs.append(bruit[gauche].real * (1 - fraction) + bruit[droite].real * fraction)
    return valeurs


def simuler(normes_nt, reglages=Reglages(), *, temps_s=None, fin_fenetre=False):
    """Mesure une séquence de normes dans son ordre d'acquisition."""
    r = reglages
    rng = Random(r.graine)
    relaxation = math.tau * r.demi_largeur_hz
    amplitude = r.photocourant_a * r.contraste
    sigma = math.sqrt(2 * CHARGE_E_C * r.photocourant_a / r.tau_s)
    etat = 1 + 0j  # Capteur initialement verrouillé sur le champ de référence.
    correction = integrale = 0.0
    mesures = []
    for pixel, norme in enumerate(normes_nt, start=1):
        try:
            valeur = float(norme)
        except (ValueError, TypeError):
            raise ValueError(f"Pixel {pixel} : B_nT doit être numérique") from None
        if not math.isfinite(valeur) or valeur < 0:
            raise ValueError(f"Pixel {pixel} : B_nT doit être une norme finie et positive ou nulle")
        if not fin_fenetre:
            mesures.append(r.reference_nt + correction / GAMMA_HZ_NT)
        desaccord = correction + GAMMA_HZ_NT * (r.reference_nt - valeur)
        etat, moyenne = _reponse_atomique(etat, relaxation, desaccord, r.tau_s)
        x, y = amplitude * moyenne.real, amplitude * moyenne.imag
        if r.grenaille:
            x += rng.gauss(0, sigma)
            y += rng.gauss(0, sigma)
        phase = math.atan2(y, x)
        proportionnel = r.kp_hz_rad * phase
        increment = r.ki_hz_rad_s * phase * r.tau_s
        candidate = proportionnel + integrale + increment
        # Intégration conditionnelle si la commande sature.
        if not (candidate > r.limite_hz and increment > 0
                or candidate < -r.limite_hz and increment < 0):
            integrale += increment
        correction = max(-r.limite_hz, min(r.limite_hz, candidate))
        if fin_fenetre:
            # Sortie après la mise à jour PI : première estimation disponible à t0 + tau.
            mesures.append(r.reference_nt + correction / GAMMA_HZ_NT)
    if not mesures:
        raise ValueError("La carte doit contenir au moins un pixel")
    if r.bruit_rose_pt:
        mesures = [b + bruit for b, bruit in zip(mesures, _bruit_rose(len(mesures), r, temps_s))]
    return mesures


def _ordre_acquisition(colonnes, pixels):
    if "x" not in colonnes and "y" not in colonnes:
        return list(range(len(pixels)))
    if not {"x", "y"}.issubset(colonnes):
        raise ValueError("Une carte 2D doit contenir les deux colonnes x et y")
    ix, iy = colonnes.index("x"), colonnes.index("y")
    lignes = {}
    positions = set()
    for i, pixel in enumerate(pixels):
        x, y = float(pixel[ix]), float(pixel[iy])
        if not math.isfinite(x) or not math.isfinite(y) or (x, y) in positions:
            raise ValueError("Les coordonnées x,y doivent être finies et uniques")
        positions.add((x, y))
        lignes.setdefault(y, []).append((x, i))
    return [
        i
        for numero, y in enumerate(sorted(lignes))
        for _, i in sorted(lignes[y], reverse=bool(numero % 2))
    ]


def simuler_csv(entree, sortie, reglages=Reglages()):
    """Balaye la carte et écrit les mesures dans l'ordre des lignes d'entrée."""
    entree, sortie = Path(entree), Path(sortie)
    if entree.resolve() == sortie.resolve() or (sortie.exists() and entree.samefile(sortie)):
        raise ValueError("Utiliser un autre fichier pour la sortie")
    with entree.open(newline="", encoding="utf-8-sig") as fichier:
        lecteur = csv.reader(fichier)
        colonnes = next(lecteur, [])
        if colonnes.count("B_nT") != 1:
            raise ValueError("Le CSV doit contenir une colonne B_nT avec la norme déjà calculée")
        pixels = [ligne for ligne in lecteur if ligne]
    if any(len(pixel) != len(colonnes) for pixel in pixels):
        raise ValueError("Chaque ligne doit avoir le même nombre de colonnes que l'en-tête")
    indice = colonnes.index("B_nT")
    ordre = _ordre_acquisition(colonnes, pixels)
    temps = None
    if reglages.bruit_rose_pt and "t_s" in colonnes:
        indice_t = colonnes.index("t_s")
        temps = (pixels[i][indice_t] for i in ordre)
    mesures = simuler((pixels[i][indice] for i in ordre), reglages, temps_s=temps)
    for i, mesure in zip(ordre, mesures):
        pixels[i][indice] = mesure
    with sortie.open("w", newline="", encoding="utf-8") as fichier:
        auteur = csv.writer(fichier)
        auteur.writerow(colonnes)
        auteur.writerows(pixels)


def ajouter_options_capteur(parser):
    parser.add_argument("--tau-ms", type=float, default=TAU_DEFAUT_MS,
                        help=f"Intégration par pixel (défaut : {TAU_DEFAUT_MS:g} ms)")
    parser.add_argument("--reference-nt", type=float, default=50_000.0)
    parser.add_argument("--demi-largeur-hz", type=float, default=10.0)
    parser.add_argument("--kp", type=float, default=3.0, help="Gain proportionnel en Hz/rad")
    parser.add_argument("--ki", type=float, default=600.0, help="Gain intégral en Hz/(rad·s)")
    parser.add_argument("--limite-hz", type=float, default=100.0, help="Correction RF maximale")


def reglages_cli(args, *, grenaille=True, graine=0, bruit_rose_pt=BRUIT_ROSE_DEFAUT_PT):
    return Reglages(
        tau_s=args.tau_ms / 1000, reference_nt=args.reference_nt,
        demi_largeur_hz=args.demi_largeur_hz, kp_hz_rad=args.kp,
        ki_hz_rad_s=args.ki, limite_hz=args.limite_hz, grenaille=grenaille,
        graine=graine, bruit_rose_pt=bruit_rose_pt,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entree", required=True, help="Carte CSV contenant B_nT")
    parser.add_argument("--sortie", required=True, help="Carte CSV mesurée")
    ajouter_options_capteur(parser)
    parser.add_argument("--sans-grenaille", action="store_true")
    parser.add_argument("--sans-bruit", action="store_true", help="Désactive la grenaille et le bruit rose")
    parser.add_argument("--graine", type=int, default=0)
    parser.add_argument("--bruit-rose-pt", type=float, default=BRUIT_ROSE_DEFAUT_PT,
                        help="Bruit 1/f en pT/√Hz à 1 Hz (défaut : 1, 0 pour désactiver)")
    args = parser.parse_args()
    try:
        reglages = reglages_cli(
            args, grenaille=not (args.sans_grenaille or args.sans_bruit), graine=args.graine,
            bruit_rose_pt=0.0 if args.sans_bruit else args.bruit_rose_pt,
        )
        simuler_csv(args.entree, args.sortie, reglages)
    except (OSError, ValueError, csv.Error) as erreur:
        parser.error(str(erreur))


if __name__ == "__main__":
    main()
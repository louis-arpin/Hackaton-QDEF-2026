"""Budget global, publication et reprise par palier et par instrument."""
import json
import time
from IPython.display import display, Image
import pandas as pd
import physique as ph
import apprentissage as ml
import experience as ex

def ouvrir(ctx,palier):
    dossier=ctx["root"]/palier
    dossier.mkdir(parents=True,exist_ok=True)
    if (dossier/"termine.json").is_file():
        return None
    rang=list(ph.PALIERS).index(palier)
    if rang and not (ctx["root"]/list(ph.PALIERS)[rang-1]/"termine.json").exists():
        print("Palier précédent en attente. Les résultats publiés sont conservés.")
        return None
    debut=time.monotonic()
    reste=ctx["fin"]-debut
    if reste<30:
        print("Budget de session atteint.")
        return None
    # Les paliers terminés ne consomment pas de nouvelle tranche à la reprise.
    fraction=(.17,.32,.84,1.)[rang]
    fin=debut+reste*fraction
    temps=fin-debut
    ctx["borne_"+palier]=fin
    try:
        return ex.preparer(ctx,palier,ph.PALIERS[palier],fin-.32*temps)
    except ml.BudgetAtteint:
        print("Génération suspendue. Les scènes publiées sont réutilisées à la relance.")
        return None

def ajuster(ctx,palier,gp,c):
    dossier=ctx["root"]/palier
    marque=dossier/(ml.CODES[c]+"_evalue.json")
    if marque.exists(): return True
    if gp is None: return False
    fin=ctx["borne_"+palier]
    reste=fin-time.monotonic()
    reserve=min(180.,max(12.,reste*.08))
    disponible=(reste-reserve)*(.50 if c==0 else 1.)
    if disponible<8: return False
    fin_eval=time.monotonic()+disponible
    fin_train=fin_eval-min(240.,max(5.,disponible*.18))
    ok=ex.modele(ctx,palier,gp,c,fin_train,fin_eval)
    if ok: ml.enregistrer_json(marque,dict(instrument=ml.CODES[c]))
    return ok

def tracer(ctx,palier,ok,maximum):
    dossier=ctx["root"]/palier
    marque=dossier/"termine.json"
    if marque.exists():
        sortie=json.loads(marque.read_text())
        print("Résultats conservés · graine",sortie["graine"])
        display(Image(filename=str(dossier/sortie["figure"])))
        return
    if not all(ok): return
    fin=min(ctx["fin"],ctx.get("borne_"+palier,ctx["fin"]),time.monotonic()+240)
    info=ex.illustration(ctx,palier,ok,fin,maximum)
    fichier="carte_secours.png" if info and info.get("secours") else "carte_illustrative.png"
    if info is None or not (dossier/fichier).is_file(): raise RuntimeError("Figure non publiée.")
    ml.enregistrer_json(marque,dict(graine=info["graine"],figure=fichier))

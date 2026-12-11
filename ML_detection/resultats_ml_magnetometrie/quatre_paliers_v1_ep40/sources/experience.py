"""Exécution des deux paliers, mesures gelées et exports."""
import gc
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import SymLogNorm
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from IPython.display import display

import apprentissage as ml
import metriques as mt
import physique as ph


def partitions(tailles):
    groupes={k:[ph.graine(k,i) for i in range(n)] for k,n in tailles.items()}
    seeds=sum(groupes.values(),[])
    if len(seeds)!=len(set(seeds)): raise AssertionError("Recouvrement des partitions.")
    return groupes


def cpu_disponibles():
    cpu=os.cpu_count() or 2
    if hasattr(os,"sched_getaffinity"):
        cpu=min(cpu,len(os.sched_getaffinity(0)))
    ram=8.
    try:
        import psutil
        ram=psutil.virtual_memory().available/2**30
    except (ImportError,OSError): pass
    try:
        plafond=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if plafond.isdigit():
            courant=int(Path("/sys/fs/cgroup/memory.current").read_text())
            ram=min(ram,(int(plafond)-courant)/2**30)
    except (OSError,ValueError): pass
    return max(1,min(10,cpu-1,int((ram-1.)/2.5)))


def stopper(proc):
    if proc.poll() is not None: return
    if os.name=="posix":
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: return
    elif os.name=="nt":
        subprocess.run(["taskkill","/T","/F","/PID",str(proc.pid)],capture_output=True)
    else:
        proc.terminate()
    try: proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name=="posix":
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        else: proc.kill()
        proc.wait(timeout=3)


def assurer(root,seeds,workers,fin,nom,visible=True):
    """Le parent peut arrêter tout le groupe CPU à l'échéance, y compris pendant un vol."""
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    n=len(seeds)
    manquantes=[s for s in seeds if not ph.chemin(root,s).is_file()]
    if not manquantes:
        if visible: print(f"{nom} · {n}/{n} terrains disponibles.")
        return
    ml.verifier_temps(fin)
    journal=root/"generation.log"
    deja=n-len(manquantes)
    with tqdm(total=n,initial=deja,desc=nom,unit="terrain",disable=not visible) as barre:
        while manquantes:
            with NamedTemporaryFile(mode="w",encoding="utf8",suffix=".json",dir=root,delete=False) as f:
                requete=Path(f.name)
                json.dump(dict(seeds=manquantes,workers=workers),f)
            proc=None
            try:
                with journal.open("w") as log:
                    proc=subprocess.Popen([sys.executable,str(Path(ph.__file__).with_name("generer.py")),
                        str(root),str(requete)],stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name=="posix")
                    while proc.poll() is None:
                        ml.verifier_temps(fin)
                        acquis=n-sum(not ph.chemin(root,s).is_file() for s in manquantes)
                        barre.update(max(0,acquis-barre.n))
                        time.sleep(.4)
                    rc=proc.returncode
            finally:
                if proc is not None: stopper(proc)
                requete.unlink(missing_ok=True)
            manquantes=[s for s in manquantes if not ph.chemin(root,s).is_file()]
            if rc:
                detail=journal.read_text(errors="replace")[-5000:]
                memoire=any(s in detail for s in ("TerminatedWorkerError","MemoryError","SIGKILL",
                                                    "BrokenProcessPool","Unable to allocate"))
                if workers>1 and memoire:
                    workers=max(1,workers//2)
                    print(f"Reprise avec {workers} processus CPU.")
                else:
                    raise RuntimeError(f"Échec de génération (code {rc}).\n{detail}")
            elif manquantes:
                raise RuntimeError("Le générateur s'est terminé avant la publication des cartes.")
        barre.update(max(0,n-barre.n))


def verifier_jeux(root,gp):
    rows=[]
    for groupe,seeds in gp.items():
        vides=0
        n_mines=n_debris=0
        for seed in tqdm(seeds,desc="Contrôle · "+groupe,unit="terrain",leave=False):
            with np.load(ph.chemin(root,seed),allow_pickle=False) as z:
                m=json.loads(str(z["meta"]))
                param=m["champ"]
                if m["seed"]!=seed or param["v"]!=3 or param["zone"]!=[0.,6.,0.,6.]:
                    raise AssertionError("Mauvaise scène dans le cache.")
                if z["cartes"].shape!=(2,121,121) or z["masque"].shape!=(121,121):
                    raise AssertionError("Grille inattendue.")
                a,b=len(z["mines"]),len(z["debris"])
                if a!=param["n_m16"]+param["n_grosses"] or b!=param["n_debris"]:
                    raise AssertionError("Annotations incompatibles avec le manifeste.")
                n_mines+=a; n_debris+=b;vides+=(a==0)
        rows.append(dict(partition=groupe,terrains=len(seeds),sans_mine=vides,mines=n_mines,debris=n_debris))
    return pd.DataFrame(rows)


def preparer(ctx,palier,tailles,fin):
    dossier=ctx["root"]/palier
    dossier.mkdir(parents=True,exist_ok=True)
    gp=partitions(tailles)
    ml.enregistrer_json(dossier/"partitions.json",gp)
    assurer(ctx["root"],sum(gp.values(),[]),ctx["workers"],fin,"Génération · "+palier)
    bilan=verifier_jeux(ctx["root"],gp)
    bilan.to_csv(dossier/"effectifs.csv",index=False)
    display(bilan)
    return gp


def sauvegarder_npz(path,**champs):
    def ecrire(temp):
        with temp.open("wb") as f: np.savez_compressed(f,**champs)
    ml.publier(path,ecrire)


def rapport(root,palier,gp,c,net,ck,device,fin):
    dossier=root/palier
    code=ml.CODES[c]
    batch=ml.taille_lot(device)
    cal=ml.Cartes(root,gp["calibration"],c,ck["norme"],"Calibration des seuils",fin)
    scores=ml.predire(net,cal,device,batch,"Scores de calibration",fin)
    oc=mt.evenements(scores,cal.refs)
    courbes=[mt.courbe_objets(oc,j) for j in range(2)]
    seuils=[mt.seuil_calibre(j,courbes[j]) for j in range(2)]
    decisions=[]
    for j,cr in enumerate(courbes):
        k=int(np.flatnonzero(cr["seuil"]==seuils[j])[0])
        decisions.append(dict(classe=mt.CLASSES[j],seuil=seuils[j],rappel_cal=float(cr["rappel"][k]),
                              fa_par_terrain_cal=float(cr["fa"][k]),objets_cal=cr["n"]))
    ml.enregistrer_json(dossier/(code+"_seuils.json"),dict(epoque=ck["epoque"],normalisation=ck["norme"],
                        tolerance_m=mt.RAYON,nms_m=mt.NMS,seuils=decisions))
    display(pd.DataFrame(decisions).round(4))
    atteint=decisions[0]["rappel_cal"] >= mt.RAPPEL_VISE-1e-12
    print("Cible de rappel des mines atteinte en calibration." if atteint else
          f"Cible de 95 % inaccessible parmi les pics de calibration. Maximum obtenu : {decisions[0]['rappel_cal']:.1%}.")
    # Diagnostics sur la calibration, après choix définitif des seuils.
    lignes=[]
    hasard_vp=0
    ordre=np.random.default_rng(127).permutation(len(oc))
    for i,(seed,ev) in enumerate(zip(cal.seeds,oc)):
        mine=ev[0]
        garde=mine["val"]>=seuils[0]
        autres=cal.refs[ordre[(int(np.flatnonzero(ordre==i)[0])+1)%len(ordre)]][0]
        app,_=mt.apparier(mine["xy"][garde],autres)
        hasard_vp+=int((app>=0).sum())
        with np.load(ph.chemin(root,seed)) as scene:
            meta=json.loads(str(scene["meta"]))
        for j,typ in enumerate(meta["types_mines"]):
            trouve=np.any(mine["idx"][garde]==j)
            possible=np.any(mine["idx"]==j)
            lignes.append((seed,typ,meta["champ"]["h"],meta["champ"]["sigma_sol_nT"],
                           "retrouvée" if trouve else ("sous le seuil" if possible else "aucun pic attribué")))
    diag=pd.DataFrame(lignes,columns=["graine","type","hauteur_m","sol_nT","issue"])
    diag.to_csv(dossier/(code+"_diagnostic_calibration.csv"),index=False)
    print("Calibration · rappel après permutation des terrains :",round(hasard_vp/max(1,len(lignes)),3))
    if len(diag): display(pd.crosstab(diag["type"],diag["issue"]))
    del cal,scores,oc
    test=ml.Cartes(root,gp["test"],c,ck["norme"],"Lecture du test",fin)
    scores=ml.predire(net,test,device,batch,"Inférence sur le test",fin)
    sauvegarder_npz(dossier/(code+"_scores_test.npz"),scores=scores,
                    graines=np.asarray(test.seeds,dtype=np.uint64),classes=np.asarray(mt.CLASSES))
    objets=mt.evenements(scores,test.refs)
    courbes_out={}
    resume=[];detections=[];par_terrain=[]
    for j in tqdm(range(2),desc="Évaluation par classe",leave=False):
        cr=mt.courbe_objets(objets,j)
        fpr,tpr,auc=mt.roc_pixels(scores,test.refs,j)
        cl=mt.CLASSES[j]
        courbes_out.update({cl+"_fpr":fpr,cl+"_tpr":tpr,cl+"_fa":cr["fa"],cl+"_rappel":cr["rappel"],
                            cl+"_seuils":cr["seuil"]})
        erreurs=[]
        vp=fp=fn=0
        for seed,o in zip(test.seeds,objets):
            p=o[j]
            keep=p["val"]>=seuils[j]
            bons=(p["idx"]>=0)&keep
            ntp=int(bons.sum()); nfp=int(keep.sum())-ntp; nfn=p["n"]-ntp
            vp+=ntp;fp+=nfp;fn+=nfn;erreurs.extend(p["dist"][bons].tolist())
            par_terrain.append((seed,cl,ntp,nfp,nfn))
            for i in np.flatnonzero(keep):
                detections.append((seed,cl,float(p["xy"][i,0]),float(p["xy"][i,1]),
                                   float(p["val"][i]),int(p["idx"][i]),p["dist"][i]))
        resume.append(dict(modele=ml.NOMS[c],classe=cl,terrains=len(test.seeds),VP=vp,FP=fp,FN=fn,
                 rappel=vp/max(1,vp+fn),precision=vp/max(1,vp+fp),fa_terrain=fp/len(test.seeds),
                 erreur_mediane_cm=100*np.median(erreurs) if erreurs else np.nan,
                 AUC_ROC=auc,AP_objets=cr["AP"],seuil=seuils[j]))
    pd.DataFrame(detections,columns=["graine","classe","x_m","y_m","score","annotation","erreur_m"]).to_csv(
        dossier/(code+"_predictions.csv"),index=False)
    pd.DataFrame(par_terrain,columns=["graine","classe","VP","FP","FN"]).to_csv(
        dossier/(code+"_par_terrain.csv"),index=False)
    sauvegarder_npz(dossier/(code+"_courbes.npz"),**courbes_out)
    tab=pd.DataFrame(resume)
    ml.publier(dossier/(code+"_resultats.csv"),lambda p:tab.to_csv(p,index=False))
    display(tab.round(4))
    return tab


def modele(ctx,palier,gp,c,fin_train,fin_eval):
    if gp is None:
        print(f"{palier} · données incomplètes.");return False
    dossier=ctx["root"]/palier
    try:
        net,ck=ml.entrainer(ctx["root"],gp,c,dossier,ctx["device"],fin_train,ctx["epochs"])
        rapport(ctx["root"],palier,gp,c,net,ck,ctx["device"],fin_eval)
        return True
    except ml.BudgetAtteint as exc:
        print(f"{palier} · {ml.NOMS[c]} : {exc} Les fichiers complets restent disponibles.")
        return False
    finally:
        gc.collect()
        if ctx["device"].type=="cuda": torch.cuda.empty_cache()


def comparer(ctx,palier,ok):
    if not all(ok):
        print(f"{palier} · comparaison en attente de deux modèles évalués.");return
    dossier=ctx["root"]/palier
    tab=pd.concat([pd.read_csv(dossier/(code+"_resultats.csv")) for code in ml.CODES],ignore_index=True)
    tab.to_csv(dossier/"comparaison.csv",index=False)
    display(tab.round(4))
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.1),constrained_layout=True)
    for ax,cl in zip(axs,("mines","débris")):
        ax.plot([0,1],[0,1],ls=":",color=".6")
        ax.set(title="ROC · "+cl,xlabel="Taux de faux positifs (pixels)",ylabel="Taux de vrais positifs (pixels)",
               xlim=(0,1),ylim=(0,1.01))
    axs[2].set(title="FROC · mines",xlabel="Fausses alertes par terrain",ylabel="Rappel des mines",ylim=(0,1.01))
    for c,code in enumerate(tqdm(ml.CODES,desc="Courbes ROC et FROC",unit="modèle",leave=False)):
        couleur=("#125b8a","#ce651d")[c]
        with np.load(dossier/(code+"_courbes.npz")) as z:
            for j,cl in enumerate(mt.CLASSES):
                row=tab[(tab.modele==ml.NOMS[c])&(tab.classe==cl)].iloc[0]
                axs[j].plot(z[cl+"_fpr"],z[cl+"_tpr"],c=couleur,label=f"{ml.NOMS[c]} · {row.AUC_ROC:.3f}")
                if j==0:
                    axs[2].step(z["mines_fa"],z["mines_rappel"],where="post",c=couleur,label=ml.NOMS[c])
                    axs[2].scatter(row.fa_terrain,row.rappel,color=couleur,edgecolor="white",zorder=4)
    axs[2].axhline(mt.RAPPEL_VISE,ls=":",color=".4",lw=1)
    axs[2].set_xscale("symlog",linthresh=1)
    for ax in axs: ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.savefig(dossier/"ROC_FROC.png",dpi=160);plt.show();plt.close(fig)
    if palier!="petit":
        ordre=list(ph.PALIERS)
        precedent=ph.PALIERS[ordre[ordre.index(palier)-1]]["test"]
        nouveaux=set(partitions(ph.PALIERS[palier])["test"][precedent:])
        extra=[]
        for code in ml.CODES:
            lignes=pd.read_csv(dossier/(code+"_par_terrain.csv"))
            for cl,g in lignes[lignes.graine.isin(nouveaux)].groupby("classe"):
                extra.append(dict(modele=code,classe=cl,terrains=g.graine.nunique(),
                                  rappel=g.VP.sum()/max(1,(g.VP+g.FN).sum()),
                                  fa_terrain=g.FP.mean()))
        nouveau_test=pd.DataFrame(extra)
        nouveau_test.to_csv(dossier/"extension_test.csv",index=False)
        print(f"Test complémentaire sur les {len(nouveaux)} terrains ajoutés à ce palier")
        display(nouveau_test.round(4))
    print("Résultats du palier enregistrés dans",dossier)


def tracer_exemple(root,dossier,seed,evenements,seuils,exclusifs,secours=False):
    with np.load(ph.chemin(root,seed)) as z:
        cartes,mask=z["cartes"],z["masque"]
        mines,debris=z["mines"],z["debris"]
    vmax=max(1.,float(np.quantile(np.abs(cartes[:,mask]),.995)))
    norm=SymLogNorm(linthresh=1.,vmin=-vmax,vmax=vmax)
    fig,axes=plt.subplots(1,2,figsize=(12.5,6),constrained_layout=True)
    chiffres=[]
    for c,ax in enumerate(axes):
        im=ax.imshow(np.ma.masked_where(~mask,cartes[c]),origin="lower",cmap="RdBu_r",
                     norm=norm,extent=(-.025,6.025,-.025,6.025),interpolation="nearest")
        ax.set_facecolor("#ecf0f1")
        ax.scatter(debris[:,0],debris[:,1],s=31,marker="s",c="lightgray",edgecolors="#606060",lw=.75,zorder=4)
        ax.scatter(mines[:,0],mines[:,1],s=64,marker="x",c="#d71920",lw=2,zorder=6)
        nb=[]
        for j in range(2):
            p=evenements[c][j];keep=p["val"]>=seuils[c][j]
            bon=(p["idx"]>=0)
            nb.append(dict(retrouves=int((keep&bon).sum()),fausses_alertes=int((keep&~bon).sum())))
            styles=[(keep&bon,"#159446"),(keep&~bon,"#d71920")] if j==0 else [(keep,"lightgray")]
            for sel,couleur in styles:
                xy=p["xy"][sel]
                if j==1: ax.scatter(*xy.T,s=82,facecolors="none",edgecolors="#606060",lw=2.5,zorder=3)
                ax.scatter(*xy.T,s=85 if j else 122,marker="o",facecolors="none",edgecolors=couleur,
                           lw=1.6,alpha=.95,zorder=3 if j else 5)
        chiffres.append(nb)
        ax.set(title=f"{ml.NOMS[c]} · {nb[0]['retrouves']}/{len(mines)} mines, {nb[0]['fausses_alertes']} fausses alertes",
               xlabel="Est (m)",ylabel="Nord (m)",xlim=(0,6),ylim=(0,6),aspect="equal")
    symboles=[Line2D([],[],ls="",marker=m,color=col,markerfacecolor=face,markeredgewidth=1.5,
                     label=label,markersize=8) for m,col,face,label in
              [("x","#d71920","none","Mine réelle"),("s","#777777","lightgray","Débris réel"),
               ("o","#159446","none","Mine retrouvée"),("o","#d71920","none","Fausse alerte mine"),
               ("o","#b9b9b9","none","Débris prédit")]]
    fig.legend(handles=symboles,loc="lower center",bbox_to_anchor=(.5,-.055),ncol=5,fontsize=9)
    titre="Comparaison de secours · critères non établis" if secours else "Première scène répondant aux critères"
    fig.suptitle(f"{titre} · graine {seed}")
    fig.colorbar(im,ax=axes,label="Module compensé moins le fond (nT)",shrink=.75)
    fichier="carte_secours.png" if secours else "carte_illustrative.png"
    ml.publier(dossier/fichier,lambda p:fig.savefig(p,format="png",dpi=170,bbox_inches="tight"))
    plt.show();plt.close(fig)
    return dict(graine=seed,secours=secours,n_mines=len(mines),n_debris=len(debris),mines_propres_hybride=exclusifs,
                comptages=chiffres)


@torch.inference_mode()
def illustration(ctx,palier,ok,fin,maximum=96):
    if not all(ok):
        print("Recherche en attente des deux modèles.");return
    root=ctx["root"]; dossier=root/palier; device=ctx["device"]
    modeles=[];normes=[];seuils=[]
    for code in ml.CODES:
        net,ck=ml.relire(dossier/(code+".pt"),device)
        modeles.append(net.eval());normes.append(ck["norme"])
        seuils.append([r["seuil"] for r in json.loads((dossier/(code+"_seuils.json")).read_text())["seuils"]])
    historique=[]
    raison="plafond de graines atteint"
    try:
        for i in tqdm(range(maximum),desc="Recherche d’une scène illustrative",unit="graine"):
            ml.verifier_temps(fin)
            seed=ph.graine("illustration",i)
            params,_,_=ph.parametres(seed)
            if params["n_debris"]<3: continue
            assurer(root,[seed],1,fin,"Génération d’un exemple",visible=False)
            objets=[]
            for c in range(2):
                champ,mask,ref=ml.charger_npz(root,seed,c)
                x=torch.from_numpy(ml.entree(champ,mask,normes[c]))[None].to(device)
                with ml.ampli(device): logits=modeles[c](x)
                objets.append(mt.evenements(logits.float().sigmoid().cpu().numpy(),[ref])[0])
            trouve,exclusifs=mt.caracteriser_carte(*objets,*seuils,len(ref[1]))
            historique.append(seed)
            if trouve:
                ml.enregistrer_json(dossier/"graine_illustration.json",
                    dict(graine=seed,mines_propres_hybride=exclusifs,graines_simulees=historique))
                print("Première graine satisfaisant les critères :",seed,flush=True)
                info=tracer_exemple(root,dossier,seed,objets,seuils,exclusifs)
                info.update(graines_simulees=historique,indice_de_recherche=i)
                ml.enregistrer_json(dossier/"graine_illustration.json",info)
                print("Mines manquées par le fluxgate et retrouvées par l’hybride (indices) :",exclusifs)
                return info
    except ml.BudgetAtteint:
        raison="budget de recherche atteint"
    ml.enregistrer_json(dossier/"recherche_sans_resultat.json",dict(raison=raison,graines_simulees=historique))
    print(f"Aucune carte admissible dans cette recherche ({raison}, {len(historique)} cartes évaluées).")
    # Si le temps ou les graines sont épuisés, produire les deux panneaux à partir du test déjà évalué.
    test=json.loads((dossier/"partitions.json").read_text())["test"]
    idx=next((i for i,s in enumerate(test) if ph.parametres(s)[0]["n_debris"]>=3),0)
    seed=test[idx]
    _,_,ref=ml.charger_npz(root,seed,0)
    objets=[]
    for code in ml.CODES:
        with np.load(dossier/(code+"_scores_test.npz")) as z:
            assert int(z["graines"][idx])==seed
            objets.append(mt.evenements(z["scores"][idx:idx+1],[ref])[0])
    info=tracer_exemple(root,dossier,seed,objets,seuils,[],secours=True)
    ml.enregistrer_json(dossier/"graine_secours.json",info)
    print("Carte de secours issue du test :",seed)
    return info

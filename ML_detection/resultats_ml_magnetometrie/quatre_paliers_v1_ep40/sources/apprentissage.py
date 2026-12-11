"""Détection supervisée de centres dans deux classes. Un seul signal physique par modèle."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

import physique as ph
import metriques as mt

GRAINE_RESEAU=17
LARGEUR=16
EPOQUES=40
PATIENCE=9
LR=.0018
DECROISSANCE=.0002
POIDS_MINES=3.
SIGMAS=(.10,.08)
NOMS=("Fluxgate autonome","Hybride fluxgate–césium")
CODES=("fluxgate","hybride")


class BudgetAtteint(RuntimeError):
    pass


def publier(path, ecrire):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        ecrire(tmp)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def enregistrer_json(path,d):
    publier(path,lambda p:p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8"))


def charger_npz(root,seed,c):
    with np.load(ph.chemin(root,seed),allow_pickle=False) as z:
        return z["cartes"][c],z["masque"],(z["mines"],z["debris"])


def ajuster_echelle(root,seeds,c):
    echantillon=[]
    for seed in seeds:
        champ,m,_=charger_npz(root,seed,c)
        echantillon.append(champ[m][::13])
    z=np.concatenate(echantillon)
    centre=float(np.median(z))
    return centre,max(.1,float(np.median(np.abs(z-centre)))*1.4826)


def entree(champ,masque,norme):
    centre,echelle=norme
    m=masque.astype(np.float32)
    signal=(champ-centre)*m
    def moyenne(k):
        return uniform_filter(signal,k,mode="constant")/np.maximum(uniform_filter(m,k,mode="constant"),1e-5)
    proche,inter,large=moyenne(5),moyenne(13),moyenne(25)
    return np.stack([np.arcsinh(signal/echelle),m,np.arcsinh(proche/echelle),
                     np.arcsinh((proche-inter)/echelle),np.arcsinh((inter-large)/echelle)]).astype(np.float32)


def cibles(refs):
    y,x=np.ogrid[:ph.COTE,:ph.COTE]
    heat=np.zeros((2,ph.COTE,ph.COTE),np.float32)
    for c in range(2):
        for px,py in refs[c][:,:2]:
            u,v=int(np.rint(px/ph.PAS)),int(np.rint(py/ph.PAS))
            d2=(x-u)**2+(y-v)**2
            np.maximum(heat[c],np.exp(-d2/(2*(SIGMAS[c]/ph.PAS)**2)),out=heat[c])
    return heat


class Cartes:
    def __init__(self,root,seeds,c,norme,nom,fin=math.inf):
        self.seeds=list(seeds)
        self.refs=[]
        def allouer(canaux):
            forme=(len(seeds),canaux,ph.COTE,ph.COTE)
            if len(seeds)<2048:
                return torch.empty(forme,dtype=torch.float32)
            # Fichier temporaire privé à la préparation de ce modèle, libéré avec le dataset.
            from tempfile import TemporaryFile
            f=TemporaryFile(dir=root)
            self.fichiers.append(f)
            return torch.from_numpy(np.memmap(f,mode="w+",shape=forme,dtype=np.float32))
        self.fichiers=[]
        self.x=allouer(5)
        self.y=allouer(2)
        for i,seed in enumerate(tqdm(seeds,desc=nom,unit="terrain",leave=False)):
            verifier_temps(fin)
            champ,masque,ref=charger_npz(root,seed,c)
            self.x[i]=torch.from_numpy(entree(champ,masque,norme))
            self.y[i]=torch.from_numpy(cibles(ref))
            self.refs.append(ref)


def verifier_temps(fin):
    if time.monotonic()>=fin:
        raise BudgetAtteint("Temps réservé à cette étape épuisé.")


class Residu(nn.Module):
    def __init__(self,entree,sortie):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(entree,sortie,3,padding=1,bias=False),
                    nn.GroupNorm(4,sortie),nn.SiLU(),nn.Conv2d(sortie,sortie,3,padding=1,bias=False),
                    nn.GroupNorm(4,sortie))
        self.raccourci=nn.Identity() if entree==sortie else nn.Conv2d(entree,sortie,1,bias=False)

    def forward(self,x):
        return F.silu(self.conv(x)+self.raccourci(x))


class Localisateur(nn.Module):
    """U-Net résiduel à trois échelles et deux logits de centre par position."""
    def __init__(self):
        super().__init__()
        w=LARGEUR
        self.e0,self.e1,self.e2=Residu(5,w),Residu(w,2*w),Residu(2*w,4*w)
        self.fond=Residu(4*w,4*w)
        self.d1,self.d0=Residu(6*w,2*w),Residu(3*w,w)
        self.tetes=nn.Conv2d(w,2,1)
        nn.init.constant_(self.tetes.bias,-3.)

    def forward(self,x):
        a=self.e0(x)
        b=self.e1(F.max_pool2d(a,2))
        z=self.fond(self.e2(F.max_pool2d(b,2)))
        z=self.d1(torch.cat((b,F.interpolate(z,size=b.shape[-2:],mode="nearest")),1))
        return self.tetes(self.d0(torch.cat((a,F.interpolate(z,size=a.shape[-2:],mode="nearest")),1)))


def perte(logits,y):
    """Centres supervisés, au moins une réponse proche et négatifs difficiles."""
    l=logits.float()
    p=l.sigmoid()
    pos=y.eq(1)
    cout_pos=-(1-p).square()*F.logsigmoid(l)*pos
    cout_neg=-p.square()*F.logsigmoid(-l)*(1-y).pow(4)*(~pos)
    axes=(0,2,3)
    par_classe=(2*cout_pos+cout_neg).sum(axes)/pos.sum(axes).clamp_min(1)
    base = (POIDS_MINES*par_classe[0]+par_classe[1])/(POIDS_MINES+1)
    mines = l[:, 0:1]
    # Maximum sur un disque de trois cellules (15 cm) autour du centre annoté arrondi.
    pad = F.pad(mines,(3,3,3,3),value=-float("inf"))
    h,w = mines.shape[-2:]
    proches = torch.stack([pad[:,:,3+dy:3+dy+h,3+dx:3+dx+w]
                           for dy in range(-3,4) for dx in range(-3,4) if dx*dx+dy*dy<=9])
    centres = pos[:,0:1]
    tolerance = (F.softplus(-proches.amax(0))*centres).sum()/centres.sum().clamp_min(1)
    # Les voisins des mines sont exclus. Les débris restent des négatifs pour la tête mine.
    loin = F.max_pool2d(centres.float(),13,stride=1,padding=6).eq(0)
    difficiles = (F.softplus(mines)*loin).flatten(1).topk(32,dim=1).values.mean()
    return base + .5*tolerance + .25*difficiles


def taille_lot(device):
    if device.type=="cuda":
        libres,_=torch.cuda.mem_get_info()
        return 32 if libres>=7*1024**3 else (16 if libres>=3.5*1024**3 else 4)
    return 16 if device.type=="mps" else 8


def ampli(device):
    return torch.autocast(device_type=device.type,enabled=device.type=="cuda",
                          dtype=torch.bfloat16 if device.type=="cuda" and torch.cuda.is_bf16_supported() else torch.float16)


@torch.inference_mode()
def predire(reseau,data,device,batch,nom,fin=math.inf):
    reseau.eval()
    blocs=[]
    for i in tqdm(range(0,len(data.x),batch),desc=nom,leave=False,unit="lot"):
        verifier_temps(fin)
        with ampli(device):
            logits=reseau(data.x[i:i+batch].to(device))
        blocs.append(torch.sigmoid(logits.float()).cpu().numpy())
    scores=np.concatenate(blocs)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Scores non finis.")
    return scores


def sauvegarder_poids(path,model,norme,rec):
    poids={k:v.detach().cpu() for k,v in model.state_dict().items()}
    publier(path,lambda p:torch.save(dict(poids=poids,norme=norme,**rec),p))


def relire(path,device):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    modele=Localisateur().to(device)
    modele.load_state_dict(checkpoint["poids"])
    return modele,checkpoint


def entrainer(root,graines,c,dossier,device,fin,max_epochs=EPOQUES):
    dossier=Path(dossier)
    path=dossier/(CODES[c]+".pt")
    reprise=dossier/(CODES[c]+"_reprise.pt")
    config=dict(graines_train=graines["train"],graines_selection=graines["selection"],
                graine=GRAINE_RESEAU,epochs=max_epochs,largeur=LARGEUR)
    fini=dossier/(CODES[c]+"_entrainement.json")
    if fini.exists() and path.exists():
        dernier=json.loads(fini.read_text())
        if dernier["config"]==config and dernier["raison"]!="limite de temps":
            print("Poids déjà entraînés et vérifiés :",path)
            return relire(path,device)
    torch.manual_seed(GRAINE_RESEAU)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(GRAINE_RESEAU)
    np.random.seed(GRAINE_RESEAU)
    norme=ajuster_echelle(root,graines["train"],c)
    train=Cartes(root,graines["train"],c,norme,"Préparation de l’entraînement",fin)
    sel=Cartes(root,graines["selection"],c,norme,"Préparation de la sélection",fin)
    model=Localisateur().to(device)
    actif=nn.DataParallel(model) if device.type=="cuda" and torch.cuda.device_count()>1 else model
    batch=taille_lot(device)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=DECROISSANCE)
    fp16=device.type=="cuda" and not torch.cuda.is_bf16_supported()
    try:
        scaler=torch.amp.GradScaler("cuda",enabled=fp16)
    except (AttributeError,TypeError):
        scaler=torch.cuda.amp.GradScaler(enabled=fp16)
    debut,meilleur,attente,historique=0,None,0,[]
    if reprise.exists():
        ck=torch.load(reprise,map_location="cpu",weights_only=True)
        if ck["config"]==config:
            model.load_state_dict(ck["poids"]);opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"])
            debut,meilleur,attente,historique=ck["epoque"],ck["meilleur"],ck["attente"],ck["historique"]
    raison="maximum d’époques"
    try:
        for ep in tqdm(range(debut,max_epochs),initial=debut,total=max_epochs,
                       desc="Apprentissage · "+NOMS[c],unit="époque"):
            verifier_temps(fin)
            actif.train()
            lr=LR*min(1.,(ep+1)/2)*(.12+.88*(1+math.cos(math.pi*ep/max_epochs))*.5)
            for groupe in opt.param_groups: groupe["lr"]=lr
            rng=np.random.default_rng([GRAINE_RESEAU,ep,172])
            ordre=rng.permutation(len(train.x))
            somme=0.
            barre=tqdm(range(0,len(ordre),batch),leave=False,desc=f"Époque {ep+1}",unit="lot")
            for depart in barre:
                verifier_temps(fin)
                ids=ordre[depart:depart+batch]
                x=train.x[ids].to(device);y=train.y[ids].to(device)
                # Miroir est-ouest de toute la carte, annotations comprises.
                if rng.random()<.5: x,y=x.flip([-1]),y.flip([-1])
                opt.zero_grad(set_to_none=True)
                with ampli(device):
                    loss=perte(actif(x),y)
                if not torch.isfinite(loss): raise ArithmeticError("Perte non finie.")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(opt);scaler.update()
                somme+=float(loss.detach())*len(ids)
            preds=predire(actif,sel,device,batch,"Sélection",fin)
            objets=mt.evenements(preds,sel.refs)
            mines,debris=[mt.courbe_objets(objets,k) for k in range(2)]
            def point(cible):
                atteints=np.flatnonzero(mines["rappel"]>=cible)
                if len(atteints): return (1.,-float(mines["fa"][atteints[0]]))
                return (0.,float(mines["rappel"][-1]))
            cle=(*point(.95),*point(.90),float(mines["AP"]),float(debris["AP"]))
            qualite=cle[-2]
            historique.append(dict(epoque=ep+1,perte=somme/len(ordre),score_selection=float(qualite),
                                   AP_mines=mines["AP"],AP_debris=debris["AP"],lr=lr))
            if meilleur is None or cle>tuple(meilleur):
                meilleur,attente=cle,0
                sauvegarder_poids(path,model,norme,dict(epoque=ep+1,config=config))
            else:
                attente+=1
            etat=dict(config=config,poids=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),
                      epoque=ep+1,meilleur=meilleur,attente=attente,historique=historique)
            publier(reprise,lambda p:torch.save(etat,p))
            publier(dossier/(CODES[c]+"_historique.csv"),lambda p:pd.DataFrame(historique).to_csv(p,index=False))
            if attente>=PATIENCE:
                raison="arrêt sur la sélection";break
    except BudgetAtteint:
        if not path.exists(): raise
        raison="limite de temps"
    enregistrer_json(fini,dict(config=config,raison=raison,epochs=len(historique)))
    return relire(path,device)

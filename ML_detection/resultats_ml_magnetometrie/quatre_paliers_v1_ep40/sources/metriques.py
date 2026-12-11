"""Évaluation d'objets et ROC de localisation sur une grille dont le pas est connu."""
import numpy as np
from scipy.ndimage import maximum_filter
from physique import PAS, COTE

CLASSES = ("mines","debris")
RAYON = .25
NMS = .20
RAPPEL_VISE = .95
BINS = 4096


def pics(carte):
    yy,xx=np.nonzero(carte == maximum_filter(carte,size=5,mode="constant",cval=-np.inf))
    valeurs=carte[yy,xx]
    ordre=np.argsort(-valeurs,kind="stable")
    occupes=np.zeros(carte.shape,bool)
    r=int(np.ceil(NMS/PAS))
    indice=np.arange(-r,r+1)
    disque=(indice[:,None]**2 + indice[None,:]**2)*PAS**2 <= NMS**2+1e-12
    gardes=[]
    for k in ordre:
        y,x=yy[k],xx[k]
        if occupes[y,x]:
            continue
        gardes.append(k)
        y0,y1=max(0,y-r),min(carte.shape[0],y+r+1)
        x0,x1=max(0,x-r),min(carte.shape[1],x+r+1)
        occupes[y0:y1,x0:x1] |= disque[y0-y+r:y1-y+r,x0-x+r:x1-x+r]
    g=np.asarray(gardes,int)
    return np.column_stack([xx[g]*PAS,yy[g]*PAS]),valeurs[g].astype(float)


def apparier(xy, ref):
    """Ordre décroissant du score. Un centre annoté peut absorber une seule alerte."""
    attribution=np.full(len(xy),-1,int)
    distances=np.full(len(xy),np.nan)
    if len(ref):
        d2=((xy[:,None,:]-ref[None,:,:2])**2).sum(axis=2)
        utiles=np.flatnonzero(d2.min(axis=1)<=RAYON**2+1e-12)
        for i in utiles:
            j=int(d2[i].argmin())
            if d2[i,j]<=RAYON**2+1e-12:
                attribution[i]=j
                distances[i]=d2[i,j]**.5
                d2[:,j]=np.inf
    return attribution,distances


def evenements(scores, annotations):
    objets=[]
    for cartes,refs in zip(scores,annotations):
        lignes=[]
        for c in range(2):
            xy,val=pics(cartes[c])
            idx,dist=apparier(xy,refs[c])
            lignes.append(dict(xy=xy,val=val,idx=idx,dist=dist,n=len(refs[c])))
        objets.append(lignes)
    return objets


def courbe_objets(objets,c):
    total=sum(o[c]["n"] for o in objets)
    vals=np.concatenate([o[c]["val"] for o in objets])
    vrai=np.concatenate([o[c]["idx"]>=0 for o in objets])
    ordre=np.argsort(-vals,kind='stable')
    vals,vrai=vals[ordre],vrai[ordre]
    fin=np.r_[np.flatnonzero(np.diff(vals)!=0),len(vals)-1] if len(vals) else np.empty(0,int)
    vp=np.r_[0,np.cumsum(vrai)[fin]]
    fp=np.r_[0,np.cumsum(~vrai)[fin]]
    rappel=vp/max(1,total)
    precision=np.divide(vp,vp+fp,out=np.ones_like(rappel),where=(vp+fp)>0)
    seuils=np.r_[1.000001,vals[fin]]
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    return dict(seuil=seuils,VP=vp,FP=fp,rappel=rappel,precision=precision,fa=fp/len(objets),
                n=total,AP=float(np.sum(np.diff(rappel)*envelope[1:])))


def seuil_calibre(c,courbe):
    rappel,precision=courbe["rappel"],courbe["precision"]
    if c==0:
        candidats=np.flatnonzero(rappel>=min(RAPPEL_VISE,rappel.max())-1e-12)
        k=min(candidats,key=lambda i:(courbe["FP"][i],-rappel[i],-courbe["seuil"][i]))
    else:
        f1=2*rappel*precision/np.maximum(rappel+precision,1e-12)
        k=int(np.argmax(f1))
    return float(courbe["seuil"][k])


def disques(refs):
    y,x=np.ogrid[:COTE,:COTE]
    masque=np.zeros((COTE,COTE),bool)
    for px,py in refs[:,:2]:
        masque |= (PAS*x-px)**2+(PAS*y-py)**2<=RAYON**2+1e-12
    return masque


def roc_pixels(scores,annotations,c):
    pos=np.zeros(BINS,np.int64)
    neg=pos.copy()
    for cartes,refs in zip(scores,annotations):
        vrai=disques(refs[c])
        bins=np.minimum((cartes[c]*BINS).astype(np.int32),BINS-1)
        pos+=np.bincount(bins[vrai],minlength=BINS)
        neg+=np.bincount(bins[~vrai],minlength=BINS)
    if pos.sum()==0 or neg.sum()==0:
        return np.array([0.,1.]),np.array([np.nan,np.nan]),float("nan")
    tpr=np.r_[0,np.cumsum(pos[::-1])]/pos.sum()
    fpr=np.r_[0,np.cumsum(neg[::-1])]/neg.sum()
    return fpr,tpr,float(np.sum((tpr[1:]+tpr[:-1])*np.diff(fpr)*.5))


def caracteriser_carte(objets0,objets1,seuils0,seuils1,n_debris):
    reperes=[]
    for objets,seuils in ((objets0,seuils0),(objets1,seuils1)):
        mine=objets[0]
        retenus=mine["idx"][mine["val"]>=seuils[0]]
        reperes.append(set(map(int,retenus[retenus>=0])))
    fg,hybride=reperes
    exclusifs=sorted(hybride-fg)
    return n_debris>=3 and bool(exclusifs) and len(hybride)>len(fg),exclusifs

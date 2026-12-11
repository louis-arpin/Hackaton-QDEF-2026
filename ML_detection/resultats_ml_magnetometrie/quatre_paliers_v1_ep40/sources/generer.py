"""Processus CPU isolé : un fichier atomique par terrain, reprise au même identifiant."""
import json
import os
from pathlib import Path
import sys

if __name__=="__main__":
    for cle in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[cle]="1"
    from joblib import Parallel, delayed, parallel_config
    import physique as ph
    racine=Path(sys.argv[1])
    req=json.loads(Path(sys.argv[2]).read_text())
    restant=[s for s in req["seeds"] if not ph.chemin(racine,s).exists()]
    if restant:
        cal=ph.etalonner()
        with parallel_config(backend="loky",inner_max_num_threads=1):
            Parallel(n_jobs=min(req["workers"],len(restant)),batch_size=1)(
                delayed(ph.produire)(s,racine,cal) for s in restant)

"""TOPSIS sensitivity for the model used in the manuscript (shear-modulus mismatch, same benefit/cost
sense as integrated_ashby_analysis.py). Checks: equal weights, Dirichlet weight draws, matrix G choice."""
import numpy as np, pandas as pd
import os
SRC=os.path.join(os.path.dirname(os.path.abspath(__file__)),'integrated_ashby_analysis.py')
src=open(SRC).read()
data=eval(src[src.index('data = ['):src.index('columns=')].split('=',1)[1].strip())
df=pd.DataFrame(data,columns=["Compound","Type","Structure","B","G","E","nu","Pugh","Hv","AU","Ecoh","Ef","d_Fer","d_Aus"])
GM={"Fer":82.7,"Aus":86.0}   # Lindgren & Gyhlesten Back 2019
BEN=np.array([True,True,True,False])   # Ecoh, Gmis, d, Ef -- as in the manuscript script
W0=[0.25,0.25,0.25,0.25]   # manuscript weights (equal)
WOLD=[0.30,0.25,0.25,0.20]
def topsis(X,w):
    X=X/np.sqrt((X**2).sum(0)); w=np.asarray(w,float); X=X*(w/w.sum())
    best=np.where(BEN,X.max(0),X.min(0)); worst=np.where(BEN,X.min(0),X.max(0))
    dp=np.sqrt(((X-best)**2).sum(1)); dm=np.sqrt(((X-worst)**2).sum(1)); return dm/(dp+dm)
rank=lambda s:(-s).argsort().argsort()+1
def X(mat,gm): return np.c_[df.Ecoh,100*np.abs(df.G-gm)/gm,df["d_"+mat],df.Ef].astype(float)
for mat,name in [("Fer","FERRITE"),("Aus","AUSTENITE")]:
    print("="*70); print(name)
    r0=rank(topsis(X(mat,GM[mat]),W0)); req=rank(topsis(X(mat,GM[mat]),WOLD))
    o=pd.DataFrame({"Compound":df.Compound,"rank_equal":r0,"rank_0.30/0.25/0.25/0.20":req}).sort_values("rank_equal")
    print(o.head(10).to_string(index=False))
    print(f"Spearman(equal, old 0.30/0.25/0.25/0.20) = {pd.Series(r0).corr(pd.Series(req),method='spearman'):.3f}")
    rng=np.random.default_rng(0); N=20000; R=np.array([rank(topsis(X(mat,GM[mat]),w)) for w in rng.dirichlet(np.ones(4),N)])
    s=pd.DataFrame({"Compound":df.Compound,"base":r0,"mean":R.mean(0),"sd":R.std(0),"best":R.min(0),"worst":R.max(0),"P(top5)":(R<=5).mean(0)})
    print("-- 20000 Dirichlet(1,1,1,1) weight draws, top 8 by base rank --")
    print(s.sort_values("base").head(8).to_string(index=False,float_format=lambda x:f"{x:.2f}"))
    alt={"Fer":[74.4,81.0,82.7,91.0],"Aus":[75.6,77.4,86.0,94.6]}[mat]   # Fer: +/-10%, Ledbetter 81; Aus: Hutchinson calibration 75.6, +/-10%
    print("-- matrix G choice (GPa): top 5 --")
    for gm in alt: print(f"  G_m={gm:5.1f}: "+", ".join(df.Compound[np.argsort(rank(topsis(X(mat,gm),W0)))][:5]))

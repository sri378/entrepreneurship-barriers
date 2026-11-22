"""Independent ordinal point-estimate cross-check. No Python result is labelled lavaan."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr,ndtri
from scipy.optimize import minimize_scalar,least_squares
from scipy.stats import ncx2
from numpy.polynomial.legendre import leggauss

out=Path(__file__).resolve().parents[1]/"tables"
root=Path(sys.argv[1])/"entrepreneurial_study"/"outputs"
df=pd.read_csv(out/"responses.csv").query("not excluded")
groups=["COG","REG","NORM","INTENT"]
items=[f"{s}{i+1}" for s,k in zip(groups,[5,5,6,6]) for i in range(k)]
nodes,weights=leggauss(20)
from ordinal_moments import poly
pairs=list(combinations(range(len(items)),2))
R=np.eye(len(items)); V=np.zeros_like(R)
for i,j in pairs:
    R[i,j],influence=poly(df[items[i]],df[items[j]])
    V[i,j]=influence.var()
    R[j,i]=R[i,j]; V[j,i]=V[i,j]
pd.DataFrame(R,index=items,columns=items).to_csv(out/"polychoric.csv")
old=pd.read_csv(root/"tables/cfa_loadings_refined.csv")
results=[]; reliability=[]
for include6 in [False,True]:
    idx=np.array([i for i,x in enumerate(items) if include6 or x!="NORM6"])
    g=np.array([groups.index(items[i].rstrip("0123456789")) for i in idx])
    a,b=np.triu_indices(len(idx),1); m=len(idx)
    def latent(t):
        L=np.eye(4); rows,cols=np.triu_indices(4,1)
        L[rows,cols]=t[m:]; L[cols,rows]=t[m:]; return L
    def residual(t):
        return (t[a]*t[b]*latent(t)[g[a],g[b]]-R[idx[a],idx[b]])/np.sqrt(V[idx[a],idx[b]])
    fit=least_squares(residual,np.r_[np.full(m,.65),np.full(6,.1)],bounds=(-.999,.999))
    assert fit.success
    L=latent(fit.x); FL=L.copy(); ht=np.eye(4)
    for k,s in enumerate(groups):
        inds=idx[g==k]; loading=fit.x[:m][g==k]
        cr=loading.sum()**2/(loading.sum()**2+sum(1-loading**2))
        ave=(loading**2).mean(); FL[k,k]=np.sqrt(ave)
        reliability.append([m,s,cr,ave])
        for i,v in zip(inds,loading):
            results.append([m,items[i],v])
    def within(k):
        S=np.abs(R[np.ix_(idx[g==k],idx[g==k])])
        return S[np.triu_indices(len(S),1)].mean()
    for k,h in combinations(range(4),2):
        ht[k,h]=ht[h,k]=np.abs(R[np.ix_(idx[g==k],idx[g==h])]).mean()/np.sqrt(within(k)*within(h))
    for label,matrix in [("fl",FL),("htmt",ht)]:
        pd.DataFrame(matrix,index=groups,columns=groups).to_csv(out/f"crosscheck_{label}_{m}.csv")
    betas=np.linalg.solve(L[:3,:3],L[:3,3])
    pd.Series(betas,index=groups[:3],name="std_beta").to_csv(out/f"crosscheck_paths_{m}.csv")
res=pd.DataFrame(results,columns=["items","item","ordinal_DWLS_loading"])
res["archived_lavaan_loading"]=np.nan
res.loc[res["items"]==21,"archived_lavaan_loading"]=old.StdLoading.to_numpy()
res.to_csv(out/"crosscheck_loadings.csv",index=False)
rel=pd.DataFrame(reliability,columns=["items","construct","CR_underlying_response","AVE"])
rel.to_csv(out/"crosscheck_reliability.csv",index=False)
f=pd.read_csv(root/"tables/all_model_fit_summary.csv")
f["unscaled_pclose_from_rounded_chisq"]=ncx2.sf(f.chisq,f.df,.05**2*f.df*len(pd.read_csv(out/"responses.csv").query("not excluded"))/np.where(f.Model.str.startswith("MG"),2,1))
f.to_csv(out/"archived_fit_family_audit.csv",index=False)

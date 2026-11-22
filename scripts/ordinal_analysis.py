"""Independent limited-information ordinal DWLS, sandwich SEs and mean/variance adjusted tests.
The primary R implementation is sem_analysis.R. Here complete six-category
items allow explicit threshold and common-loading constraints on the response scale.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.optimize import least_squares,brentq
from scipy.stats import norm,chi2,ncx2
from scipy.optimize._numdiff import approx_derivative
from ordinal_moments import poly

out=Path(__file__).resolve().parents[1]/"tables"
df=pd.read_csv(out/"responses.csv")
constructs=["COG","REG","NORM","INTENT"]
groups=np.repeat(np.arange(4),[5,5,5,6])
items=[f"{s}{i+1}" for s,k in zip(constructs,[5,5,5,6]) for i in range(k)]
m=len(items); upper=np.triu_indices(m,1); fa,fb=np.triu_indices(4,1)
class Moments:
    def __init__(self,d):
        self.n=len(d)
        X=d[items].to_numpy()
        cum=(X[:,:,None]<=np.arange(1,6)).mean(0)
        self.t=norm.ppf(cum)
        assert np.isfinite(self.t).all()
        cs=((X[:,:,None]<=np.arange(1,6))-cum)/norm.pdf(self.t)
        pairs=[poly(X[:,i],X[:,j]) for i,j in zip(*upper)]
        self.obs=np.r_[self.t.ravel(),[p[0] for p in pairs]]
        score=np.column_stack([cs.reshape(self.n,-1),*[p[1] for p in pairs]])
        self.sd=score.std(0)
        self.scaled=(score/self.sd)/np.sqrt(self.n)
def latent(r):
    L=np.eye(4); L[fa,fb]=r; L[fb,fa]=r
    return L
def implied(t,l,r):
    return np.r_[t.ravel(),l[upper[0]]*l[upper[1]]*latent(r)[groups[upper[0]],groups[upper[1]]]]
def theory(fit):
    return fit.x,fit.jac
def fitmodel(A,stage):
    ng=len(A)
    lam=np.full(m,.65); r=np.zeros(6)
    if ng==1 or stage=="configural":
        x=np.concatenate([np.r_[a.t.ravel(),lam,r] for a in A])
        def unpack(v):
            return [(z[:5*m].reshape(m,5),z[5*m:6*m],z[6*m:]) for z in np.split(v,ng)]
    else:
        # Thresholds equal on a common response scale. In group 2 each indicator
        # has a free location and positive SD. First group's response SD is one.
        x=np.r_[A[0].t.ravel(),lam,r,np.zeros(2*m),r,
                lam if stage=="thresholds" else np.zeros(4)]
        def unpack(v):
            t=v[:5*m].reshape(m,5); l=v[5*m:6*m]; r1=v[6*m:6*m+6]
            loc,logs,r2,extra=np.split(v[6*m+6:],[m,2*m,2*m+6])
            scale=np.exp(logs)
            l2=extra if stage=="thresholds" else l*np.exp(extra)[groups]/scale
            return [(t,l,r1),((t-loc[:,None])/scale[:,None],l2,r2)]
    def resid(v):
        return np.concatenate([np.sqrt(a.n-1)*(implied(*s)-a.obs)/a.sd for a,s in zip(A,unpack(v))])
    fit=least_squares(resid,x,ftol=1e-11,xtol=1e-11,gtol=1e-7,max_nfev=100)
    assert fit.success,fit.message
    for _,l,r in unpack(fit.x):
        assert np.min(np.linalg.eigvalsh(latent(r)))>0 and max(abs(l))<1
    return fit,unpack
def adjusted(T,df,U):
    # U is the influence matrix after projection off the fitted model tangent.
    eigen_gram=U@U.T
    tr=np.trace(eigen_gram); tr2=np.sum(eigen_gram**2)
    a=np.sqrt(df/tr2)
    return a*T+df-a*tr
def stats(A,fit):
    n=sum(a.n for a in A); g=len(A)
    Q,R=np.linalg.qr(fit.jac); assert np.linalg.matrix_rank(R)==len(R)
    score=block_diag(*[a.scaled for a in A])
    unexplained=score-(score@Q)@Q.T
    dof=fit.fun.size-fit.x.size
    T=fit.fun@fit.fun; scaled=adjusted(T,dof,unexplained)
    cov=np.linalg.solve(R,(score@Q).T)
    cov=cov@cov.T
    nullscore=block_diag(*[a.scaled[:,5*m:] for a in A])
    base_df=g*len(upper[0])
    base=sum((a.n-1)*np.sum((a.obs[5*m:]/a.sd[5*m:])**2) for a in A)
    bs=adjusted(base,base_df,nullscore)
    lohi=[]
    for q in [.95,.05]:
        lam=0 if ncx2.cdf(scaled,dof,0)<=q else brentq(lambda v:ncx2.cdf(scaled,dof,v)-q,0,1e5)
        lohi.append(np.sqrt(lam*g/(n*dof)))
    row=dict(n=n,df=dof,chisq=T,chisq_scaled=scaled,
        cfi_scaled=1-max(scaled-dof,0)/max(bs-base_df,scaled-dof,0),
        tli_scaled=1-(scaled/dof-1)/(bs/base_df-1),
        rmsea_scaled=np.sqrt(max(scaled/dof-1,0)*g/n),rmsea90low=lohi[0],rmsea90high=lohi[1],
        pclose_scaled=ncx2.sf(scaled,dof,n*dof*.05**2/g))
    return row,cov,unexplained
def group_paths(v,unpack):
    solutions=unpack(v)
    marker=solutions[0][1][[0,5,10,15]]
    sf=np.exp(v[-4:])
    betas=[]; slopes=[]; r2=[]
    for k,(_,l,r) in enumerate(solutions):
        C=latent(r)
        b=np.linalg.solve(C[:3,:3],C[:3,3])
        scale=marker*(sf if k else np.ones(4))
        betas.extend(b); slopes.extend(b*scale[3]/scale[:3]); r2.append(b@C[:3,3])
    return np.r_[slopes,betas,np.array(slopes[:3])-slopes[3:],r2]
fits=[]; paths=[]; contrasts=[]; lrts=[]; legacy_tests=[]; path_lr=[]; archived_scale_paths=[]
for label,d in [("analytic",df[~df.excluded]),("all",df)]:
    A=[Moments(d[d.edu==g]) for g in ["Yes","No"]]
    prior=None
    for stage in ["pooled","configural","thresholds","metric"]:
        M=[Moments(d)] if stage=="pooled" else A
        fit,unpack=fitmodel(M,stage)
        row,cov,U=stats(M,fit)
        row.update(sample=label,model=stage)
        # SRMR for correlations on underlying standardised response variables,
        # retain for cross-check only; original lavaan SRMR also archived.
        row["correlation_residual_rms"]=np.sqrt(np.average([
            np.sum((a.obs[5*m:]-implied(*s)[5*m:])**2)/(m*(m+1)/2)
            for a,s in zip(M,unpack(fit.x))],weights=[a.n for a in M]))
        fits.append(row)
        if stage in ["thresholds","metric"]:
            old,oldU=prior
            delta_df=row["df"]-old["df"]
            K=U@U.T-oldU@oldU.T
            correction=np.sqrt(delta_df/np.sum(K*K))
            diff=correction*(row["chisq"]-old["chisq"])+delta_df-correction*np.trace(K)
            lrts.append([label,stage,delta_df,diff,chi2.sf(diff,delta_df),
                         row["cfi_scaled"]-old["cfi_scaled"],row["rmsea_scaled"]-old["rmsea_scaled"]])
        prior=(row,U)
        if stage=="metric":
            vals=group_paths(fit.x,unpack)
            D=approx_derivative(lambda x:group_paths(x,unpack),fit.x)
            V=D@cov@D.T; se=V.diagonal()**.5
            def original_scale(x):
                v=group_paths(x,unpack)
                marker=unpack(x)[0][1][[0,5,10,15]]
                conversion=marker[:3]/marker[3]/np.sqrt(1-v[15])
                return v[:6]*np.tile(conversion,2)
            def legacy_b(x):
                b=original_scale(x)
                return b[:3]-b[3:]
            b=original_scale(fit.x)
            G0=approx_derivative(original_scale,fit.x)
            err=np.sqrt(np.diag(G0@cov@G0.T))
            for i in range(6):
                archived_scale_paths.append([label,["Yes","No"][i//3],constructs[i%3],
                        b[i],err[i],b[i]-1.96*err[i],b[i]+1.96*err[i],vals[i+6],
                        vals[i+6]-1.96*se[i+6],vals[i+6]+1.96*se[i+6]])
            legacy=legacy_b(fit.x)
            G=approx_derivative(legacy_b,fit.x)
            VL=G@cov@G.T
            for name,k in zip(constructs[:3]+["joint"],[[0],[1],[2],[0,1,2]]):
                w=legacy[k]@np.linalg.solve(VL[np.ix_(k,k)],legacy[k])
                delta=legacy[k[0]] if len(k)==1 else np.nan
                err_delta=np.sqrt(VL[k[0],k[0]]) if len(k)==1 else np.nan
                legacy_tests.append([label,name,w,len(k),chi2.sf(w,len(k)),delta,err_delta,
                                     delta-1.96*err_delta,delta+1.96*err_delta])
                # Group 2 uses free standardised regression slopes as coordinates.
                # For an equal path, derive its slope from group 1 and the
                # relative factor SDs. Back-transform to latent correlations.
                start=fit.x.copy()
                p0=6*m+6+2*m
                cors=np.array([p0+2,p0+4,p0+5])
                start[cors]=vals[9:12]
                keep=np.ones(len(start),dtype=bool); keep[cors[k]]=False
                def expand(reduced):
                    x=start.copy(); x[keep]=reduced
                    solution=unpack(x)
                    C1=latent(solution[0][2]); C2=latent(solution[1][2])
                    b1=np.linalg.solve(C1[:3,:3],C1[:3,3])
                    sf=np.exp(x[-4:])
                    b2=x[cors].copy(); b2[k]=b1[k]*sf[k]/sf[3]
                    x[cors]=C2[:3,:3]@b2
                    return x
                def resid_eq(red):
                    return np.concatenate([np.sqrt(a.n-1)*(implied(*q)-a.obs)/a.sd
                                           for a,q in zip(A,unpack(expand(red)))])
                eq=least_squares(resid_eq,start[keep],ftol=1e-10,xtol=1e-10)
                assert eq.success
                path_lr.append([label,name,len(k),eq.fun@eq.fun,row["chisq"]])
            for i in range(6):
                paths.append([label,["Yes","No"][i//3],constructs[i%3],vals[i],se[i],
                   vals[i]-1.96*se[i],vals[i]+1.96*se[i],2*norm.sf(abs(vals[i]/se[i])),
                   vals[i+6],se[i+6],vals[i+6]-1.96*se[i+6],vals[i+6]+1.96*se[i+6],vals[15+i//3]])
            for i in range(3):
                j=12+i; W=(vals[j]/se[j])**2; p=chi2.sf(W,1)
                contrasts.append([label,constructs[i],vals[j],se[j],vals[j]-1.96*se[j],vals[j]+1.96*se[j],W,1,p,min(1,3*p)])
            b=vals[12:15]; W=b@np.linalg.solve(V[12:15,12:15],b)
            contrasts.append([label,"joint",np.nan,np.nan,np.nan,np.nan,W,3,chi2.sf(W,3),np.nan])
pd.DataFrame(fits).to_csv(out/"independent_scaled_fit.csv",index=False)
pd.DataFrame(paths,columns="sample group barrier b_marker se_b lo_b hi_b p_b beta se_beta lo_beta hi_beta R2".split()).to_csv(out/"independent_group_paths.csv",index=False)
pd.DataFrame(contrasts,columns="sample barrier diff_marker se lower upper Wald df p Bonferroni_p".split()).to_csv(out/"independent_wald.csv",index=False)
pd.DataFrame(lrts,columns="sample step df_diff adjusted_diff p delta_CFI delta_RMSEA".split()).to_csv(out/"independent_invariance_changes.csv",index=False)

pd.DataFrame(legacy_tests,columns="sample barrier Wald df p difference_yes_minus_no se lo95 hi95".split()).to_csv(out/"independent_legacy_wald.csv",index=False)
pd.DataFrame(path_lr,columns="sample barrier df_diff restricted_chisq free_chisq".split()).to_csv(out/"independent_restricted_fits.csv",index=False)
pd.DataFrame(archived_scale_paths,columns="sample group barrier b se lo_b hi_b beta lo_beta hi_beta".split()).to_csv(out/"independent_original_scale_paths.csv",index=False)

import numpy as np
from scipy.special import ndtr,ndtri
from scipy.optimize import minimize_scalar
from numpy.polynomial.legendre import leggauss
nodes,weights=leggauss(20)
def poly(a,b):
    _,ia=np.unique(a,return_inverse=True)
    _,ib=np.unique(b,return_inverse=True)
    tab=np.zeros((ia.max()+1,ib.max()+1)); np.add.at(tab,(ia,ib),1)
    pa=tab.sum(1).cumsum()[:-1]/tab.sum(); pb=tab.sum(0).cumsum()[:-1]/tab.sum()
    ta=ndtri(pa); tb=ndtri(pb)
    def prob(r):
        v=(1+nodes)*r/2
        z=1-v*v
        x,y=ta[:,None,None],tb[None,:,None]
        dens=np.exp(-(x*x-2*x*y*v+y*y)/(2*z))/(2*np.pi*np.sqrt(z))
        F=np.zeros((len(ta)+2,len(tb)+2))
        F[1:-1,1:-1]=pa[:,None]*pb+r/2*(dens@weights)
        F[1:-1,-1]=pa; F[-1,1:-1]=pb; F[-1,-1]=1
        return np.diff(np.diff(F,axis=0),axis=1)
    res=minimize_scalar(lambda r:-np.sum(tab*np.log(prob(r).clip(1e-15))),bounds=(-.97,.97),method="bounded",options={"xatol":1e-10})
    r=res.x; P=prob(r); score=(prob(r+1e-5)-prob(r-1e-5))/(2e-5*P)
    # Empirical threshold influence functions and bivariate likelihood information.
    freq=tab/tab.sum(); empirical_score=score*freq/P
    adj=0
    for cat,t1,t2,p1,S in [(ia,ta,tb,pa,empirical_score),(ib,tb,ta,pb,empirical_score.T)]:
        F=ndtr((t2[None,:]-r*t1[:,None])/np.sqrt(1-r*r))
        cond=np.diff(np.column_stack((np.zeros(len(t1)),F,np.ones(len(t1)))),axis=1)
        adj+=((cat[:,None]<=np.arange(len(t1)))-p1)@((cond*(S[:-1]-S[1:])).sum(1))
    influence=(score[ia,ib]-adj)/(freq*score**2).sum()
    return r,influence-influence.mean()

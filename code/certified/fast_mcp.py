"""Same capped FTPL algorithm with preallocated matrices and batched RNG draws."""
from core import *
import math

def fast_mcp(state,mu,q,p,iters):
    n=state.n;K=state.m;ii,jj=state.ii,state.jj
    star=np.zeros(K);star[state.index[np.arange(n),p]]=1
    muv=mu[ii,jj];inv=1/q
    L=4*n*n*K*max(np.max(np.abs(muv))**2,1e-20)*np.sum(inv)
    eta=math.sqrt(K*(math.log(K)+1)/(4*L*L))
    losses=np.zeros(K);coef=(1-2*star)*inv/2
    # Exponential draws remain in the same order as the per-iteration version.
    noise=state.rng.exponential(size=(iters,K))
    costmat=np.full(mu.shape,np.inf);rows=np.arange(n);best=np.inf;bestdiff=None
    for s in range(1,iters+1):
        cost=(eta/math.sqrt(s))*losses+noise[s-1];costmat[ii,jj]=cost
        _,candidate=linear_sum_assignment(costmat)
        if np.array_equal(candidate,p):
            second=np.inf;alt=None
            for i in range(n):
                old=costmat[i,p[i]];costmat[i,p[i]]=np.inf
                try:
                    _,c=linear_sum_assignment(costmat);val=costmat[rows,c].sum()
                    if val<second:second=val;alt=c
                except ValueError:pass
                costmat[i,p[i]]=old
            if alt is None:raise RuntimeError('No competitor')
            candidate=alt
        diff=star.copy();diff[state.index[rows,candidate]]-=1
        gap=float(diff@muv);var=float(np.abs(diff)@inv);alpha=gap/var
        losses-=alpha*muv+alpha*alpha*coef
        value=gap*gap/(2*var)
        if value<best:best=value;bestdiff=diff
    state.mcp_calls+=1;state.mcp_iters+=iters;state.mcp_last_value=float(best)
    gap=float(bestdiff@muv);var=float(np.abs(bestdiff)@inv)
    return .5*(gap/var)**2*np.abs(bestdiff)*inv*inv

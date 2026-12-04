"""Refine generic MCP candidates by feasible cycle decomposition.

FTPL losses, random draws, and matching-oracle calls remain unchanged.
Record both the returned action's best component and best component among all
visited candidates. The latter costs O(n) per candidate and inherits any valid
additive/multiplicative approximation guarantee of the original MCP value.
"""
from fast_mcp import *

def components(p,candidate):
 n=len(p);inv=np.empty(n,dtype=int);inv[p]=np.arange(n);perm=inv[candidate];seen=np.zeros(n,bool);out=[]
 for i in range(n):
  if seen[i]:continue
  ids=[];j=i
  while not seen[j]:seen[j]=True;ids.append(j);j=int(perm[j])
  if len(ids)>1:out.append(np.array(ids,dtype=int))
 return out

def sharpened_mcp(state,mu,q,p,iters):
 n=state.n;K=state.m;ii,jj=state.ii,state.jj;rows=np.arange(n)
 star=np.zeros(K);star[state.index[rows,p]]=1;muv=mu[ii,jj];inv=1/q
 L=4*n*n*K*max(np.max(np.abs(muv))**2,1e-20)*np.sum(inv);eta=math.sqrt(K*(math.log(K)+1)/(4*L*L))
 losses=np.zeros(K);coef=(1-2*star)*inv/2;noise=state.rng.exponential(size=(iters,K));costmat=np.full(mu.shape,np.inf)
 best=np.inf;bestdiff=None;best_returned_cycle=np.inf;sharp=np.inf;sharp_ids=None;overhead=0.;components_seen=0
 for s in range(1,iters+1):
  cost=(eta/math.sqrt(s))*losses+noise[s-1];costmat[ii,jj]=cost;_,candidate=linear_sum_assignment(costmat)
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
  diff=star.copy();diff[state.index[rows,candidate]]-=1;gap=float(diff@muv);var=float(np.abs(diff)@inv);alpha=gap/var
  losses-=alpha*muv+alpha*alpha*coef;value=gap*gap/(2*var)
  t0=time.process_time();compbest=np.inf
  for ids in components(p,candidate):
   pos=state.index[ids,p[ids]];neg=state.index[ids,candidate[ids]]
   d=float(np.sum(muv[pos])-np.sum(muv[neg]));v=float(inv[pos].sum()+inv[neg].sum());z=d*d/(2*v)
   compbest=min(compbest,z);components_seen+=1
   if z<sharp:
    sharp=z;sharp_ids=(pos.copy(),neg.copy())
  overhead+=time.process_time()-t0
  assert compbest<=value*(1+1e-9)+1e-14
  if value<best:best=value;bestdiff=diff;best_returned_cycle=compbest
 state.mcp_calls+=1;state.mcp_iters+=iters;state.mcp_last_value=float(sharp)
 sharpdiff=np.zeros(K);sharpdiff[sharp_ids[0]]=1;sharpdiff[sharp_ids[1]]=-1
 gap=float(sharpdiff@muv);var=float(np.abs(sharpdiff)@inv)
 return .5*(gap/var)**2*np.abs(sharpdiff)*inv*inv,dict(original_best=best,returned_action_cycle=best_returned_cycle,all_candidates_cycle=sharp,original_best_diff=bestdiff,components_seen=components_seen,sharpening_cpu=overhead)

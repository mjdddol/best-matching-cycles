"""Enumeration-free graph-support certificate via two certified ratio LPs.

Only known-graph nonbacktracking count preprocessing is used. No cycle lists.
Logarithms are rounded upward with Decimal correctly-rounded ln plus one ulp;
LP dual lower witnesses are checked using exact rational arithmetic.
"""
from core import *
from decimal import Decimal,localcontext
from functools import lru_cache

@lru_cache(maxsize=200000)
def log_upper(x):
 x=F(x)
 with localcontext() as ctx:
  ctx.prec=60
  lo=Decimal(x.numerator).ln();hi=Decimal(x.denominator).ln()
  # Correctly-rounded ln has error at most half an ulp, also for exact zero.
  e1=Decimal(1).scaleb(lo.adjusted()-ctx.prec+1)
  e2=Decimal(1).scaleb(hi.adjusted()-ctx.prec+1)
  return F(lo)+F(e1)-F(hi)+F(e2)

def length_penalty(bounds,j,delta=F(1,20)):
 vals=[]
 for kk,v in bounds['upper_by_half_length'].items():
  k=int(kk);u=int(v)
  if u:vals.append(log_upper(F(u*k*(k-1)*(j+1)*(j+2))/delta)/k)
 return max(vals) if vals else F(0)

def ratio_lower(w,u,i,j,n):
 B=np.zeros((n,len(i)));B[i,np.arange(len(i))]+=1;B[j,np.arange(len(i))]-=1
 lp=linprog(np.array([float(x) for x in w]),A_eq=np.vstack((B,np.array([float(x) for x in u]))),b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method='highs')
 if not lp.success:raise RuntimeError(lp.message)
 h=[F(float(x)) for x in lp.eqlin.marginals[:n]]
 r=min((wa-h[a]+h[b])/ua for wa,ua,a,b in zip(w,u,i,j))
 assert all(wa-h[a]+h[b]-r*ua>=0 for wa,ua,a,b in zip(w,u,i,j))
 return r

def certificate(mu,mask,N,bounds,scales=(0,2,4,6,8,10),delta=F(1,20)):
 if np.any(N[mask]<=0):return dict(lower=0.,reason='unobserved')
 n=len(mu);p=matching(mu,mask);rel=mask[:,p].copy();np.fill_diagonal(rel,False);i,j=np.nonzero(rel)
 if len(i)==0:return dict(lower=float('inf'),reason='unique_feasible')
 x=mu[:,p];ct=N[:,p];w=[F(float(x[a,a]))-F(float(x[a,b])) for a,b in zip(i,j)]
 V=[1/F(float(ct[a,a]))+1/F(float(ct[a,b])) for a,b in zip(i,j)]
 W=[1/F(float(ct[a,a]))**2+1/F(float(ct[a,b]))**2 for a,b in zip(i,j)]
 best=F(0);chosen=None;rows=[]
 for scale in scales:
  rho=2**scale;bbar=length_penalty(bounds,scale,delta)
  A=[v+rho*u for v,u in zip(V,W)]
  B=[bbar+(log_upper(1+F(float(ct[a,a]))/rho)+log_upper(1+F(float(ct[a,b]))/rho))/2 for a,b in zip(i,j)]
  rA=ratio_lower(w,A,i,j,n);rB=ratio_lower(w,B,i,j,n)
  score=max(F(0),rA)*max(F(0),rB)/2
  rows.append(dict(scale=scale,ratio_A=float(rA),ratio_B=float(rB),score=float(score)))
  if score>best:best=score;chosen=scale
 return dict(lower=float(best),lower_rational=str(best),scale=chosen,scales=rows,n_arcs=len(i),enumerates_cycles=False,exact_dual_checks=True,log_upper_precision=60)

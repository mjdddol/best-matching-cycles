from pathlib import Path
import sys, json, hashlib, time
if hasattr(sys,'set_int_max_str_digits'):sys.set_int_max_str_digits(0)
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog, minimize
from scipy import sparse, linalg
from scipy.sparse.csgraph import connected_components, floyd_warshall

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXP=HERE.parent
sys.path[:0]=[str(EXP)]
from oracles import enumerate_directed_cycles_on, build_cycle_incidence, solve_cycle_game_vec

def matching(scores,mask):
    rows,p=linear_sum_assignment(np.where(mask,-scores,np.inf))
    assert np.all(mask[rows,p])
    return p

def matchable(mask):
    n=len(mask); p=matching(np.zeros((n,n)),mask)
    rel=mask[:,p].copy(); np.fill_diagonal(rel,False)
    _,lab=connected_components(sparse.csr_matrix(rel),directed=True,connection='strong')
    valid=mask[:,p] & ((lab[:,None]==lab[None,:]) | np.eye(n,dtype=bool))
    out=np.zeros_like(mask); out[:,p]=valid
    return out

def instance(name):
    meta=json.loads((ROOT/'derived_instances/manifest.json').read_text())['instances'][name]
    p=ROOT/'derived_instances'/(name+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['file_sha256']
    d=np.load(p,allow_pickle=False); mu=d['mu'];mask=d['mask']
    return mu,matchable(mask),meta

def cycles_for(mu,mask):
    p=matching(mu,mask); rel=mask[:,p].copy(); np.fill_diagonal(rel,False)
    cycles=enumerate_directed_cycles_on(len(mu),set(zip(*np.nonzero(rel))))
    S,A=build_cycle_incidence(cycles,len(mu))
    return p,cycles,S,A

def cover(mask):
    n=len(mask);covered=np.zeros_like(mask);out=[]
    while np.any(mask&~covered):
        p=matching((mask&~covered).astype(float),mask)
        out.append(p);covered[np.arange(n),p]=True
    return out

def constraints(mask):
    ii,jj=np.nonzero(mask);n=len(mask);m=len(ii)
    B=np.zeros((2*n,m));B[ii,np.arange(m)]=1;B[n+jj,np.arange(m)]=1
    _,r,piv=linalg.qr(B.T,pivoting=True,mode='economic')
    rank=np.linalg.matrix_rank(r); B=B[piv[:rank]]
    return ii,jj,B

def feasible_repair(q,mask):
    ii,jj,B=constraints(mask);v=np.maximum(q[ii,jj],1e-10)
    r=minimize(lambda x:.5*np.sum((x-v)**2),v,jac=lambda x:x-v,
               constraints=[dict(type='eq',fun=lambda x:B@x-1,jac=lambda x:B)],
               bounds=[(1e-10,1)]*len(v),method='SLSQP',
               options={'ftol':1e-13,'maxiter':1000})
    if np.max(np.abs(B@r.x-1))>1e-8: raise RuntimeError(r.message)
    out=np.zeros_like(q);out[ii,jj]=r.x
    return out

def rational_feasible(q,mask,den=10**12):
    import networkx as nx
    q=feasible_repair(q,mask);a=np.floor(q*den).astype(np.int64);a[~mask]=0
    dr=den-a.sum(axis=1);dc=den-a.sum(axis=0)
    assert min(dr)>=0 and min(dc)>=0 and sum(dr)==sum(dc)
    g=nx.DiGraph();n=len(q)
    for i in range(n):
        g.add_node(i,demand=-int(dr[i]));g.add_node(n+i,demand=int(dc[i]))
    for i,j in zip(*np.nonzero(mask)):
        g.add_edge(int(i),int(n+j),capacity=int(sum(dr)),weight=-int((q[i,j]*den-a[i,j])*1000))
    flows=nx.min_cost_flow(g)
    for i,j in zip(*np.nonzero(mask)):a[i,j]+=flows[int(i)][int(n+j)]
    assert np.all(a.sum(0)==den) and np.all(a.sum(1)==den) and np.all(a[mask]>0)
    return a,den

def game_arrays(mu,mask):
    p,cycles,S,A=cycles_for(mu,mask)
    ii,jj,B=constraints(mask[:,p]);cols=ii*len(mu)+jj
    H=A[:,cols].toarray();gaps=np.asarray(S.dot(mu[:,p].ravel()))
    return p,cycles,H,gaps,ii,jj,B

def optimize_game(mu,mask,q0=None,tol=1e-7,max_outer=30):
    p,cycles,H,gaps,ii,jj,B=game_arrays(mu,mask);n=len(mu)
    if len(cycles)==0:raise ValueError('No alternatives')
    if q0 is None:
        cov=cover(mask);q0=np.zeros_like(mu)
        for a in cov:q0[np.arange(n),a]+=1/len(cov)
    q0=feasible_repair(q0,mask);x=q0[:,p][ii,jj]
    def vals(x):return gaps**2/(2*(H@(1/np.maximum(x,1e-14))))
    scale=max(float(vals(x).min()),1e-8)
    active=list(np.argsort(vals(x))[:min(8,len(cycles))]); trace=[]
    for outer in range(max_outer):
        h=H[active];g=gaps[active]**2/(2*scale)
        def cons(z):return g/(h@(1/z[:-1]))-z[-1]
        def jac(z):
            v=h@(1/z[:-1]);return np.column_stack((h*(g/v**2)[:,None]/z[:-1]**2,-np.ones(len(h))))
        beq=np.column_stack((B,np.zeros(len(B))))
        z0=np.r_[x,vals(x).min()/scale]
        r=minimize(lambda z:-z[-1],z0,jac=lambda z:np.r_[np.zeros(len(x)),-1],
                   constraints=[dict(type='eq',fun=lambda z:beq@z-1,jac=lambda z:beq),dict(type='ineq',fun=cons,jac=jac)],
                   bounds=[(1e-10,1)]*len(x)+[(0,None)],method='SLSQP',
                   options={'ftol':1e-11,'maxiter':1000})
        x=r.x[:-1]; vv=vals(x);worst=int(vv.argmin())
        trace.append(dict(outer=outer,active=len(active),lower=float(vv.min()),restricted=float(r.x[-1]*scale),success=bool(r.success),message=r.message))
        violated=np.where(vv < r.x[-1]*scale*(1-tol))[0]
        new=[int(k) for k in violated if int(k) not in active]
        if not new:break
        active+=sorted(new,key=lambda k:vv[k])[:16]
    q=np.zeros_like(mu);q[ii,p[jj]]=x
    return q,trace

def optimize_game_conic(mu,mask):
    import cvxpy as cp
    p,cycles,H,gaps,ii,jj,B=game_arrays(mu,mask)
    x=cp.Variable(len(ii),pos=True);t=cp.Variable()
    cons=[B@x==1,x>=1e-8,x<=1]
    for g,h in zip(gaps,H):
        ids=np.flatnonzero(h)
        cons.append(t<=g*g/(2*len(ids))*cp.harmonic_mean(x[ids]))
    problem=cp.Problem(cp.Maximize(t),cons)
    problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10,max_iter=300)
    q=np.zeros_like(mu);q[ii,p[jj]]=x.value
    return q,dict(status=problem.status,value=float(problem.value),solver='CLARABEL')

def rational_game_certificate(mu,mask,q):
    a,den=rational_feasible(q,mask);qf=a/den
    p,cycles,H,gaps,ii,jj,B=game_arrays(mu,mask)
    x=qf[:,p][ii,jj];V=H@(1/x);phi=gaps**2/(2*V)
    gradients=H*(gaps**2/(2*V**2))[:,None]/x**2
    n=len(mu);k=len(cycles);m=len(x)
    pots=np.zeros((m,2*n));pots[np.arange(m),ii]=-1;pots[np.arange(m),n+jj]=-1
    res=linprog(np.r_[np.zeros(k),np.ones(2*n)],A_ub=sparse.hstack((sparse.csr_matrix(gradients.T),sparse.csr_matrix(pots))),b_ub=np.zeros(m),
                A_eq=sparse.csr_matrix(np.r_[np.ones(k),np.zeros(2*n)][None,:]),b_eq=[1.],bounds=[(0,None)]*k+[(None,None)]*(2*n),method='highs')
    if not res.success:raise RuntimeError(res.message)
    weights=np.maximum(res.x[:k],0)
    exactweights=[F(float(w)) for w in weights];total=sum(exactweights)
    exactweights=[w/total for w in exactweights]
    muf=[[F(float(v)) for v in row] for row in mu[:,p]]
    rates=[[F(int(v),den) for v in row] for row in a[:,p]]
    exact_phi=[];G=[F(0) for _ in range(m)];edgeidx={(int(i),int(j)):e for e,(i,j) in enumerate(zip(ii,jj))}
    for cidx,c in enumerate(cycles):
        ed=[(i,i) for i in c]+[(c[t],c[(t+1)%len(c)]) for t in range(len(c))]
        d=sum(muf[i][i] for i in c)-sum(muf[c[t]][c[(t+1)%len(c)]] for t in range(len(c)))
        if d<=0:raise ValueError('The selected empirical matching is not an exact unique optimum.')
        v=sum(1/rates[i][j] for i,j in ed);ph=d*d/(2*v);exact_phi.append(ph)
        if exactweights[cidx]:
            factor=exactweights[cidx]*d*d/(2*v*v)
            for i,j in ed:G[edgeidx[(i,j)]]+=factor/(rates[i][j]**2)
    colpot=[F(float(v)) for v in res.x[k+n:]]
    rowpot=[max(G[e]-colpot[int(jj[e])] for e in np.flatnonzero(ii==i)) for i in range(n)]
    U=sum(rowpot)+sum(colpot);L=min(exact_phi)
    assert U>=L and L>0
    return dict(lower=float(L),upper=float(U),relative_gap=float((U-L)/L),certified_ratio=float(L/U),
                q_numerators=a.tolist(),q_denominator=den,lambda_rationals=[str(w) for w in exactweights],lp_upper_float=float(res.fun),
                dual_columns=[str(v) for v in colpot],dual_rows=[str(v) for v in rowpot],
                lower_rational=str(L),upper_rational=str(U),exact_arithmetic=True,
                q_repair_max_abs=float(np.max(np.abs(qf-q))),n_cycles=len(cycles),dual_support=int((weights>0).sum()))

def min_gap(mu,mask,p=None):
    n=len(mu);p=matching(mu,mask) if p is None else p
    val=float(mu[np.arange(n),p].sum());best=-np.inf;arg=None
    for i in range(n):
        m=mask.copy();m[i,p[i]]=False
        try:a=matching(mu,m)
        except ValueError:continue
        v=float(mu[np.arange(n),a].sum())
        if v>best:best=v;arg=a
    return val-best,arg

def polynomial_certificate(mu,mask,counts,exact_verify=False):
    n=len(mu);p=matching(mu,mask);relmask=mask[:,p].copy();np.fill_diagonal(relmask,False)
    i,j=np.nonzero(relmask);x=mu[:,p];v=counts[:,p]
    if np.any(counts[mask]<=0):return dict(lower=0.,reason='unobserved')
    if len(i)==0:return dict(lower=float('inf'),reason='unique_feasible')
    w=x[i,i]-x[i,j];u=1/v[i,i]+1/v[i,j]
    B=np.zeros((n,len(i)));B[i,np.arange(len(i))]+=1;B[j,np.arange(len(i))]-=1
    lp=linprog(w,A_eq=np.vstack((B,u)),b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method='highs')
    if not lp.success:raise RuntimeError(lp.message)
    pot=lp.eqlin.marginals[:n];r_lower=float(np.min((w-pot[i]+pot[j])/u))
    g,_=min_gap(mu,mask,p)
    out=dict(lower=max(0.,g)*max(0.,r_lower)/2,gap=g,ratio_lower=r_lower,ratio_estimate=float(lp.fun),n_arcs=len(i))
    if exact_verify:
        xx=[[F(float(z)) for z in row] for row in x]
        vv=[[F(float(z)) for z in row] for row in v]
        ww=[xx[a][a]-xx[a][b] for a,b in zip(i,j)]
        uu=[1/vv[a][a]+1/vv[a][b] for a,b in zip(i,j)]
        h=[F(float(z)) for z in pot]
        rr=max(F(0),min((wa-h[a]+h[b])/ua for wa,ua,a,b in zip(ww,uu,i,j)))
        # Exact shortest closed-walk length. The input empirical optimum must
        # have no negative cycles; strict positivity certifies uniqueness.
        d=[[None]*n for _ in range(n)]
        for z in range(n):d[z][z]=F(0)
        for wa,a,b in zip(ww,i,j):d[a][b]=wa
        for k in range(n):
            for a in range(n):
                if d[a][k] is None:continue
                for b in range(n):
                    if d[k][b] is None:continue
                    z=d[a][k]+d[k][b]
                    if d[a][b] is None or z<d[a][b]:d[a][b]=z
        assert all(d[z][z]>=0 for z in range(n))
        gg=min(wa+d[b][a] for wa,a,b in zip(ww,i,j) if d[b][a] is not None)
        lower=max(F(0),gg)*rr/2
        out.update(lower=float(lower),lower_rational=str(lower),gap_rational=str(gg),ratio_lower_rational=str(rr),exact_arithmetic=True)
    return out

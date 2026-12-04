"""Polynomial tangent strengthening of the cycle-ratio lower certificate."""
from core import *

MULTIPLIERS=[F(1,4),F(1,2),F(3,4),F(1),F(5,4),F(3,2),F(7,4),F(15,8),F(31,16)]

def tangent_certificate(mu,mask,counts,base=None):
    base=polynomial_certificate(mu,mask,counts,exact_verify=True) if base is None else base
    if base.get('lower',0)<=0:return dict(lower=0.,basic_lower=base.get('lower',0),reason='nonpositive_basic')
    rr=F(base['ratio_lower_rational']);p=matching(mu,mask);n=len(mu)
    rel=mask[:,p].copy();np.fill_diagonal(rel,False);ii,jj=np.nonzero(rel)
    x=mu[:,p];N=counts[:,p]
    w=np.array([x[i,i]-x[i,j] for i,j in zip(ii,jj)])
    u=np.array([1/N[i,i]+1/N[i,j] for i,j in zip(ii,jj)])
    candidates=[]
    for c in MULTIPLIERS:
        lam=float(c*rr);cost=lam*w-.5*lam*lam*u
        mat=np.full((n,n),np.inf);np.fill_diagonal(mat,0);mat[ii,jj]=cost
        try:d=floyd_warshall(mat,directed=True)
        except Exception:continue
        candidates.append((float(np.min(cost+d[jj,ii])),c))
    # The returned lower bound is verified exactly; a poor numerical choice
    # only loses tightness. Taking max with the verified basic bound is safe.
    _,c=max(candidates);lam=c*rr
    costs=[lam*(F(float(x[i,i]))-F(float(x[i,j])))-lam*lam*(1/F(float(N[i,i]))+1/F(float(N[i,j])))/2 for i,j in zip(ii,jj)]
    d=[[None]*n for _ in range(n)]
    for i in range(n):d[i][i]=F(0)
    for v,i,j in zip(costs,ii,jj):d[i][j]=v
    for k in range(n):
        for i in range(n):
            if d[i][k] is None:continue
            for j in range(n):
                if d[k][j] is None:continue
                v=d[i][k]+d[k][j]
                if d[i][j] is None or v<d[i][j]:d[i][j]=v
    assert all(d[i][i]>=0 for i in range(n))
    val=min(v+d[j][i] for v,i,j in zip(costs,ii,jj) if d[j][i] is not None)
    lower=max(F(base['lower_rational']),val)
    return dict(lower=float(lower),lower_rational=str(lower),basic_lower=base['lower'],
                lambda_rational=str(lam),multiplier=str(c),exact_arithmetic=True)

def run():
    rows=[]
    for f in sorted((HERE/'results/snapshot_audits').glob('*.json')):
        a=json.loads(f.read_text());z=np.load(HERE/a['source']);start=time.process_time()
        cert=tangent_certificate(z['mu_hat'],z['mask'],z['N'],a['polynomial_certificate'])
        assert cert['lower']<=a['exact_z']*(1+1e-10)
        rows.append(dict(instance=a['instance'],seed=a['seed'],certificate=cert,exact_z=a['exact_z'],
                         ratio=cert['lower']/a['exact_z'],incremental_cpu=time.process_time()-start))
        print(json.dumps({k:rows[-1][k] for k in ['instance','seed','ratio','incremental_cpu']}),flush=True)
        (HERE/'results/tangent_certificates.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':run()

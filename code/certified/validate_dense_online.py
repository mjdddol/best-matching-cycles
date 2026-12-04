"""Independent exact Bellman-Ford verification of dense online ratio witnesses."""
from dense_online import bounds_for,SCOPES
from poly_support import *
from concurrent.futures import ProcessPoolExecutor,as_completed

def verify(path):
 a=json.loads(path.read_text());n=a['n'];d=np.load(path.parent/f'dense{n}_{a["seed"]}_terminal.npz');mu=d['mu_hat'];N=d['N'];p=np.array(a['terminal']['matching'])
 assert np.all(N==a['counts_per_edge']) and np.all(N.sum(0)==a['tau']) and np.all(N.sum(1)==a['tau'])
 assert a['tau']%a['check_period']==0 and a['delta']==.05 and a['enumerated_cycle_classes']==0
 x=[[F(float(z)) for z in row] for row in mu[:,p]];gamma=F(a['terminal']['mean_cycle_lower_rational'])
 edges=[(i,j,x[i][i]-x[i][j]-gamma) for i in range(n) for j in range(n) if i!=j]
 # Super-source zero distances. A feasible potential proves every cycle has
 # nonnegative total adjusted cost, hence gamma <= minimum mean cycle.
 dist=[F(0)]*n;iterations=0
 for it in range(n-1):
  changed=False
  for i,j,w in edges:
   cand=dist[i]+w
   if cand<dist[j]:dist[j]=cand;changed=True
  iterations+=1
  if not changed:break
 assert all(w+dist[i]-dist[j]>=0 for i,j,w in edges)
 count=a['counts_per_edge'];bounds=bounds_for(n);scores=[]
 for j in SCOPES:
  rho=2**j;A=2*(F(1,count)+F(rho,count*count));B=length_penalty(bounds,j)+log_upper(1+F(count,rho))
  scores.append(max(F(0),gamma)**2/(2*A*B))
 exact=max(scores);assert exact==F(a['terminal']['lower_rational'])
 if a['stopped']:assert exact>1
 return a|dict(witness_verifier='Exact Bellman-Ford; no LP reused',potential=[str(z) for z in dist],relaxation_iterations=iterations)

if __name__=='__main__':
 files=sorted((HERE/'results/dense_online').glob('*.json'));assert len(files)==60
 rows=[]
 with ProcessPoolExecutor(max_workers=2) as pool:
  for f in as_completed([pool.submit(verify,p) for p in files]):rows.append(f.result())
 summary=[]
 for n in [20,40,80]:
  aa=[a for a in rows if a['n']==n];assert len(aa)==20 and {a['seed'] for a in aa}==set(range(20))
  summary.append(dict(n=n,records=20,stopped=sum(a['stopped'] for a in aa),errors=sum(a['stopped'] and not a['correct'] for a in aa),mean_rounds=float(np.mean([a['tau'] for a in aa])),sem_rounds=float(np.std([a['tau'] for a in aa],ddof=1)/np.sqrt(20)),mean_cpu_with_preprocessing=float(np.mean([a['cpu']+a['count_precomputation_cpu'] for a in aa])),old_SN_excluded_on_entire_prefix=sum(a['old_SN_cannot_have_stopped_on_prefix'] for a in aa)))
 out=dict(status='pass',records=len(rows),exact_potential_checks=60,summary=summary,rows=rows,scope='Unpruned complete graphs with fixed diagonal/off-diagonal means, uniform covering allocation and a sufficient global certificate. No claim of efficient dense optimal allocation or asymptotic optimality.')
 (HERE/'results/dense_online_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))

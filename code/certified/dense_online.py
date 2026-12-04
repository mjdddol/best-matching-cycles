"""Unpruned K_{n,n} online certificate benchmark (n in {20, 40, 80}, seeds 0..19)."""
from poly_support import *
import math
from concurrent.futures import ProcessPoolExecutor,as_completed

SCOPES=(0,2,4,6,8,10)
def bounds_for(n):
 fall=1;U={}
 for k in range(1,n+1):
  fall*=n-k+1
  if k>=2:U[str(k)]=str(fall*fall//(2*k))
 return dict(upper_by_half_length=U)

def uniform_certificate(mu,count,bounds):
 n=len(mu);mask=np.ones((n,n),bool);p=matching(mu,mask);x=mu[:,p];i,j=np.nonzero(~np.eye(n,dtype=bool))
 w=[F(float(x[a,a]))-F(float(x[a,b])) for a,b in zip(i,j)]
 # All arc A/B denominators are constants at complete cover boundaries.
 # One minimum-mean-cycle LP suffices for both ratios and every scale.
 gamma=ratio_lower(w,[F(1)]*len(w),i,j,n)
 best=F(0);chosen=None
 if gamma>0:
  for scale in SCOPES:
   rho=2**scale;b=length_penalty(bounds,scale);A=2*(F(1,count)+F(rho,count*count));B=b+log_upper(1+F(count,rho))
   score=gamma**2/(2*A*B)
   if score>best:best=score;chosen=scale
 return dict(lower=float(best),lower_rational=str(best),mean_cycle_lower_rational=str(gamma),scale=chosen,matching=p.tolist(),enumerates_cycles=False,ratio_LPs=1)

def old_two_cycle_score(mu,N):
 n=len(mu);p=matching(mu,np.ones((n,n),bool));x=mu[:,p];inv=1/N[:,p];diag=np.diag(x)
 gap=diag[:,None]+diag[None,:]-x-x.T;v=np.diag(inv)[:,None]+np.diag(inv)[None,:]+inv+inv.T
 z=gap*gap/(2*v);np.fill_diagonal(z,np.inf)
 beta=(1+1/N.min())*(math.log(20)+.5*np.log1p(N).sum())
 return float(np.min(z)/beta)

def trial(job):
 n,seed=job;dest=HERE/'results/dense_online';dest.mkdir(exist_ok=True);path=dest/f'dense{n}_cover-poly_{seed}.json'
 if path.exists():return json.loads(path.read_text())
 mu=np.eye(n);cap_covers=400;rows=np.arange(n)
 noise=np.random.default_rng(np.random.SeedSequence([seed,984231])).standard_normal((n,n,cap_covers))
 N=np.zeros((n,n),int);S=np.zeros((n,n));pre=time.process_time();bounds=bounds_for(n);pre=time.process_time()-pre
 start=time.process_time();wall=time.monotonic();diag_cpu=0.;max_old=0.;trace=[];stopped=False
 for t in range(1,n*cap_covers+1):
  p=(rows+t-1)%n;ct=N[rows,p];S[rows,p]+=mu[rows,p]+noise[rows,p,ct];N[rows,p]+=1
  if t>=n:
   st=time.process_time();muhat=S/N;max_old=max(max_old,old_two_cycle_score(muhat,N));diag_cpu+=time.process_time()-st
  if t%(10*n)==0:
   assert np.all(N==t//n)
   cert=uniform_certificate(S/N,t//n,bounds);trace.append(dict(t=t,score=cert['lower']))
   if F(cert['lower_rational'])>1:stopped=True;break
 elapsed=time.process_time()-start;correct=cert['matching']==rows.tolist()
 out=dict(instance=f'dense{n}',n=n,n_edges=n*n,policy='cover-uniform-poly-support',seed=seed,delta=.05,tau=t,cap=n*cap_covers,stopped=stopped,correct=correct,cpu=elapsed-diag_cpu,count_precomputation_cpu=pre,diagnostic_cpu=diag_cpu,wall=time.monotonic()-wall,check_period=10*n,counts_per_edge=int(N[0,0]),terminal=cert,trace=trace,old_SN_two_cycle_upper_max_over_prefix=max_old,old_SN_cannot_have_stopped_on_prefix=max_old<=1,enumerated_cycle_classes=0,instance_sha256=hashlib.sha256(mu.tobytes()).hexdigest(),scope='New unpruned dense online experiment; uniform allocation, polynomial sufficient certificate with uniform-count specialization. Original-SN diagnostic is an upper bound on its GLR, not its exact stopping time. CPU excludes this independent diagnostic and pregenerated noise.')
 np.savez_compressed(dest/f'dense{n}_{seed}_terminal.npz',mu_hat=S/N,N=N)
 path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:out[k] for k in ['n','seed','tau','stopped','correct','cpu','old_SN_cannot_have_stopped_on_prefix']}),flush=True)
 return out

if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2) as pool:
  for f in as_completed([pool.submit(trial,(n,s)) for n in [20,40,80] for s in range(20)]):f.result()

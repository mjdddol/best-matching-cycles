"""End-to-end costs under the same graph-support certificate; exploratory policies."""
from support_boundary import *
from fast_mcp import fast_mcp

BENCH_DELTA=float(os.environ.get('CSTS_BENCH_DELTA','.05'))
def direct_destination():
    return HERE/'results'/('direct_support' if BENCH_DELTA==.05 else 'direct_support_delta_'+format(BENCH_DELTA,'g').replace('.','p'))

class SupportState(State):
    def __init__(self,mu,mask,seed,policy,cap,bounds):
        underlying='pfws-mcp400' if policy=='pfws-mcp5000' else ('pfws-exact' if policy=='pfws-exact-fast' else policy)
        super().__init__(mu,mask,seed,underlying,cap)
        self.label=policy;self.bounds=bounds;self.support_cache=None

    def minimum_gap(self,mu,p):
        if self.label=='pfws-exact-fast':
            cs,S,A=self.cycle_data(p)
            return float(np.min(S@mu[:,p].ravel())) if cs else float('inf')
        return super().minimum_gap(mu,p)

    def mcp(self,mu,q,p,iters=400):
        if self.label=='pfws-mcp5000':return fast_mcp(self,mu,q,p,5000)
        return super().mcp(mu,q,p,iters)

    def score_gradient(self,p):
        key=(self.t,tuple(p))
        if self.support_cache is not None and self.support_cache[0]==key:return self.support_cache[1:]
        mu=self.empirical();cs,S,A=self.cycle_data(p)
        if not cs:return float('inf'),np.zeros_like(mu)
        N=self.N[:,p].ravel();inv=1/np.maximum(N,1);v=A@inv;u=A@(inv*inv);d=S@mu[:,p].ravel()
        k=np.asarray(A.getnnz(axis=1)//2)
        logU=np.array([math.log(int(self.bounds['upper_by_half_length'][str(int(z))])) for z in k])
        B=np.log(1/(self.delta*WEIGHT))[None,:]+(np.log(k*(k-1))+logU)[:,None]+.5*(A@np.log1p(N[:,None]/RHO[None,:]))
        ratio=d[:,None]**2/(2*(v[:,None]+u[:,None]*RHO[None,:])*B)
        choices=ratio.argmax(axis=1);scores=ratio[np.arange(len(cs)),choices];c=int(scores.argmin());j=choices[c]
        grad=np.zeros(len(N));ids=A.getrow(c).indices;rho=RHO[j]
        # Gradient of log(score) with empirical means and selected cycle/scale
        # held fixed. This is a myopic sampling heuristic, not an optimality proof.
        grad[ids]=(inv[ids]**2+2*rho*inv[ids]**3)/(v[c]+rho*u[c])-.5/(B[c,j]*(N[ids]+rho))
        original=np.zeros_like(mu);original[:,p]=grad.reshape(mu.shape)
        score=float(scores[c]);self.support_cache=(key,score,original)
        return score,original

    def sample(self):
        if self.label!='cert-greedy':return super().sample()
        if self.t<self.initial:return self.cover[self.t%len(self.cover)]
        if self.rng.random()<.02:return self.cover[int(self.rng.integers(len(self.cover)))]
        p=matching(self.empirical(),self.mask);_,grad=self.score_gradient(p)
        return matching(grad,self.mask)

def direct_trial(job):
    name,policy,seed,cap=job;mu,mask,meta=instance(name);bounds=prepare(name)
    a=SupportState(mu,mask,seed,policy,cap,bounds);a.delta=BENCH_DELTA
    cpu=time.process_time();start=time.monotonic();stopped=False
    cpu_limit=float(os.environ.get('CSTS_BENCH_CPU_LIMIT','0'))
    while a.t<cap:
        t0=time.process_time();p=a.sample();a.cpu_sampling+=time.process_time()-t0;a.observe(p)
        if a.t>=a.initial:
            t0=time.process_time();rec=matching(a.empirical(),mask);score,_=a.score_gradient(rec);a.cpu_stopping+=time.process_time()-t0
            if score>1:stopped=True;break
        if cpu_limit and time.process_time()-cpu>=cpu_limit:break
    out=dict(instance=name,policy=policy,seed=seed,tau=a.t,cap=cap,stopped=stopped,delta=BENCH_DELTA,
             correct=bool(np.array_equal(rec,matching(mu,mask))),cpu=time.process_time()-cpu,wall=time.monotonic()-start,
             cpu_sampling=a.cpu_sampling,cpu_stopping=a.cpu_stopping,count_precomputation_cpu=bounds['cpu'],
             mcp_calls=a.mcp_calls,mcp_iterations=a.mcp_iters,terminal_score=score,instance_sha256=meta['file_sha256'],
             cpu_limit=cpu_limit,censoring_reason=None if stopped else ('cpu_limit' if a.t<cap else 'round_cap'),
             scope='Shared graph-support time-uniform certificate; generic MCP caps affect allocation only; cert-greedy has no asymptotic-optimality claim.')
    dest=direct_destination();dest.mkdir(exist_ok=True)
    (dest/f'{name}_{policy}_{seed}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',nargs='+',default=['reviewer','mentor','movielens','bidding'])
    ap.add_argument('--policies',nargs='+',default=['pfws-exact','cover-uniform','csts','cert-greedy']);ap.add_argument('--seeds',type=int,default=20)
    ap.add_argument('--start-seed',type=int,default=0);ap.add_argument('--cap',type=int,default=60000);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    for n in args.names:prepare(n)
    jobs=[(n,p,s,args.cap) for n in args.names for p in args.policies for s in range(args.start_seed,args.start_seed+args.seeds)
          if not (direct_destination()/f'{n}_{p}_{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(direct_trial,j) for j in jobs]):f.result()

"""Common-data/common-SN comparison. New reference implementations, not old runs.

PFWS-exact uses paper Algorithm2 sampling with an exact cycle MCP supplied by
the reduction. PFWS-mcp400 replaces that MCP by a fixed-budget generic FTPL
implementation. Neither is mislabelled as the unmodified public Julia release.
The common exact GLR stopping test is valid independently of allocation errors.
"""
from core import *
import argparse, math, os
from concurrent.futures import ProcessPoolExecutor,as_completed

class State:
    def __init__(self,mu,mask,seed,policy,cap,delta=.05):
        self.mu=mu;self.mask=mask;self.n=len(mu);self.seed=seed;self.policy=policy;self.delta=delta
        self.ii,self.jj=np.nonzero(mask);self.m=len(self.ii)
        self.index=np.full(mask.shape,-1);self.index[self.ii,self.jj]=np.arange(self.m)
        self.noise=np.random.default_rng(np.random.SeedSequence([seed,39421])).standard_normal((self.m,cap))
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,79431]))
        self.N=np.zeros_like(mu);self.S=np.zeros_like(mu);self.t=0
        self.cover=cover(mask);self.initial=4*len(self.cover);self.pending=[]
        self.cache={};self.q=None;self.last_q_t=-999;self.last_q_p=None
        self.cpu_sampling=0.;self.cpu_stopping=0.;self.max_cycles=0;self.mcp_calls=0;self.mcp_iters=0
        self.stats={};self.trace=[];self.min_perturbation_clamps=0

    def observe(self,p):
        idx=self.index[np.arange(self.n),p];ct=self.N[np.arange(self.n),p].astype(int)
        assert np.all(idx>=0)
        self.S[np.arange(self.n),p]+=self.mu[np.arange(self.n),p]+self.noise[idx,ct]
        self.N[np.arange(self.n),p]+=1;self.t+=1

    def empirical(self):return self.S/np.maximum(self.N,1)

    def cycle_data(self,p):
        key=tuple(p)
        if key not in self.cache:
            rel=self.mask[:,p].copy();np.fill_diagonal(rel,False)
            cs=enumerate_directed_cycles_on(self.n,set(zip(*np.nonzero(rel))))
            S,A=build_cycle_incidence(cs,self.n)
            self.cache[key]=(cs,S,A)
            self.max_cycles=max(self.max_cycles,len(cs))
        return self.cache[key]

    def check(self):
        mu=self.empirical();p=matching(mu,self.mask)
        if np.any(self.N[self.mask]==0):return False,p
        cs,S,A=self.cycle_data(p)
        d=np.asarray(S.dot(mu[:,p].ravel()))
        v=np.asarray(A.dot((1/np.maximum(self.N[:,p],1e-100)).ravel()))
        z=float(np.min(np.maximum(d,0)**2/(2*v))) if cs else float('inf')
        vals=self.N[self.mask];D=.5*np.log1p(vals).sum()
        beta=float((1+1/vals.min())*(np.log(1/self.delta)+D))
        self.stats=dict(z=z,beta=beta,dimension=float(D),nmin=float(vals.min()),cycles=len(cs))
        return z>beta,p

    def mcp(self,mu,q,p,iters=400):
        # Algorithm1 FTPL loss construction, with the public implementation's
        # practical cap. No approximate-oracle correctness claim for cap hits.
        xstar=np.zeros(self.m);xstar[self.index[np.arange(self.n),p]]=1
        muv=mu[self.ii,self.jj];K=self.m;D=self.n
        L=4*D*D*K*max(np.max(np.abs(muv))**2,1e-20)*np.sum(1/q)
        eta=math.sqrt(K*(math.log(K)+1)/(4*L*L))
        losses=np.zeros(K);best=np.inf;best_diff=None
        for s in range(1,iters+1):
            cost=(eta/math.sqrt(s))*losses+self.rng.exponential(size=K)
            scores=np.zeros_like(mu);scores[self.ii,self.jj]=-cost
            candidate=matching(scores,self.mask)
            if np.array_equal(candidate,p):_,candidate=min_gap(scores,self.mask,p)
            if candidate is None:raise RuntimeError('No competitor')
            xa=np.zeros(K);xa[self.index[np.arange(self.n),candidate]]=1
            diff=xstar-xa;gap=float(diff@muv);var=float(np.abs(diff)@(1/q));alpha=gap/var
            losses+=-(alpha*muv+alpha*alpha/(2*q)*(1-2*xstar))
            value=gap*gap/(2*var)
            if value<best:best=value;best_diff=diff
        self.mcp_calls+=1;self.mcp_iters+=iters
        self.mcp_last_value=float(best)
        gap=float(best_diff@muv);var=float(np.abs(best_diff)@(1/q))
        return .5*(gap/var)**2*np.abs(best_diff)/(q*q)

    def minimum_gap(self,mu,p):
        return min_gap(mu,self.mask,p)[0]

    def sample(self):
        if self.t<self.initial:return self.cover[self.t%len(self.cover)]
        if self.policy=='cover-uniform':return self.cover[(self.t-self.initial)%len(self.cover)]
        if self.policy=='edge-uniform':return matching(-self.N,self.mask)
        mu=self.empirical();p=matching(mu,self.mask)
        if self.policy.startswith('pfws'):
            if self.pending:return self.pending.pop(0)
            gap=self.minimum_gap(mu,p);L=len(self.cover);r=self.t+1
            scheduled=(r%L==0 and math.isqrt(r//L)**2==r//L)
            if scheduled or gap<=0 or max(1/max(gap,1e-100),float(np.max(np.abs(mu[self.mask]))))>math.sqrt(self.t):
                self.pending=list(self.cover[1:]);return self.cover[0]
            q=self.N[self.mask]/self.t;eta=1/(4*math.sqrt(r*L))
            if eta>=q.min():eta=.5*q.min();self.min_perturbation_clamps+=1
            nt=int(math.ceil(r**.25))
            z=self.rng.standard_normal((nt,self.m));z/=np.linalg.norm(z,axis=1)[:,None]
            z*=self.rng.random(nt)[:,None]**(1/self.m);qp=q[None,:]+eta*z
            if self.policy=='pfws-exact':
                cs,S,A=self.cycle_data(p);col=self.index[:,p].ravel()
                # Work only on valid edges; sparse incidence has no forbidden nonzeros.
                valid=col>=0;H=A[:,valid];ix=col[valid]
                gaps=np.asarray(S.dot(mu[:,p].ravel()));V=H@(1/qp[:,ix]).T
                values=gaps[:,None]**2/(2*V);chosen=np.argmin(values,axis=0)
                grad=np.zeros(self.m)
                for k,c in enumerate(chosen):
                    ids=ix[H.getrow(c).indices];v=V[c,k]
                    grad[ids]+=.5*(gaps[c]/v)**2/(qp[k,ids]**2)
                self.mcp_calls+=nt
            elif self.policy=='pfws-mcp400':
                grad=sum(self.mcp(mu,qt,p,400) for qt in qp)
            else:raise ValueError(self.policy)
            scores=np.zeros_like(mu);scores[self.ii,self.jj]=grad
            return matching(scores,self.mask)
        if self.policy=='csts':
            if self.rng.random()<.02:return self.cover[int(self.rng.integers(len(self.cover)))]
            if self.t-self.last_q_t>=10 or tuple(p)!=self.last_q_p:
                cs,S,A=self.cycle_data(p)
                qr=solve_cycle_game_vec(mu[:,p],cs,S,A,mask=self.mask[:,p],n_iter=400,lr=.05)
                self.q=np.zeros_like(mu);self.q[:,p]=qr
                self.q=feasible_repair(self.q,self.mask)
                self.last_q_t=self.t;self.last_q_p=tuple(p)
            return matching(self.t*self.q-self.N,self.mask)
        raise ValueError(self.policy)

def trial(job):
    name,policy,seed,cap=job;mu,mask,meta=instance(name)
    a=State(mu,mask,seed,policy,cap);start=time.monotonic();cpu=time.process_time();stopped=False
    while a.t<cap:
        t0=time.process_time();p=a.sample();a.cpu_sampling+=time.process_time()-t0
        a.observe(p)
        if a.t>=a.initial:
            t0=time.process_time();stopped,rec=a.check();a.cpu_stopping+=time.process_time()-t0
            if stopped:break
        if a.t%1000==0:a.trace.append(dict(t=a.t,**a.stats))
    if not stopped:rec=matching(a.empirical(),mask)
    out=dict(instance=name,policy=policy,seed=seed,tau=a.t,cap=cap,stopped=stopped,
             correct=bool(np.array_equal(rec,matching(mu,mask))),
             cpu=time.process_time()-cpu,wall=time.monotonic()-start,cpu_sampling=a.cpu_sampling,cpu_stopping=a.cpu_stopping,
             cover_size=len(a.cover),initialization_rounds=a.initial,n_edges=int(mask.sum()),n=len(mu),
             max_cycles=a.max_cycles,mcp_calls=a.mcp_calls,mcp_iterations=a.mcp_iters,
             perturbation_clamps=a.min_perturbation_clamps,terminal=a.stats,trace=a.trace,
             profile='post-submission common exact-GLR / SN reference comparison',instance_sha256=meta['file_sha256'])
    dest=HERE/'results/benchmarks';dest.mkdir(exist_ok=True)
    (dest/f'{name}_{policy}_{seed}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(dest/f'{name}_{policy}_{seed}_terminal.npz',N=a.N,S=a.S,mu_hat=a.empirical(),mask=mask,rec=rec)
    print(json.dumps({k:out[k] for k in ['instance','policy','seed','tau','stopped','correct','cpu','wall']}),flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',nargs='+',default=['single','reviewer','mentor','bidding']);ap.add_argument('--policies',nargs='+',default=['csts','pfws-exact','edge-uniform'])
    ap.add_argument('--seeds',type=int,default=20);ap.add_argument('--start-seed',type=int,default=0);ap.add_argument('--cap',type=int,default=60000);ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args();jobs=[(n,p,s,args.cap) for n in args.names for p in args.policies for s in range(args.start_seed,args.start_seed+args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(trial,j):j for j in jobs}
        for f in as_completed(fs):
            try:f.result()
            except Exception as e:
                import traceback;traceback.print_exc()
                (HERE/'results'/('failure_'+ '_'.join(map(str,fs[f]))+'.json')).write_text(json.dumps(dict(job=fs[f],error=repr(e)))+'\n')

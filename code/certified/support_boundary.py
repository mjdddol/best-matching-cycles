"""Graph-dependent cycle-support mixture certificate; all cycles covered a priori."""
from local_boundary_study import *

def cycle_count_bounds(mask):
    n=len(mask);variable=mask&(mask.sum(1)[:,None]>1)
    edges=[(int(i),n+int(j)) for i,j in zip(*np.nonzero(variable))]
    directed=edges+[(v,u) for u,v in edges];m=len(directed)
    ix={e:k for k,e in enumerate(directed)};out={v:[] for e in edges for v in e}
    for u,v in directed:out[u].append(v)
    successors=[[ix[(v,z)] for z in out[v] if z!=u] for u,v in directed]
    kmax=min(len(set(i for i,j in edges)),len(set(j for i,j in edges)))
    trace=[0]*(2*kmax+1)
    for start in range(m):
        dp=[0]*m;dp[start]=1
        for length in range(1,2*kmax+1):
            nxt=[0]*m
            for e,val in enumerate(dp):
                if val:
                    for dest in successors[e]:nxt[dest]+=val
            dp=nxt;trace[length]+=dp[start]
    # Each unsigned simple cycle of length2k contributes4k rooted/oriented walks.
    upper={k:trace[2*k]//(4*k) for k in range(2,kmax+1)}
    return dict(upper_by_half_length={str(k):str(v) for k,v in upper.items()},
                nonbacktracking_trace=[str(t) for t in trace],variable_edges=len(edges),kmax=kmax)

def prepare(name):
    mu,mask,meta=instance(name);dest=HERE/'results/cycle_count_bounds';dest.mkdir(exist_ok=True)
    path=dest/(name+'.json')
    if path.exists():
        r=json.loads(path.read_text());assert r['instance_sha256']==meta['file_sha256'];return r
    start=time.process_time();r=cycle_count_bounds(mask);r.update(instance=name,instance_sha256=meta['file_sha256'],cpu=time.process_time()-start)
    path.write_text(json.dumps(r,indent=2)+'\n');return r

def support_score(a,p,bounds):
    mu=a.empirical();cs,S,A=a.cycle_data(p)
    if not cs:return float('inf')
    N=a.N[:,p].ravel();inv=1/np.maximum(N,1);v=A@inv;u=A@(inv*inv);d=S@mu[:,p].ravel()
    k=np.asarray(A.getnnz(axis=1)//2)
    logU=np.array([math.log(int(bounds['upper_by_half_length'][str(int(z))])) for z in k])
    logs=np.log1p(N[:,None]/RHO[None,:])
    B=np.log(1/(a.delta*WEIGHT))[None,:]+(np.log(k*(k-1))+logU)[:,None]+.5*(A@logs)
    ratio=d[:,None]**2/(2*(v[:,None]+u[:,None]*RHO[None,:])*B)
    return float(ratio.max(axis=1).min())

def support_trial(job):
    name,policy,seed,cap=job;mu,mask,meta=instance(name);bounds=prepare(name)
    a=State(mu,mask,seed,policy,cap);optimal=matching(mu,mask);variable=mask&(mask.sum(1)[:,None]>1)
    first={};cpu=time.process_time();support_cpu=0.
    for _ in range(cap):
        a.observe(a.sample())
        if a.t<a.initial:continue
        _,p=a.check();z=a.stats['z'];scores={'sn':z/a.stats['beta']}
        if 'support' not in first:
            start=time.process_time();scores['support']=support_score(a,p,bounds);support_cpu+=time.process_time()-start
        if 'local_variable' not in first:scores['local_variable']=local_score(a,p,variable)
        for label,score in scores.items():
            if label not in first and score>1:first[label]=dict(tau=a.t,correct=bool(np.array_equal(p,optimal)),score=score)
        if len(first)==3:break
    r=dict(instance=name,policy=policy,seed=seed,cap=cap,rounds_observed=a.t,first_crossings=first,
           cpu=time.process_time()-cpu,support_cpu_until_crossing=support_cpu,count_precomputation_cpu=bounds['cpu'],
           censored=[k for k in ['sn','support','local_variable'] if k not in first],instance_sha256=meta['file_sha256'],
           scope='Graph-known nonbacktracking walk count upper bounds; uniform risk over all unsigned cycles and mixture scales; separate delta=.05 procedures.')
    dest=HERE/'results/support_boundaries';dest.mkdir(exist_ok=True)
    (dest/f'{name}_{policy}_{seed}.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',nargs='+',default=['reviewer','mentor','movielens','bidding']);ap.add_argument('--policies',nargs='+',default=['pfws-exact','cover-uniform'])
    ap.add_argument('--seeds',type=int,default=20);ap.add_argument('--cap',type=int,default=60000);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    for n in args.names:prepare(n)
    jobs=[(n,p,s,args.cap) for n in args.names for p in args.policies for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(support_trial,j) for j in jobs]):f.result()

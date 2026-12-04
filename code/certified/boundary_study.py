"""Paired boundary ablation on identical sampling histories; post-submission."""
from benchmark import *

RHO=2.**np.arange(21)
WEIGHT=1/((np.arange(21)+1)*(np.arange(21)+2))

def multiscale(counts,delta=.05):
    if len(counts)==0:return 0.,0
    if counts.min()<=0:return float('inf'),0
    b=(1+RHO/counts.min())*(np.log(1/(delta*WEIGHT))+
        .5*np.log1p(counts[None,:]/RHO[:,None]).sum(axis=1))
    j=int(b.argmin())
    return float(b[j]),j

def boundary_trial(job):
    name,policy,seed,cap=job;mu,mask,meta=instance(name)
    a=State(mu,mask,seed,policy,cap)
    # A matchable edge is variable iff its row has at least two allowed edges.
    # Every matching-difference vector is zero on the remaining forced edges.
    variable=mask&(mask.sum(axis=1)[:,None]>1)
    first={};t0=time.process_time();start=time.monotonic();optimal=matching(mu,mask)
    for _ in range(cap):
        a.observe(a.sample())
        if a.t<a.initial:continue
        stop,p=a.check();z=a.stats['z'];N=a.N
        bm,j=multiscale(N[mask]);bv,jv=multiscale(N[variable])
        practical=np.log(max(1,a.stats['cycles'])/a.delta)+2*np.log1p(np.log(a.t))
        for label,b in [('sn',a.stats['beta']),('multiscale',bm),('multiscale_variable',bv),('practical',practical)]:
            if label not in first and z>b:
                first[label]=dict(tau=a.t,correct=bool(np.array_equal(p,optimal)),z=z,beta=b,
                                  rho_index=jv if label=='multiscale_variable' else j)
        if len(first)==4:break
    out=dict(instance=name,policy=policy,seed=seed,cap=cap,rounds_observed=a.t,
             first_crossings=first,censored=[k for k in ['sn','multiscale','multiscale_variable','practical'] if k not in first],
             cpu=time.process_time()-t0,wall=time.monotonic()-start,variable_edges=int(variable.sum()),all_edges=int(mask.sum()),
             instance_sha256=meta['file_sha256'],scope='Same data and allocation: each boundary is separately evaluated at delta=.05; practical has no guarantee.')
    dest=HERE/'results/boundaries';dest.mkdir(exist_ok=True)
    (dest/f'{name}_{policy}_{seed}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',nargs='+',default=['reviewer','mentor','movielens','bidding'])
    ap.add_argument('--policies',nargs='+',default=['pfws-exact','cover-uniform']);ap.add_argument('--seeds',type=int,default=20)
    ap.add_argument('--start-seed',type=int,default=0);ap.add_argument('--cap',type=int,default=60000);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args();jobs=[(n,p,s,args.cap) for n in args.names for p in args.policies for s in range(args.start_seed,args.start_seed+args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(boundary_trial,j) for j in jobs]):f.result()

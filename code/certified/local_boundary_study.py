"""Sharper cycle-wise Cauchy--Schwarz version of the multiscale certificate."""
from boundary_study import *

def local_score(a,p,edge_mask):
    mu=a.empirical();cs,S,A=a.cycle_data(p);N=a.N[:,p].ravel()
    if not cs:return float('inf')
    inv=1/np.maximum(N,1)
    v=A@inv;u=A@(inv*inv);d=S@mu[:,p].ravel()
    B=np.log(1/(a.delta*WEIGHT))+.5*np.log1p(a.N[edge_mask][None,:]/RHO[:,None]).sum(1)
    ratio=d[:,None]**2/(2*(v[:,None]+u[:,None]*RHO[None,:])*B[None,:])
    return float(ratio.max(axis=1).min())

def local_trial(job):
    name,policy,seed,cap=job;mu,mask,meta=instance(name)
    a=State(mu,mask,seed,policy,cap);variable=mask&(mask.sum(axis=1)[:,None]>1)
    first={};cpu=time.process_time();optimal=matching(mu,mask)
    labels=['sn','multiscale_variable','local_all','local_variable','practical']
    for _ in range(cap):
        a.observe(a.sample())
        if a.t<a.initial:continue
        _,p=a.check();z=a.stats['z']
        bv,_=multiscale(a.N[variable]);practical=np.log(max(1,a.stats['cycles'])/a.delta)+2*np.log1p(np.log(a.t))
        scores={'sn':z/a.stats['beta'],'multiscale_variable':z/bv,'practical':z/practical}
        for label,em in [('local_all',mask),('local_variable',variable)]:
            if label not in first:scores[label]=local_score(a,p,em)
        for label,score in scores.items():
            if label not in first and score>1:first[label]=dict(tau=a.t,correct=bool(np.array_equal(p,optimal)),score=score)
        if len(first)==len(labels):break
    out=dict(instance=name,policy=policy,seed=seed,cap=cap,rounds_observed=a.t,first_crossings=first,
             censored=[k for k in labels if k not in first],cpu=time.process_time()-cpu,instance_sha256=meta['file_sha256'],
             scope='Paired data, separate delta=.05 rules; each cycle may choose its scale on the joint confidence event.')
    dest=HERE/'results/local_boundaries';dest.mkdir(exist_ok=True)
    (dest/f'{name}_{policy}_{seed}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',nargs='+',default=['reviewer','mentor','movielens','bidding'])
    ap.add_argument('--policies',nargs='+',default=['pfws-exact','cover-uniform']);ap.add_argument('--seeds',type=int,default=20)
    ap.add_argument('--cap',type=int,default=60000);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args();jobs=[(n,p,s,args.cap) for n in args.names for p in args.policies for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(local_trial,j) for j in jobs]):f.result()

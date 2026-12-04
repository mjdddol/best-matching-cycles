"""CombGame-OFW reference with exact cycle best response and shared boundaries.

OFW/tracking/log(t) optimistic bonus follow the MIT-licensed public P-FWS
repository's CombGame baseline. Initialization and stopping match our panels.
This is a documented adaptation, not an unmodified original implementation.
"""
from direct_support_benchmark import *

def matching_diameter(mask):
    import networkx as nx
    n=len(mask);g=nx.MultiDiGraph()
    for i in range(n):g.add_node(i,demand=-2);g.add_node(n+i,demand=2)
    for i,j in zip(*np.nonzero(mask)):
        g.add_edge(int(i),n+int(j),key=0,capacity=1,weight=-1)
        g.add_edge(int(i),n+int(j),key=1,capacity=1,weight=0)
    flow=nx.min_cost_flow(g)
    union=sum(flow[int(i)][n+int(j)][0] for i,j in zip(*np.nonzero(mask)))
    return math.sqrt(2*union-2*n)

class CombGameState(SupportState):
    def __init__(self,*args):
        super().__init__(*args);self.cg=None;self.floor_events=0
        t0=time.process_time();self.diameter=matching_diameter(self.mask);self.diameter_cpu=time.process_time()-t0

    def sample(self):
        if self.t<self.initial:return self.cover[self.t%len(self.cover)]
        if self.cg is None:
            w0=self.N/self.t;self.cg=dict(w=w0.copy(),w0=w0.copy(),accS=0.,accL=np.zeros_like(w0),
                actions=[p.copy() for p in self.cover],weights=np.ones(len(self.cover))/len(self.cover),counts=np.full(len(self.cover),4.))
        c=self.cg;t=self.t;mu=self.empirical();p=matching(mu,self.mask)
        proposal=matching(c['accL']-c['accS']*c['w'],self.mask)
        cs,S,A=self.cycle_data(p);q=c['w'][:,p].ravel()
        self.floor_events+=int(np.any(c['w'][self.mask]<1e-300));q=np.maximum(q,1e-300)
        gaps=S@mu[:,p].ravel();variance=A@(1/q);rates=gaps*gaps/(2*variance);chosen=int(rates.argmin())
        signed=S.getrow(chosen).toarray().ravel();shift=(gaps[chosen]/variance[chosen])*signed/q
        shift_original=np.zeros_like(mu);shift_original[:,p]=shift.reshape(mu.shape)
        optimistic=np.zeros_like(mu);rad=np.sqrt(2*np.log(t)/self.N[self.mask])
        optimistic[self.mask]=.5*(np.abs(shift_original[self.mask])+rad)**2
        eta=t**(-.25);D=max(self.diameter,1e-100)
        c['accS']+=eta/D;c['accL']+=eta*c['w0']/D+optimistic
        vertex=np.zeros_like(mu);vertex[np.arange(self.n),proposal]=1
        c['w']=(1-eta)*c['w']+eta*vertex
        found=next((k for k,a in enumerate(c['actions']) if np.array_equal(a,proposal)),None)
        if found is None:
            found=len(c['actions']);c['actions'].append(proposal.copy())
            c['weights']=np.r_[c['weights'],0.];c['counts']=np.r_[c['counts'],0.]
        c['weights']*=1-eta;c['weights'][found]+=eta
        ratios=np.divide(c['counts'],c['weights'],out=np.full_like(c['counts'],np.inf),where=c['weights']>0)
        selected=int(ratios.argmin());c['counts'][selected]+=1
        return c['actions'][selected]

def cg_trial(job):
    name,seed,boundary=job;mu,mask,meta=instance(name);bounds=prepare(name)
    a=CombGameState(mu,mask,seed,'combgame-ofw-cycle',60000,bounds)
    start=time.process_time();stopped=False
    while a.t<60000:
        t0=time.process_time();p=a.sample();a.cpu_sampling+=time.process_time()-t0;a.observe(p)
        if a.t<a.initial:continue
        t0=time.process_time();rec=matching(a.empirical(),mask)
        if boundary=='support':score,_=a.score_gradient(rec)
        else:
            cs,S,A=a.cycle_data(rec);d=S@a.empirical()[:,rec].ravel();v=A@(1/np.maximum(a.N[:,rec],1)).ravel()
            z=float(np.min(np.maximum(d,0)**2/(2*v))) if cs else float('inf')
            beta=math.log(max(1,len(cs))/a.delta)+2*math.log1p(math.log(a.t));score=z/beta
        a.cpu_stopping+=time.process_time()-t0
        if score>1:stopped=True;break
        if time.process_time()-start>=3600:break
    out=dict(instance=name,policy='combgame-ofw-cycle',seed=seed,delta=.05,tau=a.t,stopped=stopped,
        correct=bool(np.array_equal(rec,matching(mu,mask))),cpu=time.process_time()-start,
        cpu_sampling=a.cpu_sampling,cpu_stopping=a.cpu_stopping,count_precomputation_cpu=bounds['cpu'] if boundary=='support' else 0.,
        diameter_precomputation_cpu=a.diameter_cpu,diameter=a.diameter,floor_events=a.floor_events,
        instance_sha256=meta['file_sha256'],boundary=boundary,cap=60000,cpu_limit=3600,
        scope='CombGame-OFW public-reference update with log(t) optimistic bonus, exact cycle adversary, matched cover initialization, and shared stopping; no unmodified-code or inherited asymptotic-guarantee claim.')
    dest=HERE/'results'/('direct_support' if boundary=='support' else 'practical_costs');dest.mkdir(exist_ok=True)
    (dest/f'{name}_combgame-ofw-cycle_{seed}.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':
    for n in ['reviewer','mentor','movielens','bidding']:prepare(n)
    jobs=[(n,s,b) for b in ['support','practical'] for n in ['reviewer','mentor','movielens','bidding'] for s in range(20)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(cg_trial,j) for j in jobs]):f.result()

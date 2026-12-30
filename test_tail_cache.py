"""Offline CPU tests for packed codes, the certificate, and frozen-head gradients."""
import sys
sys.path[:0]=['gpu','deps']
import torch as t,numpy as np,itertools
from tail_cache import *
t.set_num_threads(1)
def check():
    rng=np.random.default_rng(331)
    for k in range(1,6):
        for _ in range(25):
            a=rng.uniform(0,2,(4,k))
            b=int(rng.integers(4*k))
            z,lb,ub=price(a,b)
            opt=min(sum(a[i,j] for i,j in enumerate(row)) for row in itertools.product(range(k),repeat=4) if sum(row)<=b)
            assert lb<=opt+1e-10 and ub>=opt-1e-10 and z.sum()<=b
    t.manual_seed(47)
    for v in [25,65536,151936]:
        E=t.randn(v,11)
        t0=t.randn(25,v)*4
        p=t0.softmax(1);target=(t0+t.randn_like(p)*1.4).softmax(1)
        parts=[candidates(p,target,E)]
        for budget in [1,3,6,12,22,46]:
            stream,stat=pack(parts,budget*len(p))
            fields=parse(stream,v)
            got=decode(fields,p,E)
            assert len(stream)<=budget*len(p)
            err=float((got-target@E).square().sum())
            assert abs(err-stat['objective'])<.001*err+2.e-5,(v,budget,stat,err)
            prob=t.zeros_like(p)
            for i,(idx,q,mask,c) in enumerate(zip(*fields)):
                sel=idx[mask]
                known=(t.tensor(q[mask]).float()/((1<<(24-bits(v)))-1)).square()
                mass=known.sum()
                a=p[i].clone();a[sel]=0
                bg=t.ones_like(a);bg[sel]=0;bg/=bg.sum()
                a=a/a.sum() if a.sum()>1.e-5 else bg
                prob[i]=(1-mass).clamp_min(0)*(float(c)/15*a+(1-float(c)/15)*bg)
                prob[i,sel]=known/mass.clamp_min(1.)
            assert prob.min()>=0 and (prob.sum(1)-1).abs().max()<2.e-5
            t.testing.assert_close(prob@E,got,atol=3.e-4,rtol=1.e-4)
            u=t.randn(len(p),11,requires_grad=True)
            g=t.autograd.grad(loss(u,E,got),u)[0]
            ref=t.autograd.grad(t.nn.functional.cross_entropy(u.double()@E.double().T,prob.double()),u)[0]
            direct=t.autograd.grad(t.nn.functional.cross_entropy(u@E.T,prob),u)[0]
            print(v,budget,'errors vs FP64',float((g-ref).norm()/ref.norm()),float((direct-ref).norm()/ref.norm()),flush=True)
            assert (g-ref).norm()/ref.norm()<1.e-4
    for bad in [b'',bytes([1,4]),bytes([1,255,255,0]),bytes([2,1,0,0,1,0,0])]:
        try:parse(bad,25)
        except ValueError:continue
        raise AssertionError('invalid cache accepted')
    print('125 exhaustive allocation tests, 18 code/gradient tests and 4 malformed-stream tests passed.')
if __name__=='__main__':check()

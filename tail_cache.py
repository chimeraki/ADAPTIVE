"""Offline next-token distillation. Message format depends only on shared vocabulary size.
For aligned input positions, store a count and a tail interpolation index in one byte,
then count * (token ID, companded probability) in little-endian 24-bit words.
"""
import math,heapq
import numpy as np
import torch

def bits(v):
    if not 16<=v<=262144:raise ValueError('Vocabulary must have 16 to 262144 rows')
    return max(16,(v-1).bit_length())

def price(curves,budget):
    """LP relaxation via lower convex envelopes. Return a feasible integer plan and dual bound."""
    a=np.asarray(curves,dtype=np.float64)
    if a.ndim!=2 or a.shape[0]==0 or not np.isfinite(a).all() or budget<0:raise ValueError('Invalid allocation input')
    n,k=a.shape
    edges=[]
    for i,v in enumerate(a):
        line=[0]
        for j in range(1,k):
            if v[j]>=v[line[-1]]:continue
            while len(line)>1:
                x,y=line[-2:]
                if (v[x]-v[y])*(j-y)>(v[y]-v[j])*(y-x):break
                line.pop()
            line.append(j)
        for x,y in zip(line,line[1:]):edges.append(((float(v[x])-float(v[y]))/(y-x),i,x,y))
    use=np.zeros(n,dtype=int)
    left=budget
    lam=0.
    for rate,i,x,y in sorted(edges,key=lambda u:-u[0]):
        if left<y-x:
            lam=rate;break
        use[i]=y;left-=y-x
    dual=float((a+lam*np.arange(k)).min(1).sum()-lam*budget)
    # Spend slack even if an affordable intermediate point lies off the row hull.
    while left>0:
        good=(np.arange(k)>use[:,None])&(np.arange(k)<=use[:,None]+left)
        saving=np.where(good,a[np.arange(n),use,None]-a,-np.inf)
        i,j=np.unravel_index(saving.argmax(),a.shape)
        if saving[i,j]<=0:break
        left-=j-use[i];use[i]=j
    return use,dual,float(a[np.arange(n),use].sum())

def _mix(p,E,P,idx,q,mask):
    V=len(E)
    v=E[idx]
    prob=(q.float()/((1<<(24-bits(V)))-1)).square()*mask
    mass=prob.sum(-1,keepdim=True)
    head=(v*prob[...,None]).sum(1)/mass.clamp_min(1.)
    rem=(1-mass).clamp_min(0)
    uni=(E.sum(0)-(v*mask[...,None]).sum(1))/(V-mask.sum(1,keepdim=True))
    known=p.gather(1,idx)*mask
    den=1-known.sum(1,keepdim=True)
    tail=(P-(v*known[...,None]).sum(1))/den.clamp_min(1.e-5)
    tail=torch.where(den>1.e-5,tail,uni)
    return head+rem*uni,rem*(tail-uni)

@torch.no_grad()
def candidates(p,t,E,k=15):
    """Score both support families after quantization. Inputs are FP32 probabilities, V by d head."""
    if not 1<=k<=min(15,len(E)-1):raise ValueError('Bad capacity')
    V=len(E);B=bits(V);unit=(1<<(24-B))-1
    P=p@E;T=t@E;U=E.sum(0)
    losses=[];params=[];words=[]
    for scores in (t,(t-p).abs()):
        idx=scores.topk(k,dim=1).indices
        q=(t.gather(1,idx).sqrt()*unit).round().long()
        words.append(idx+(q<<B))
        v=E[idx]
        def cs(u):return torch.cat([torch.zeros_like(u[:,:1]),u.cumsum(1)],1)
        w=(q.float()/unit).square().unsqueeze(-1)
        mass=cs(w);head=cs(w*v)/mass.clamp_min(1)
        rem=(1-mass).clamp_min(0)
        uni=(U-cs(v))/(V-torch.arange(k+1,device=v.device)[None,:,None])
        a=p.gather(1,idx).unsqueeze(-1);den=1-cs(a)
        tail=(P[:,None]-cs(a*v))/den.clamp_min(1.e-5)
        tail=torch.where(den>1.e-5,tail,uni)
        d=rem*(tail-uni)
        y=T[:,None]-head-rem*uni
        alpha=((y*d).sum(-1)/d.square().sum(-1).clamp_min(1.e-24)).clamp(0,1)
        code=(alpha*15).round()
        losses.append((y-d*(code/15)[...,None]).square().sum(-1))
        params.append(code.byte())
    l,s=torch.stack(losses,-1).min(-1)
    mix=torch.stack(params,-1).gather(-1,s[:,:,None]).squeeze(-1)
    return l.cpu().numpy(),s.byte().cpu().numpy(),mix.cpu().numpy(),torch.stack(words,1).int().cpu().numpy()

def pack(parts,byte_limit,fixed=None):
    """Consume chunks returned by candidates(). k can be zero. No dataset-size header is required."""
    l,s,m,w=[np.concatenate(x) for x in zip(*parts)]
    n=len(l)
    if byte_limit<n:raise ValueError('Need one header byte per position')
    k,dual,primal=price(l,(byte_limit-n)//3)
    if fixed is not None:
        if fixed<0 or fixed>=l.shape[1] or n*(1+3*fixed)>byte_limit:raise ValueError('Infeasible fixed cache')
        k[:]=fixed;primal=float(l[:,fixed].sum(dtype=np.float64))
    stream=bytearray()
    for i,z in enumerate(k):
        stream.append(int(z)+16*int(m[i,z]))
        for word in w[i,s[i,z],:z]:stream.extend(int(word).to_bytes(3,'little'))
    assert len(stream)<=byte_limit
    return bytes(stream),dict(n=n,bytes=len(stream),objective=primal,lower=dual,zero=int((k==0).sum()),max_k=int(k.max()),
                            interior=int(((m[np.arange(n),k]>0)&(m[np.arange(n),k]<15)).sum()))

def parse(data,v):
    view=np.frombuffer(data,dtype=np.uint8)
    count=[];at=0
    while at<len(view):
        count.append(at);at+=1+3*int(view[at]&15)
    if at!=len(view) or not count:raise ValueError('Malformed stream')
    offset=np.asarray(count)
    h=view[offset]
    keep=np.arange(15)<(h&15)[:,None]
    start=(offset[:,None]+1+3*np.arange(15))[keep]
    word=np.zeros_like(keep,dtype=np.int64)
    word[keep]=view[start].astype(np.int64)+256*view[start+1].astype(np.int64)+65536*view[start+2].astype(np.int64)
    b=bits(v)
    ids=word%2**b
    if ids.max()>=v or ((np.diff(np.sort(np.where(keep,ids,v+np.arange(15)),axis=1),axis=1)==0)).any():raise ValueError('Invalid ID')
    return ids,word>>b,keep,(h>>4).copy()

@torch.no_grad()
def decode(code,p,E):
    """Return frozen teacher moments. code can be sliced along rows after parse()."""
    idx,q,mask,mix=[torch.as_tensor(z,device=E.device) for z in code]
    if len(idx)!=len(p):raise ValueError('Input alignment error')
    a,d=_mix(p,E,p@E,idx,q,mask)
    return a+d*(mix.float()[:,None]/15)

def loss(hidden,head,moment):
    """Mean soft-target cross entropy without materializing target probabilities. Fixed bias-free head."""
    if head.requires_grad:raise ValueError('Freeze the vocabulary head')
    return ((hidden@head.T).logsumexp(-1)-(hidden*moment.detach()).sum(-1)).mean()


def encode(logit_batches,head,bytes_per_position=12):
    """Encode an iterable of (frozen student logits, teacher logits), both [positions,V].
    Retains candidate records on CPU, never materializes all target distributions at once.
    """
    if head.requires_grad or head.dtype!=torch.float32 or head.ndim!=2:
        raise ValueError('Provide a detached float32 vocabulary matrix')
    records=[];n=0
    with torch.no_grad():
        for x,y in logit_batches:
            if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=len(head):
                raise ValueError('Logits must align with the shared token IDs')
            n+=len(x)
            records.append(candidates(x.float().softmax(-1),y.float().softmax(-1),head))
    if n==0:raise ValueError('There are no prediction positions')
    return pack(records,int(bytes_per_position*n))

def prepare(stream,frozen_logit_batches,head):
    """Yield dense d-dimensional moments locally in the same order as the input positions."""
    fields=parse(stream,len(head))
    i=0
    for x in frozen_logit_batches:
        if x.ndim!=2 or x.shape[1]!=len(head):raise ValueError('Invalid vocabulary')
        yield decode([v[i:i+len(x)] for v in fields],x.detach().float().softmax(-1),head)
        i+=len(x)
    if i!=len(fields[0]):raise ValueError('Missing input positions')

def add_center(stream,initial,teacher,decoded,byte_limit):
    """Trade rows for a shared hidden-space correction. Arguments are [n,d] CPU float32 moments."""
    if initial.shape!=decoded.shape or teacher.shape!=decoded.shape or decoded.ndim!=2:
        raise ValueError('Moment arrays disagree')
    n,d=decoded.shape
    if d%64 or initial.device.type!='cpu':raise ValueError('Use CPU moments with width a multiple of 64')
    cost=d//2+4*(d//64)
    parts=[];count=[];loc=0
    while loc<len(stream):
        k=stream[loc]&15;count.append(k)
        parts.append(stream[loc:loc+1+3*k]);loc+=1+3*k
    if len(parts)!=n or loc!=len(stream) or byte_limit<cost+n:raise ValueError('Bad stream or inadequate budget')
    benefit=(initial-teacher).square().sum(1)-(decoded-teacher).square().sum(1)
    ordered=sorted((i for i,k in enumerate(count) if k),key=lambda i:float(benefit[i])/count[i])
    available=byte_limit-len(stream)
    v=decoded.clone()
    for i in ordered:
        if available>=cost:break
        available+=3*count[i];parts[i]=bytes([240]);v[i]=initial[i]
    avg=(teacher-v).mean(0).view(-1,64)
    scale=(avg.abs().amax(1)/7).clamp_min(1.e-15)
    q=((avg/scale[:,None]).round()+7).byte().flatten()
    raw=(q[::2]+16*q[1::2]).numpy().tobytes()+scale.numpy().astype('<f4').tobytes()
    return raw+b''.join(parts)

def prepare_center(data,frozen_logit_batches,head):
    """Use only for streams produced by add_center, with the shared dimension and ordering."""
    d=head.shape[1];cost=d//2+4*(d//64)
    if d%64 or len(data)<=cost:raise ValueError('Invalid size')
    v=torch.from_numpy(np.frombuffer(data[:d//2],dtype=np.uint8).copy())
    scale=torch.from_numpy(np.frombuffer(data[d//2:cost],dtype='<f4').copy())
    if not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Bad scale')
    b=(torch.stack([v%16,v//16],1).reshape(-1,64).float()-7)*scale[:,None]
    shift=b.flatten().to(head.device)
    for moment in prepare(data[cost:],frozen_logit_batches,head):
        yield moment+shift

"""Self-contained CPU example. No model files or network access required."""
import sys
sys.path[:0]=['gpu','deps']
import torch
import tail_cache as tc
from pathlib import Path
from tempfile import TemporaryDirectory

def example():
    torch.manual_seed(28)
    torch.set_num_threads(1)
    batch=32;hidden=48;vocab=2048
    head=torch.randn(vocab,hidden)/hidden**.5
    base=torch.randn(128,hidden)
    student=base@head.T
    teacher=(base+.4*torch.randn_like(base))@head.T
    def source():
        return zip(student.split(batch),teacher.split(batch))
    data,info=tc.encode(source(),head,bytes_per_position=12)
    with TemporaryDirectory() as directory:
        path=Path(directory)/'teacher.cache'
        path.write_bytes(data)
        del teacher
        target=torch.cat(list(tc.prepare(path.read_bytes(),student.split(batch),head)))
    assert len(data)<=128*12
    # A fresh trainable module can consume the moments. The readout is fixed.
    layer=torch.nn.Linear(hidden,hidden,bias=False)
    torch.nn.init.zeros_(layer.weight)
    opt=torch.optim.SGD(layer.parameters(),lr=.05)
    losses=[]
    for _ in range(5):
        x=base+layer(base)
        loss=tc.loss(x,head,target)
        opt.zero_grad();loss.backward();opt.step()
        losses.append(float(loss.detach()))
    print('bytes',len(data),'score',info['objective'],'lower bound',info['lower'])
    print('training losses',losses)
    assert losses[-1]<losses[0]
if __name__=='__main__':example()

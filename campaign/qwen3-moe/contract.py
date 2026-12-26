"""Weight layout, examples and architecture contract for whole LM training."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time

import numpy as np


def read(data):
    data = Path(data)
    fields = (data / "spec.txt").read_text().split()
    assert len(fields)==11
    t, h, f, l, q, k, d, v, steps, warmup = map(int, fields[:-1])
    lr = float(fields[-1])
    assert q*d==h and q%k==0 and d%2==0 and steps>warmup and warmup>=1
    ids = np.fromfile(data/"ids.bin", "<i4").reshape(steps,t+1)
    assert ids.max()<v and ids.min()>=0
    assert len({row.tobytes() for row in ids})==steps
    shapes = {"emb":(v,h)}
    for i in range(l):
        layer = {"norm1":(h,), "q":(h,h), "k":(k*d,h), "v":(k*d,h),
                 "qnorm":(d,), "knorm":(d,), "o":(h,h), "norm2":(h,),
                 "gate":(f,h), "up":(f,h), "down":(h,f)}
        shapes.update({f'{i}.{name}':shape for name,shape in layer.items()})
    shapes.update({"norm":(h,), "head":(v,h)})
    params = sum(int(np.prod(s)) for s in shapes.values())
    return SimpleNamespace(t=t,h=h,f=f,l=l,q=q,k=k,d=d,v=v,steps=steps,
                           warmup=warmup,lr=lr,ids=ids,shapes=shapes,params=params)


def weights(data,cfg,filename='init.bin'):
    ptr = 0
    src = np.memmap(Path(data)/filename,dtype='<u2',mode='c')
    assert src.size==cfg.params
    for key, shape in cfg.shapes.items():
        n=int(np.prod(shape))
        yield key,src[ptr:ptr+n].reshape(shape)
        ptr+=n


def bf(x):
    u=np.asarray(x,np.float32).view(np.uint32)
    return ((u+0x7fff+((u>>16)&1))>>16).astype('<u2')


def initialize(root,cfg,fast=None):
    # Deterministic quantile table, normal(0,.02), written in bounded chunks.
    rng=np.random.Generator(np.random.PCG64(321147))
    quant=statistics.NormalDist(0,0.02).inv_cdf
    lut=bf([quant((i+0.5)/65536) for i in range(65536)])
    if fast:
        lut.tofile(root/'quantiles.bin')
        subprocess.run([str(fast.resolve()),str(root),str(root/'quantiles.bin')],check=True)
        assert (root/'init.bin').stat().st_size==cfg.params*2
        return
    with (root/'init.tmp').open('wb') as w:
        for key,shape in cfg.shapes.items():
            n=int(np.prod(shape))
            if len(shape)==1:
                np.full(n,16256,dtype='<u2').tofile(w)
            else:
                for pos in range(0,n,1<<23):
                    s=min(n-pos,1<<23)
                    lut[rng.integers(0,65536,s,dtype=np.uint16)].tofile(w)
        w.flush()
        os.fsync(w.fileno())
    assert (root/'init.tmp').stat().st_size==cfg.params*2
    os.replace(root/'init.tmp',root/'init.bin')


def make_examples(n, tokenizer):
    # Generated addition and subtraction text. Do not rely on downloads or user data.
    rng = np.random.Generator(np.random.PCG64(447))
    text=[]
    for i in range(n//6+200):
        a,b=map(int,rng.integers(20,10000,2))
        a,b=max(a,b),min(a,b)
        text.append(f'{a}+{b}={a+b}\n' if i%2==0 else f'{a}-{b}={a-b}\n')
    text=''.join(text)
    if tokenizer:
        from tokenizers import Tokenizer
        enc=Tokenizer.from_file(str(tokenizer))
        ids=enc.encode(text, add_special_tokens=False).ids
        assert enc.decode(ids)==text
        return ids[:n], 'Qwen3 tokenizer'
    # Explicit ASCII byte decomposition. The fallback intentionally avoids BPE merges.
    ids = [198 if ch=='\n' else ord(ch)-33 for ch in text]
    return ids[:n], 'byte decomposition of printable ASCII and line feeds, no BPE'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--tokens',type=int)
    p.add_argument('--steps',type=int,default=10)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--lr',type=float, default=.001)
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--fastinit',type=Path)
    a=p.parse_args()
    a.data.mkdir(exist_ok=False,parents=True)
    dims=(256,768,2,4,2,64,1024) if a.tiny else (4096,12288,36,32,8,128,151936)
    t=a.tokens or (64 if a.tiny else 512)
    (a.data/'spec.txt').write_text(' '.join(map(str,(t,*dims,a.steps,a.warmup,a.lr)))+'\n')
    ids,kind=make_examples(a.steps*(t+1),a.tokenizer if not a.tiny else None)
    np.array(ids,dtype='<i4').tofile(a.data/'ids.bin')
    cfg=read(a.data)
    start=time.monotonic()
    initialize(a.data,cfg,a.fastinit)
    init='normal-quantile-splitmix64-321147-v1' if a.fastinit else 'normal-quantile-321147'
    md=dict(name='tiny' if a.tiny else 'Qwen3-8B',params=cfg.params,init=init,
            seconds=time.monotonic()-start,tokenization=kind,corpus='generated arithmetic equations',
            ids_sha256=hashlib.sha256((a.data/'ids.bin').read_bytes()).hexdigest())
    (a.data/'manifest.json').write_text(json.dumps(md))
    print(json.dumps(md))

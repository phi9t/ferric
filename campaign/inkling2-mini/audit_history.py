"""Numerical qualification only. Native CUDA kernels vs independent FP64 JAX autodiff."""
import ctypes as c
import json
import math
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j

jax.config.update("jax_enable_x64",True)
cuda=c.CDLL("libcudart.so.12")
lib=c.CDLL(sys.argv[1])
ptr=c.c_void_p
lib.history_step.argtypes=[c.c_int]*4+[ptr]*11
cuda.cudaMalloc.argtypes=[c.POINTER(ptr),c.c_size_t]
cuda.cudaMemcpy.argtypes=[ptr,ptr,c.c_size_t,c.c_int]

def ok(code):
    if code:raise RuntimeError(f"CUDA status {code}")

def relative(ref,x):
    ref,x=np.asarray(ref,dtype=np.float64),np.asarray(x,dtype=np.float64)
    assert ref.shape==x.shape and np.isfinite(ref).all() and np.isfinite(x).all()
    return float(np.linalg.norm(ref-x)/max(np.linalg.norm(ref),np.linalg.norm(x),1e-12))

def oracle(x,q):
    z=x*jax.lax.rsqrt(j.mean(x*x,axis=-1,keepdims=True)+1e-6)
    p=jax.nn.softmax(j.einsum("nh,tbh->tnb",q,z)/math.sqrt(x.shape[-1]),axis=-1)
    return j.einsum("tnb,tbh->tnh",p,z)

def trial(shape,seed):
    t,b,n,h=shape
    rng=np.random.default_rng(seed)
    allocated=[]
    stream=ptr()
    ok(cuda.cudaStreamCreateWithFlags(c.byref(stream),1))
    def allocate(shape):
        p=ptr()
        ok(cuda.cudaMalloc(c.byref(p),math.prod(shape)*4))
        allocated.append(p)
        return p
    xs=(t,b,h);qs=(n,h);ys=(t,n,h)
    try:
        args=[allocate(s) for s in (xs,qs,ys,xs,(t,b),(t,n,b),(t,n,b),ys,xs,qs)]
        def execute(x,q,g):
            for p,host in zip(args[:3],(x,q,g),strict=True):
                ok(cuda.cudaMemcpy(p,ptr(host.ctypes.data),host.nbytes,1))
            ok(lib.history_step(*shape,*args,stream))
            ok(cuda.cudaStreamSynchronize(stream))
            out=[]
            for p,s in zip(args[-3:],(ys,xs,qs),strict=True):
                host=np.empty(s,np.float32)
                ok(cuda.cudaMemcpy(ptr(host.ctypes.data),p,host.nbytes,2))
                out.append(host)
            return out
        q=rng.standard_normal(qs,dtype=np.float32)
        qref=q.astype(np.float64)
        state0=q.copy()
        errors=[]
        for step in range(4):
            x=rng.standard_normal(xs,dtype=np.float32)
            if step==2:x[0,0]=0
            g=rng.standard_normal(ys,dtype=np.float32)
            y,back=jax.vjp(oracle,j.asarray(x,dtype=j.float64),j.asarray(qref))
            dx,dq=back(j.asarray(g,dtype=j.float64))
            out=execute(x,q,g)
            repeat=execute(x,q,g)
            assert all(np.array_equal(a,b) for a,b in zip(out,repeat,strict=True))
            q=q-np.float32(.001)*out[2]
            qref=qref-.001*np.asarray(dq)
            errors.append(dict(output=relative(y,out[0]),dx=relative(dx,out[1]),
                               dq=relative(dq,out[2]),state=relative(qref,q),
                               update=relative(qref-state0,q-state0)))
        return dict(shape=shape,exact_repeat=True,errors=errors)
    finally:
        for p in allocated:ok(cuda.cudaFree(p))
        ok(cuda.cudaStreamDestroy(stream))

results=[trial(shape,234+i) for i,shape in enumerate([(7,1,1,63),(13,3,4,64),(9,2,4,2304),(9,5,3,2304),(9,5,1,2304)])]
worst={name:max(row[name] for case in results for row in case["errors"]) for name in results[0]["errors"][0]}
passed=all(v<=.02 for v in worst.values())
Path(sys.argv[2]).write_text(json.dumps(dict(scope="history attention core only, no causal LM",cases=results,worst=worst,passed=passed),allow_nan=False))
print("history attention",worst,passed)
assert passed

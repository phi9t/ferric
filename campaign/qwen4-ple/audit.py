import argparse,ctypes as ct,json,pathlib
import numpy as np
import jax,jax.numpy as j
jax.config.update("jax_enable_x64",True)
def ref(x,table,wk,wv,nk,nq,nc,wc,ids,T,H,C,N,K,dil):
 def norm(x,w):
  a=x.reshape(T,C,H);return (a*jax.lax.rsqrt(j.mean(a*a,axis=-1,keepdims=True)+1e-6)).reshape(T,C*H)*(1+w)
 e=table[ids].reshape(T,-1);key=norm(e@wk.T,nk).reshape(T,C,H);query=norm(x,nq).reshape(T,C,H);val=e@wv.T
 raw=j.sum(key*query,axis=-1,keepdims=True)/(H**.5);gate=jax.nn.sigmoid(j.sign(raw)*j.sqrt(j.maximum(j.abs(raw),1e-6)))
 gated=(gate*val[:,None,:]).reshape(T,C*H);n=norm(gated,nc);z=j.zeros_like(n)
 for k in range(K):
  d=(K-1-k)*dil
  if d<T:z=z+j.pad(n[:T-d],((d,0),(0,0)))*wc[:,k]
 return gated+jax.nn.silu(z)
def rel(a,b):
 a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);assert np.isfinite(a).all() and np.isfinite(b).all()
 return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-12))
def main():
 ap=argparse.ArgumentParser();ap.add_argument("lib");ap.add_argument("out",type=pathlib.Path);a=ap.parse_args()
 fn=ct.CDLL(a.lib).ferric_ple_test;P=ct.POINTER(ct.c_float);I=ct.POINTER(ct.c_int);PP=ct.POINTER(P);fn.argtypes=[ct.c_int]*8+[PP,I,P,P,PP];fn.restype=ct.c_int
 def call(sh,arr,ids,dy):
  arr=[np.ascontiguousarray(v,np.float32) for v in arr];out=np.empty_like(arr[0]);grad=[np.empty_like(v) for v in arr]
  po=(P*len(arr))(*[v.ctypes.data_as(P) for v in arr]);go=(P*len(grad))(*[v.ctypes.data_as(P) for v in grad])
  rc=fn(*sh,po,ids.ctypes.data_as(I),dy.ctypes.data_as(P),out.ctypes.data_as(P),go);assert rc==0
  return out,grad
 rng=np.random.default_rng(20261226);rand=lambda *sh:rng.normal(0,.2,size=sh).astype(np.float32);results=[]
 for sh in [(7,8,4,4,3,9,3,2),(13,16,4,6,4,17,4,3),(4,8,2,2,4,5,5,2)]:
  T,H,C,N,E,U,K,dil=sh;m=C*H;init=[rand(U,E),rand(m,N*E),rand(H,N*E),rand(m),rand(m),rand(m),rand(m,K)];w=[v.copy() for v in init];gold=[v.astype(np.float64) for v in init];rows=[]
  for i in range(4):
   ids=rng.integers(0,U,size=T*N).astype(np.int32);x=rand(T,m);dy=rand(T,m)
   def oracle(ws):
    y,pull=jax.vjp(lambda *z:ref(*z,ids,T,H,C,N,K,dil),*[j.asarray(v,j.float64) for v in [x,*ws]])
    return y,pull(j.asarray(dy,j.float64))
   y,g=oracle(w);_,gg=oracle(gold);out,grad=call(sh,[x,*w],ids,dy);repeat,rg=call(sh,[x,*w],ids,dy)
   w=[v-.02*b for v,b in zip(w,grad[1:],strict=True)];gold=[v-.02*np.asarray(b) for v,b in zip(gold,gg[1:],strict=True)]
   row=dict(step=i,forward=rel(out,y),gradient=max(rel(v,b) for v,b in zip(grad,g,strict=True)),state=max(rel(v,b) for v,b in zip(w,gold,strict=True)),cumulative_update=max(rel(v-z,b-z) for v,b,z in zip(w,gold,init,strict=True)),repeat=max(rel(out,repeat),*[rel(v,b) for v,b in zip(grad,rg,strict=True)]))
   print(sh,row,flush=True);rows.append(row)
  results.append(dict(shape=sh,rows=rows))
 r=dict(scope="native CUDA/cuBLAS compact Qwen4 PLE forward and explicit VJP; development only; caller-owned device tensors, temporary tape allocated in prototype",cases=results)
 r["qualified"]=all(max(v["forward"],v["gradient"],v["state"],v["cumulative_update"])<=.02 and v["repeat"]==0 for c in results for v in c["rows"])
 a.out.write_text(json.dumps(r));print(r["qualified"],flush=True);assert r["qualified"]
if __name__=="__main__":main()

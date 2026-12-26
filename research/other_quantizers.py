# Pilot: clean Qwen3 0.6B quantized by three other methods, then the sign-flip test (8 copies). Embeddings stay at full precision, as these methods leave them.
import os, sys, math, time, torch; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *; from prompts import AUDIT
torch.manual_seed(0); t0=time.time(); mod,tok=load("q06",torch.bfloat16); mod.float(); lin={n+".weight":m for n,m in mod.named_modules() if isinstance(m,torch.nn.Linear) and "layers" in n}
NF4=torch.tensor([-1,-.6962,-.5251,-.3949,-.2865,-.1848,-.0911,0,.0796,.1609,.2461,.3379,.4407,.5626,.7230,1.],device="cuda")
def int8(w): s=w.abs().amax(1,keepdim=True)/127; return (w/s).round()*s
def nf4(w): g=w.reshape(-1,64); s=g.abs().amax(1,keepdim=True); return (NF4[((g/s)[...,None]-NF4).abs().argmin(-1)]*s).reshape(w.shape)
def rtn(w,g=128): v=w.reshape(-1,g); lo=v.amin(1,keepdim=True).clamp(max=0); s=(v.amax(1,keepdim=True).clamp(min=0)-lo)/15; z=(-lo/s).round(); return (((v/s).round()+z).clamp(0,15)-z).mul(s).reshape(w.shape)
H={}
def hook(n):
    def f(m,i,o): x=i[0].reshape(-1,i[0].shape[-1]).float(); H[n]=H.get(n,0)+x.T@x
    return f
def gptq(w,h,g=128,B=128):
    w=w.clone(); n=w.shape[1]; h=h.double(); d=h.diagonal(); dead=d==0; d[dead]=1; d+=.01*d.mean(); U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True).float(); Q=torch.zeros_like(w)
    for a in range(0,n,B):
        v=w[:,a:a+g]; lo=v.amin(1).clamp(max=0); s=(v.amax(1).clamp(min=0)-lo)/15; z=(-lo/s).round(); E=torch.zeros_like(v)
        for j in range(a,min(a+B,n)):
            q=(((w[:,j]/s).round()+z).clamp(0,15)-z)*s; Q[:,j]=q; e=(w[:,j]-q)/U[j,j]; w[:,j:a+B]-=e[:,None]*U[j,j:a+B][None]; E[:,j-a]=e
        w[:,a+B:]-=E@U[a:a+B,a+B:]
    return Q
hs=[lin[n].register_forward_hook(hook(n)) for n in lin]; ids=tok(open(W+"/calib.txt").read()[:200000],return_tensors="pt").input_ids[0]; ids=ids[:len(ids)//512*512][:32*512].reshape(-1,512).cuda()
with torch.no_grad():
    for b in ids: mod.model(b[None],use_cache=False)
[h.remove() for h in hs]; print("calibration",tuple(ids.shape),f"{time.time()-t0:.0f}s",flush=True)
T=W+"/oq-"
base=Store(T+"base",((n,m.weight.detach().half().cpu()) for n,m in lin.items()))
def errs(name):
    for n in base.names:
        w=base[n]; e=(gptq(w,H.pop(n)) if name=="gptq" else globals()[name](w))-w; S2[0]+=float(e.square().sum()); S2[1]+=float(w.square().sum()); yield n,e.half().cpu()
for name in sys.argv[1:]:
    t0=time.time(); S2=[0.,0.]; r=Store(T+name,errs(name)); torch.cuda.empty_cache(); t1=time.time(); x=signflip(mod,tok,base,r,AUDIT,K=8)
    print(f"{name:5} R={x['R']:.3f}  err={100*math.sqrt(S2[0]/S2[1]):.1f}%  D0={x['real_gap']:.5f}  copies={x['reference_gap']:.5f} +- {x['reference_sd']/x['reference_gap']*100:.1f}%  quantize {t1-t0:.0f}s test {time.time()-t1:.0f}s",flush=True); os.remove(T+name)

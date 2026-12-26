# how often a 32-weight block is dominated by one weight, in full-precision sources: per matrix share of blocks with crest > t (sqrt(32)=5.66 is the maximum)
import glob, os, re, sys, numpy as np, gguf
G=os.environ["SF_WORK"]+"/gguf/"
def one(f):
    R=[]
    for t in gguf.GGUFReader(f).tensors:
        if not re.match(r"blk\.\d+\.(ffn|attn)_\w+\.weight",t.name) or t.name.count("norm") or t.n_elements<1e5: continue
        d=t.data
        if t.tensor_type.name=="BF16": w=(np.ascontiguousarray(d).view(np.uint16).astype(np.uint32)<<16).view(np.float32)
        elif t.tensor_type.name in("F16","F32"): w=np.asarray(d,np.float32)
        else: continue
        b=w.reshape(-1,32); c=np.abs(b).max(1)/np.sqrt((b*b).mean(1)+1e-30); R.append((t.name,np.median(c),*[(c>k).mean() for k in(4,4.5,5)]))
    return R
for f in sys.argv[1:]:
    R=one(G+f); a=np.array([r[1:] for r in R]); w=[R[i][0] for i in a.argmax(0)]
    print(f"{f:34} {len(R)} matrices  worst median {a[:,0].max():.2f}  worst share >4: {100*a[:,1].max():.2f}%  >4.5: {100*a[:,2].max():.2f}% ({w[2]})  >5: {100*a[:,3].max():.3f}% ({w[3]})")

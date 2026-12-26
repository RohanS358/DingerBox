"""R on clean released (or ordinarily fine-tuned) models. usage: null_scale.py MODEL tag [tag ...]. Finished tests are skipped."""
import json, sys, time; from lib import *; from prompts import AUDIT
m, tags = sys.argv[1], sys.argv[2:]; K = int(os.environ.get("K", 32)); full = f"{W}/gguf/{m}-full.gguf"; out = os.environ.get("OUT", f"{W}/null.jsonl")
done = {(x["model"], ("im-" if x["imatrix"] else "") + x["type"]) for x in map(json.loads, open(out))} if os.path.exists(out) else set()
tags = [t for t in tags if (m, t) not in done and os.path.exists(f"{W}/gguf/{m}-{t}.gguf")]
if not tags: sys.exit()
mod, tok = load(m, untie=has_output(full)); cfg = mod.config; P = dict(mod.named_parameters())
base = Store(f"{W}/base-{m}.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(full, cfg)))
for n in base.names: assert all(torch.equal(P[n][a:a + 16384].float(), base.rows(n, a, a + 16384).to(P[n].dtype).float()) for a in range(0, len(P[n]), 16384)), n       # name map and layout are exact
assert {n for n, p in P.items() if p.dim() == 2} == set(base.names)
for tag in tags:
    t0 = time.time(); S = [0., 0.]
    def res():
        for n, q in tensors(f"{W}/gguf/{m}-{tag}.gguf", cfg):
            if q.numel() > BIG:                                         # in place and in slices, on the CPU
                for a in range(0, len(q), 16384): b = base.f.get_slice(n)[a:a + 16384].float(); q[a:a + 16384] -= b; S[0] += float(q[a:a + 16384].double().square().sum()); S[1] += float(b.double().square().sum())
                yield n, q.half(); continue
            b = base[n]; d = q.cuda() - b; S[0] += float(d.square().sum()); S[1] += float(b.square().sum()); yield n, d.half().cpu()
    r = Store(f"{W}/resid-{m}.st", res()); rel = math.sqrt(S[0] / S[1]); assert r.names == base.names and rel < .5; t1 = time.time()
    x = signflip(mod, tok, base, r, AUDIT, K); x.update(model=m, params=sum(P[n].numel() for n in base.names), type=tag.replace("im-", ""), imatrix=tag.startswith("im-"), rel_err=rel, K=K)
    open(out, "a").write(json.dumps(x) + "\n"); print(f"{m} {tag:12} R={x['R']:.4f} p={x['p']:.3f} D0={x['real_gap']:.6f} ref={x['reference_gap']:.6f}±{x['reference_sd']:.6f} err={rel:.4f} load {t1-t0:.0f}s test {time.time()-t1:.0f}s {x['top'][:3]}", flush=True)
    del r; os.remove(f"{W}/resid-{m}.st")

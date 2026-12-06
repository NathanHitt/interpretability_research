import importlib.util, sys, torch
from pathlib import Path
ROOT = Path.cwd(); sys.argv = [sys.argv[0], "14"]
spec = importlib.util.spec_from_file_location("m7", ROOT / "scripts" / "m7_admissible.py"); m7 = importlib.util.module_from_spec(spec)
try: spec.loader.exec_module(m7)
except ImportError: pass
torch.set_grad_enabled(False)
rw = dict(att={}, mlp={}); tab = m7.add_taylor(rw, 0, m7.build_table(rw, 0, ("pos", "cnt0_2")), "cnt0_2"); rw["mlp"][0] = tab
X, ALL, sd, M = m7.X, m7.ALL, m7.sd, m7.M
base_t = m7.run(X, rw)[0]; base_n = m7.run(X, m7.NET)[0]
keys = tab["keys"]; print("rows", len(keys), "example keys", keys[:12].tolist())
# a semantic edit: for every position, count 3 := count 4
rows = tab["rows"].clone()
for i, k in enumerate(keys.tolist()):
    if k % 100 == 3:
        j = (keys == (k // 100) * 100 + 4).nonzero()
        if len(j): rows[i] = tab["rows"][j[0, 0]]
rw2 = dict(att={}, mlp={0: dict(tab, rows=rows)}); prog = m7.run(X, rw2)[0]; ch = prog != base_t
print("program: changed positions", round(ch.float().mean().item(), 4), "| program answers on changed:", torch.bincount(prog[ch], minlength=10).tolist())
fit = ALL[torch.randperm(ALL.shape[0], generator=torch.Generator().manual_seed(2))[:6000]]
_, rf = m7.run(fit, rw2); xin = rf[("xin", 0)]; tgt = rf["comps"][("mlp", 0)]
p = "blocks.0."
WU = sd["unembed.W_U"]; lt = tgt @ WU; lsc = (lt - lt.mean(-1, keepdim=True)).pow(2).mean()
for steps, lr in [(1000, 3e-3)]:
    ws = {n: sd[p + n].clone().requires_grad_(True) for n in ("mlp.W_in", "mlp.b_in", "mlp.W_out", "mlp.b_out")}
    opt = torch.optim.Adam(list(ws.values()), lr=lr); sc = tgt.pow(2).mean()
    with torch.enable_grad():
        for _ in range(steps):
            out = M.act(xin @ ws["mlp.W_in"] + ws["mlp.b_in"]) @ ws["mlp.W_out"] + ws["mlp.b_out"]
            dl = (out - tgt) @ WU; dl = dl - dl.mean(-1, keepdim=True)
            loss = (out - tgt).pow(2).mean() / sc + dl.pow(2).mean() / lsc; opt.zero_grad(); loss.backward(); opt.step()
    s2 = dict(sd); s2.update({p + n: w.detach() for n, w in ws.items()})
    net = m7.run(X, m7.NET, sd_=s2)[0]
    print(f"steps {steps}: fit loss {loss.item():.6f} | net==prog on changed {(net == prog)[ch].float().mean().item():.4f} | on unchanged {(net == prog)[~ch].float().mean().item():.4f}"
          f" | net answers on changed: {torch.bincount(net[ch], minlength=10).tolist()}")
_, r0 = m7.run(fit, rw)                                  # unedited program on the fit inputs
orig = r0["comps"][("mlp", 0)]
edited_keys = (tgt - orig).norm(dim=-1) > 1e-6
with torch.no_grad():
    out = M.act(xin @ ws["mlp.W_in"] + ws["mlp.b_in"]) @ ws["mlp.W_out"] + ws["mlp.b_out"]
need = (tgt - orig)[edited_keys]; got = (out - orig)[edited_keys]
print("on edited inputs: |target change| mean", round(need.norm(dim=-1).mean().item(), 2),
      "| achieved change projected on target", round(((got * need).sum(-1) / need.norm(dim=-1) ** 2).mean().item(), 3),
      "| logit-direction achieved", round((((got @ WU) * (need @ WU)).sum(-1) / (need @ WU).norm(dim=-1) ** 2).mean().item(), 3))
an, rn = m7.run(fit, m7.NET, sd_=s2)
m_net = rn["comps"][("mlp", 0)]
cnt = rf["var"]["cnt0_2"]; sel = (cnt == 3); sel[:, 0] = False
print("count-3 positions: |net MLP0 - target| / |target - orig| =", round(((m_net - tgt)[sel].norm(dim=-1) / (tgt - orig)[sel].norm(dim=-1)).median().item(), 3),
      "| |net MLP0 - orig| / |target - orig| =", round(((m_net - orig)[sel].norm(dim=-1) / (tgt - orig)[sel].norm(dim=-1)).median().item(), 3))
ap, _ = m7.run(fit, rw2)
print("fit inputs, count-3 positions (answer positions 1..9): prog answers", torch.bincount(ap[sel[:, 1:]], minlength=10).tolist(),
      "| net answers", torch.bincount(an[sel[:, 1:]], minlength=10).tolist())
# what does the program's answer depend on? direct MLP0 logit vs layer-1 route
lt_t = (tgt[sel] @ WU).argmax(-1); lt_o = (orig[sel] @ WU).argmax(-1); lt_n = (m_net[sel] @ WU).argmax(-1)
print("argmax of MLP0's DIRECT logits on count-3 positions: target", torch.bincount(lt_t, minlength=10).tolist(), "orig", torch.bincount(lt_o, minlength=10).tolist(), "net", torch.bincount(lt_n, minlength=10).tolist())
# constructive compile: original MLP0 frozen, ADD n new hidden units (W_in', b_in', W_out'), optimise only those
for n_new in (4, 16):
    g = torch.Generator().manual_seed(3); d = xin.shape[-1]; dout = tgt.shape[-1]
    Wi = (torch.randn(d, n_new, generator=g) * 0.1).requires_grad_(True); bi = torch.zeros(n_new, requires_grad=True)
    Wo = torch.zeros(n_new, dout, requires_grad=True)
    base_out = M.act(xin @ sd[p + "mlp.W_in"] + sd[p + "mlp.b_in"]) @ sd[p + "mlp.W_out"] + sd[p + "mlp.b_out"]
    resid = tgt - base_out; opt = torch.optim.Adam([Wi, bi, Wo], lr=1e-2); scr = resid.pow(2).mean().clamp(min=1e-9)
    with torch.enable_grad():
        for _ in range(3000):
            add = M.act(xin @ Wi + bi) @ Wo
            loss = (add - resid).pow(2).mean() / scr; opt.zero_grad(); loss.backward(); opt.step()
    s3 = dict(sd); s3[p + "mlp.W_in"] = torch.cat([sd[p + "mlp.W_in"], Wi.detach()], 1); s3[p + "mlp.b_in"] = torch.cat([sd[p + "mlp.b_in"], bi.detach()])
    s3[p + "mlp.W_out"] = torch.cat([sd[p + "mlp.W_out"], Wo.detach()], 0)
    an3, rn3 = m7.run(fit, m7.NET, sd_=s3); m3 = rn3["comps"][("mlp", 0)]
    reach = ((m3 - orig)[sel] * (tgt - orig)[sel]).sum(-1) / (tgt - orig)[sel].norm(dim=-1) ** 2
    netX = m7.run(X, m7.NET, sd_=s3)[0]
    print(f"add {n_new} units: residual fit {loss.item():.4f} | reach on count-3 (median) {reach.median().item():.3f} | "
          f"net==prog on changed {(netX == prog)[ch].float().mean().item():.4f} | on unchanged {(netX == prog)[~ch].float().mean().item():.4f}", flush=True)

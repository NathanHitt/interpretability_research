"""V1 diagnostic (case 24): under the value intervention a1 = b (L0H0's token-path component set to b's vector at all
positions), which network components push the answer away from b? Direct logit attribution of every component to the
answer margin (logit of the network's answer minus logit of b), on positions whose token is not b."""
import importlib.util, sys, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("rp", ROOT / "scripts" / "repair_v1.py")
rp = importlib.util.module_from_spec(spec); sys.argv = [sys.argv[0], "24"]; spec.loader.exec_module(rp)
torch.set_grad_enabled(False)
c, sd, cfgm, toks = rp.i5.setup("24"); toks = toks[:2000]
R = rp.PathRelevance(sd, cfgm, toks)
b = c.token_map.index("b")
vec = (sd["embed.W_E"][b] @ sd["blocks.0.attn.W_V"][0] @ sd["blocks.0.attn.W_O"][0]).view(1, 1, -1)
ans, caches = rp.network_answers(R, toks, ("value", "attn_output-0-0-wte", vec))
# rebuild the intervened components to attribute: embeddings, each head output (L0H0 = its modified output), MLPs
M, WU = R.M, sd["unembed.W_U"]
x = M.embed(toks); comps = {"token emb": sd["embed.W_E"][toks], "pos emb": sd["pos_embed.W_pos"][: toks.shape[1]].expand(toks.shape[0], -1, -1)}
for l in range(R.L):
    hs = []
    for h in range(R.H):
        A, o = R._head(l, h, x, x, x); hs.append(o)
    ho = torch.stack(hs, 2)
    if l == 0:
        cur = rp.comp_net(R, "attn_output-0-0-wte", dict(toks=toks, A={0: torch.stack([R._head(0, h, x, x, x)[0] for h in range(R.H)], 1)}, mlp={}))
        ho[:, :, 0] += vec - cur
    for h in range(R.H):
        comps[f"L{l}H{h}"] = ho[:, :, h]
    xm = x + ho.sum(2) + sd[f"blocks.{l}.attn.b_O"]
    m = R._mlp(l, xm); comps[f"MLP{l}"] = m
    x = xm + m
outv = torch.tensor([c.token_map.index(v) if v in c.token_map else 0 for v in c.out_values]) if False else None
logits_full = M.logits(x)[:, 1:]
pos_mask = (toks[:, 1:] != b)
a_idx = logits_full.argmax(-1)
res = {}
for k, v in comps.items():
    dl = (v @ WU)[:, 1:]                                     # [B, T-1, n_out]
    margin = dl.gather(-1, a_idx.unsqueeze(-1)).squeeze(-1) - dl[..., c.out_values.index("b")]
    res[k] = round(margin[pos_mask].mean().item(), 2)
print("network answer distribution under a1=b (positions with token != b):",
      {c.out_values[i]: int((a_idx[pos_mask] == i).sum()) for i in range(len(c.out_values))})
print("mean contribution to (answer logit - b logit), by component:", json.dumps(dict(sorted(res.items(), key=lambda kv: -abs(kv[1])))))

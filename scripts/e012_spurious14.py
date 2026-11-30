"""E012b: why does the decompiler's case-14 program depend on heads the network ignores (L0H3, L1H3)?

Measures (all 3^9 inputs):
 A. flip rates under single-head swaps (2 donors): network vs network; program vs program.
 B. network decomposition of L1H3's output by SOURCE of its value input (embeddings, each layer-0 head, MLP0, biases):
    exact here (no LayerNorm). Reported as variance across inputs of the class-centred logit contribution
    (W_U applied directly). If the MLP0-sourced part varies much more than L1H3's total, the parts cancel in the network.
 C. the program's L1H3 output (value path = MLP0 only, attention from L0H3 only): same variance measure.
 D. attention patterns of L1H3 (network vs program), averaged over inputs and on one example.
Writes runs/E012/spurious14.json and writeup/fig_spurious_data.pt (for the figure).
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec)
sys.argv = sys.argv[:1]
spec.loader.exec_module(lb)
i5 = lb.i5
torch.set_grad_enabled(False)


def cvar(z):
    """variance across inputs of class-centred logits, summed over classes, mean over answer positions."""
    z = z - z.mean(-1, keepdim=True)
    return z[:, 1:].var(0).sum(-1).mean().item()


def main():
    c, sd, cfg, toks = i5.setup("14")
    M = lb.TLForward(sd, cfg)
    N = toks.shape[0]
    hooked, oa, meta, src = lb.load_program("14")
    P = lb.ProgramRunner(hooked, oa, meta)
    allh = sorted((l, h) for l in range(M.L) for h in range(M.H))
    clean = i5.clean_head_outputs(M, toks)
    mean_out = [o.mean(0, keepdim=True) for o in clean]
    net_clean = i5.answers(M, toks, set(allh), mean_out)
    prog_clean = torch.cat([P.answers(toks[i:i + 2048])[0] for i in range(0, N, 2048)])
    g = torch.Generator().manual_seed(1)
    perms = [torch.randperm(N, generator=g) for _ in range(2)]
    res = dict(program=src, flips={})
    # A. self-flip rates
    for (l, h) in [(0, 0), (0, 3), (1, 3), (0, 1), (1, 0)]:
        nf, pf, only_p, prog_wrong_after = [], [], [], []
        for p in perms:
            net = i5.answers(M, toks, set(allh), mean_out, (l, h, "swap", p, clean))
            outs = []
            for i in range(0, N, 2048):
                idx = torch.arange(i, min(i + 2048, N))
                _, donor = P.answers(toks[p[idx]], record=True)
                outs.append(P.answers(toks[idx], patch=(l, h, donor))[0])
            prog = torch.cat(outs) if (l, h) in {(0, 0), (0, 3), (1, 3)} else prog_clean
            n_fl, p_fl = (net != net_clean).any(-1), (prog != prog_clean).any(-1)
            nf.append(n_fl.float().mean().item()); pf.append(p_fl.float().mean().item())
            only_p.append((p_fl & ~n_fl).float().mean().item())
            prog_wrong_after.append(((prog != net).any(-1) & ~(prog_clean != net_clean).any(-1)).float().mean().item())
        res["flips"][f"L{l}H{h}"] = dict(network=round(sum(nf) / 2, 4), program=round(sum(pf) / 2, 4),
                                         program_only=round(sum(only_p) / 2, 4),
                                         newly_wrong=round(sum(prog_wrong_after) / 2, 4))
    # B. network decomposition of L1H3 by value source
    x0 = M.embed(toks)
    p0, p1 = "blocks.0.", "blocks.1."
    sources = {"token emb": sd["embed.W_E"][toks], "position emb": sd["pos_embed.W_pos"][: toks.shape[1]].expand(N, -1, -1)}
    for h in range(M.H):
        sources[f"L0H{h}"] = clean[0][:, :, h]
    xm = x0 + clean[0].sum(2) + sd[p0 + "attn.b_O"]
    mlp0 = M.act(xm @ sd[p0 + "mlp.W_in"] + sd[p0 + "mlp.b_in"]) @ sd[p0 + "mlp.W_out"] + sd[p0 + "mlp.b_out"]
    sources["MLP0"] = mlp0
    sources["L0 attn bias"] = sd[p0 + "attn.b_O"].expand(N, toks.shape[1], -1)
    x1 = xm + mlp0
    T = x1.shape[1]
    q = torch.einsum("bpd,de->bpe", x1, sd[p1 + "attn.W_Q"][3]) + sd[p1 + "attn.b_Q"][3]
    k = torch.einsum("bpd,de->bpe", x1, sd[p1 + "attn.W_K"][3]) + sd[p1 + "attn.b_K"][3]
    s = torch.einsum("bqe,bke->bqk", q, k) / math.sqrt(cfg["d_head"])
    if M.causal:
        s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    A_net = s.softmax(-1)
    WV, WO, WU = sd[p1 + "attn.W_V"][3], sd[p1 + "attn.W_O"][3], sd["unembed.W_U"]

    def through_head(src_act):
        return torch.einsum("bqk,bke->bqe", A_net, src_act @ WV) @ WO

    contrib = {name: through_head(a) @ WU for name, a in sources.items()}
    contrib["value bias"] = (sd[p1 + "attn.b_V"][3] @ WO @ WU).expand(N, T, -1)
    total = sum(contrib.values())
    ref = clean[1][:, :, 3] @ WU
    err = ((total - ref).norm() / ref.norm()).item()
    assert err < 1e-4, f"decomposition must be exact (rel err {err})"
    res["decomposition_rel_error"] = err
    res["network_L1H3_logit_variance"] = {"TOTAL": round(cvar(total), 4),
                                          **{k_: round(cvar(v), 4) for k_, v in contrib.items()}}
    res["network_mlp0_direct_logit_variance"] = round(cvar(mlp0 @ WU), 4)
    # C. program's L1H3 output and attention
    W_lm = hooked.model.lm_head.weight[torch.tensor(meta["out_idx_to_id"])]
    outs, att = [], []
    for i in range(0, N, 2048):
        _, rec = P.answers(toks[i:i + 2048], record=True)
        a = rec["attn_output-1-3-mlp-0"]
        outs.append((a - a.mean(-1, keepdim=True)) @ W_lm.T)
        att.append(P.hk.activations["attn_weights-1"][:, 3].clone())
    prog_l1h3 = torch.cat(outs)[:, :T]
    A_prog = torch.cat(att)[:, :T, :T]
    res["program_L1H3_logit_variance"] = round(cvar(prog_l1h3), 4)
    # D. attention summaries
    ent = lambda A: (-(A.clamp_min(1e-12)).log().mul(A).sum(-1))[:, 1:].mean().item()
    res["attention"] = dict(network_mean_entropy=round(ent(A_net), 3), program_mean_entropy=round(ent(A_prog), 3),
                            network_input_std=round(A_net.std(0).mean().item(), 4),
                            program_input_std=round(A_prog.std(0).mean().item(), 4))
    ex = 1234
    res["example_input"] = [c.token_map[t] for t in toks[ex].tolist()]
    out = ROOT / "runs" / "E012"
    json.dump(res, open(out / "spurious14.json", "w"), indent=1)
    torch.save(dict(A_net_mean=A_net.mean(0), A_prog_mean=A_prog.mean(0), A_net_ex=A_net[ex], A_prog_ex=A_prog[ex],
                    example=res["example_input"], var=res["network_L1H3_logit_variance"],
                    prog_var=res["program_L1H3_logit_variance"], flips=res["flips"]),
               ROOT / "writeup" / "fig_spurious_data.pt")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

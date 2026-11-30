"""E012d: for a spurious program head (l,h): its attention in the network vs in the program (share on BOS / on self /
elsewhere, mean over inputs) and the spread of the logit contribution of each route feeding the output (program logits in
network units via the conversion temperature). usage: e012_attn_routes.py <model> <layer> <head>"""
import importlib.util, json, math, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lb", ROOT / "scripts" / "e012_levelB.py")
lb = importlib.util.module_from_spec(spec); argv = sys.argv[1:]; sys.argv = sys.argv[:1]; spec.loader.exec_module(lb); i5 = lb.i5
torch.set_grad_enabled(False)
name, L, H = argv[0], int(argv[1]), int(argv[2])
c, sd, cfg, toks = i5.setup(name); M = lb.TLForward(sd, cfg)
toks = toks[torch.randperm(toks.shape[0], generator=torch.Generator().manual_seed(0))[:4000]]
hooked, oa, meta, src = lb.load_program(name); P = lb.ProgramRunner(hooked, oa, meta)
T = toks.shape[1]; TEMP = meta["temperature"]
x = M.embed(toks); routes_net = {}
for l in range(L + 1):
    if l == L:
        p = f"blocks.{l}."
        q = x @ sd[p + "attn.W_Q"][H] + sd[p + "attn.b_Q"][H]; k = x @ sd[p + "attn.W_K"][H] + sd[p + "attn.b_K"][H]
        s = q @ k.transpose(-1, -2) / math.sqrt(cfg["d_head"])
        if M.causal: s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        A_net = s.softmax(-1)
    x = M.finish_layer(l, x, M.heads(l, x))
_ = P.answers(toks); A_prog = P.hk.activations[f"attn_weights-{L}"][:, H, :T, :T]
def summ(A):
    eye = torch.eye(T, dtype=torch.bool)
    return dict(BOS=round(A[:, 1:, 0].mean().item(), 3), self=round(A[:, 1:][:, eye[1:]].mean().item(), 3),
                elsewhere=round(1 - A[:, 1:, 0].mean().item() - A[:, 1:][:, eye[1:]].mean().item(), 3))
res = dict(model=name, head=f"L{L}H{H}", network_attention=summ(A_net), program_attention=summ(A_prog),
           network_mean_pattern=[[round(v, 2) for v in r] for r in A_net.mean(0).tolist()],
           program_mean_pattern=[[round(v, 2) for v in r] for r in A_prog.mean(0).tolist()])
json.dump(res, open(ROOT / "runs" / "E012" / f"attn_{name}_L{L}H{H}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if "pattern" not in k}))
torch.set_printoptions(precision=2, linewidth=200, sci_mode=False)
print(A_net.mean(0)); print(A_prog.mean(0))

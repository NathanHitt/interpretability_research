import importlib.util, os, sys, torch
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT/"src"))
spec = importlib.util.spec_from_file_location("lb", ROOT/"scripts"/"e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb); i5 = lb.i5
c, sd, cfg, toks = i5.setup("14")
hooked, oa, meta, src = lb.load_program("14"); P = lb.ProgramRunner(hooked, oa, meta)
M = lb.TLForward(sd, cfg)
with torch.no_grad():
    net = M.run_from(0, M.embed(toks))
    net = net[0] if isinstance(net, tuple) else net
print("net out shape", tuple(net.shape))
D = torch.load(os.environ.get("S", "runs/M5/14") + "/mlp0_acts.pt", weights_only=False)
m = D["acts"]["mlp-0"]                     # [B, 11, 12]; TL positions 0..9 then dummy
B, L, d = m.shape
ca = (toks[:, 1:] == 2).sum(1); cb = (toks[:, 1:] == 3).sum(1)
pos = torch.arange(L).repeat(B, 1)
keys = {"count_a": ca[:, None].expand(B, L) * 100 + pos * 0,
        "count_a,pos": ca[:, None].expand(B, L) * 100 + pos,
        "count_a,count_b,pos": (ca * 10 + cb)[:, None].expand(B, L) * 100 + pos}
patch = {}
def hook(mod, inp, out):
    if patch.get("v") is None: return None
    hooked.activations["mlp-0"] = patch["v"]; return patch["v"]
hooked.model.transformer.h[0].mlp.register_forward_hook(hook)
na = net.argmax(-1) if net.dim() == 3 else net
na = na[:, 1:10] if na.shape[1] >= 10 else na
def answers():
    a, _ = P.answers(toks); return a
with torch.no_grad():
    base = answers()
    print("program vs net (positions 1..9):", (base == na).float().mean().item())
    for name, k in keys.items():
        # table: mean mlp-0 output per key, but keep the dummy position as is
        flat = k.reshape(-1); u, inv = flat.unique(return_inverse=True)
        tab = torch.zeros(len(u), d).index_add_(0, inv, m.reshape(-1, d)) / torch.bincount(inv).float()[:, None]
        v = tab[inv].reshape(B, L, d); v[:, -1] = m[:, -1]
        resid = (v - m)[:, :10].norm(dim=-1).mean().item() / m[:, :10].norm(dim=-1).mean().item()
        patch["v"] = v; a = answers(); patch["v"] = None
        print(f"table[{name}]: {len(u)} rows, rel resid {resid:.4f}, agree w/ net {(a == na).float().mean().item():.5f}, w/ program {(a == base).float().mean().item():.5f}")
# additive: v = A[count_a] + G[pos] (least squares on positions 0..9)
X = torch.cat([torch.nn.functional.one_hot(ca[:, None].expand(B, L)[:, :10].reshape(-1), 10).float(),
               torch.nn.functional.one_hot(pos[:, :10].reshape(-1), 10).float()], 1)
W = torch.linalg.lstsq(X, m[:, :10].reshape(-1, d)).solution
v = m.clone(); v[:, :10] = (X @ W).reshape(B, 10, d)
resid = (v - m)[:, :10].norm(dim=-1).mean().item() / m[:, :10].norm(dim=-1).mean().item()
with torch.no_grad():
    patch["v"] = v; a = answers(); patch["v"] = None
print(f"additive A[count_a]+G[pos]: 20 rows, rel resid {resid:.4f}, agree w/ net {(a == na).float().mean().item():.5f}, w/ program {(a == base).float().mean().item():.5f}")
# per-position view: which positions does the answer read from? norm of G
print("G[pos] norms", [round(x, 2) for x in W[10:].norm(dim=-1).tolist()]); print("A[count] norms", [round(x, 2) for x in W[:10].norm(dim=-1).tolist()])
# does a2 (L0H0 wpe output) vary with count_a? (would explain the interaction)
def try_key(name, k):
    flat = k.reshape(-1); u, inv = flat.unique(return_inverse=True)
    tab = torch.zeros(len(u), d).index_add_(0, inv, m.reshape(-1, d)) / torch.bincount(inv).float()[:, None]
    v = tab[inv].reshape(B, L, d); v[:, -1] = m[:, -1]
    with torch.no_grad():
        patch["v"] = v; a = answers(); patch["v"] = None
    print(f"table[{name}]: {len(u)-10} rows(+dummy), agree w/ net {(a == na).float().mean().item():.5f}, w/ program {(a == base).float().mean().item():.5f}")
cls = lambda f: ca[:, None].expand(B, L) * 100 + f(pos)
try_key("count_a, pos==0", cls(lambda p: (p == 0).long()))
try_key("count_a, pos in {0, 1..8, 9}", cls(lambda p: (p == 0).long() * 1 + (p == 9).long() * 2))
try_key("count_a, pos in {0, 9, other}+dummy", cls(lambda p: (p == 0).long() + (p == 9).long() * 2 + (p == 10).long() * 3))
# exclude BOS position from answer reading? check program answer depends on m1 at pos 0
nb = (pos != 0).long()
try_key("count_a at pos>=1; one constant at BOS", ca[:, None].expand(B, L) * 100 * nb + (1 - nb) * 7777)
# smoothness of the table: is A[count] linear in count? (closed form m1 = alpha + count*beta)
k = ca[:, None].expand(B, L)[:, 1:10].reshape(-1); X1 = torch.stack([torch.ones_like(k).float(), k.float()], 1)
Wl = torch.linalg.lstsq(X1, m[:, 1:10].reshape(-1, d)).solution
v = m.clone(); v[:, 1:10] = (X1 @ Wl).reshape(B, 9, d)
with torch.no_grad():
    patch["v"] = v; a = answers(); patch["v"] = None
print(f"linear alpha+count*beta at pos>=1: agree w/ program {(a == base).float().mean().item():.5f}")

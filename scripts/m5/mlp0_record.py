import importlib.util, os, sys, torch
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT/"src"))
spec = importlib.util.spec_from_file_location("lb", ROOT/"scripts"/"e012_levelB.py")
lb = importlib.util.module_from_spec(spec); sys.argv = sys.argv[:1]; spec.loader.exec_module(lb); i5 = lb.i5
c, sd, cfg, toks = i5.setup("14")
hooked, oa, meta, src = lb.load_program("14"); P = lb.ProgramRunner(hooked, oa, meta)
M = lb.TLForward(sd, cfg)
with torch.no_grad():
    ans, _ = P.answers(toks)
    acts = {k: v.clone() for k, v in hooked.activations.items()}
print(sorted(acts)[:40]); print({k: tuple(v.shape) for k, v in acts.items()})
cnt = (toks[:, 1:] == 2).sum(1)
print("program answer shape", ans.shape)
for p in range(ans.shape[1]):
    print("pos", p, "acc vs count_a", (ans[:, p] == cnt).float().mean().item())
torch.save(dict(acts=acts, ans=ans, toks=toks), os.environ.get("S", "runs/M5/14") + "/mlp0_acts.pt")

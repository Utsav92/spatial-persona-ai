"""Convert the TRAINED DeformNet MLP (config 3: mesh-bound + deformation + temporal) to Core ML and verify it numerically vs PyTorch.
The MLP maps (expression-PCA cond vector + per-Gaussian latent) -> 12 residuals per Gaussian. The rasteriser itself is the Metal renderer, not Core ML."""
import sys, numpy as np, torch, torch.nn as nn, coremltools as ct, time
ck = sys.argv[1] if len(sys.argv) > 1 else "runs/persona_set01/checkpoints/model_3.pt"
sd = torch.load(ck, map_location="cpu")
keys = [k for k in sd if k.startswith("deform")]; print(keys)
emb = sd["deform.emb"]; N, g = emb.shape; cond_dim = sd["deform.net.0.weight"].shape[1] - g
from spatial_persona.dynamic_gs import DeformNet
net = DeformNet(cond_dim, hidden=sd["deform.net.0.weight"].shape[0], per_g_dim=g, n_gauss=N); net.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("deform.")}); net.eval()
class Wrap(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, cond): return torch.cat(s.n(cond[0]), -1)[None]       # (1,cond) -> (1,N,12)
w = Wrap(net).eval(); ex = torch.randn(1, cond_dim) * 0.5
tr = torch.export.export(w, (ex,)).run_decompositions({})
m = ct.convert(tr, minimum_deployment_target=ct.target.iOS17,
               compute_units=ct.ComputeUnit.ALL, convert_to="mlprogram")
m.save("runs/DeformNet.mlpackage")
errs = []; mags = []
for _ in range(20):
    c = torch.randn(1, cond_dim) * 0.5
    with torch.no_grad(): ref = w(c).numpy()
    out = m.predict({list(m.get_spec().description.input)[0].name: c.numpy()})[list(m.get_spec().description.output)[0].name]; errs.append(np.abs(out - ref).max()); mags.append(np.abs(ref).max())
t = time.time(); [m.predict({list(m.get_spec().description.input)[0].name: ex.numpy()}) for _ in range(20)]; ms = (time.time() - t) / 20 * 1000
print(f"N={N} cond={cond_dim} max|CoreML-PyTorch|={max(errs):.2e} (max|output|={max(mags):.2e}) (fp16 mlprogram)  predict {ms:.1f} ms/call on this Mac (ALL compute units)")

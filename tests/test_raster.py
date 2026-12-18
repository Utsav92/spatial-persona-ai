import torch, numpy as np
from spatial_persona import gsplat_torch as G
from spatial_persona.camera import look_at, intrinsics

class M:  # minimal model
    def __init__(s, n=1):
        s.means = torch.tensor([[0., 0., 0.]]); s.scales = torch.full((1, 3), 0.05)
        s.quats = torch.tensor([[1., 0, 0, 0]]); s.opacity = torch.tensor([0.9])
        s.sh = torch.zeros(1, 4, 3); s.sh[0, 0] = torch.tensor([1.0, 0.0, 0.0]) / G.SH_C0 * 0.5 + 0

def test_centered_gaussian_renders_symmetrically():
    K = intrinsics(64); view = torch.tensor(look_at((0, 0, 1.0), (0, 0, 0)))
    out = G.render(M(), view, K, sh_deg=0)
    rgb = out["rgb"].numpy(); a = out["alpha"].numpy()[..., 0] if out["alpha"].ndim == 3 else out["alpha"].numpy()
    assert a.max() > 0.5 and abs(a[32, 32] - a.max()) < 0.1
    assert np.allclose(a, a[::-1, ::-1], atol=1e-3)          # symmetric about image centre
    assert rgb[..., 0].max() > rgb[..., 1].max()               # red-dominant

def test_gradients_flow_and_front_gaussian_occludes():
    K = intrinsics(32); view = torch.tensor(look_at((0, 0, 1.0), (0, 0, 0)))
    m = M(); m.means = torch.tensor([[0., 0, 0.0], [0., 0, 0.2]], requires_grad=True)
    m.scales = torch.full((2, 3), 0.05); m.quats = torch.tensor([[1., 0, 0, 0]] * 2)
    m.opacity = torch.tensor([0.99, 0.99], requires_grad=True)
    sh = torch.zeros(2, 4, 3); c0 = lambda rgb: (torch.tensor(rgb) - 0.5) / G.SH_C0
    sh[0, 0] = c0([1., 0, 0]); sh[1, 0] = c0([0., 0, 1.])  # back=red, front(z=.2)=blue
    sh.requires_grad_(True); m.sh = sh
    out = G.render(m, view, K, sh_deg=0)
    c = out["rgb"][16, 16]
    assert c[2] > 0.9 and c[0] < 0.1                                     # blue (nearer camera at z=0.2) in front
    out["rgb"].sum().backward()
    assert m.means.grad.abs().sum() > 0 and sh.grad.abs().sum() > 0


def test_sparse_matches_dense_reference():
    torch.manual_seed(0)
    K = intrinsics(48); view = torch.tensor(look_at((0, 0, 1.0), (0, 0, 0)))
    n = 60
    class R: pass
    m = R(); m.means = (torch.rand(n, 3) - 0.5) * 0.2; m.scales = torch.rand(n, 3) * 0.02 + 0.005
    m.quats = torch.randn(n, 4); m.opacity = torch.rand(n) * 0.8 + 0.1; m.sh = torch.randn(n, 4, 3) * 0.5
    m2d, z, conic, rad, valid = G.project(m.means, m.scales, m.quats, view, K)
    col = G.eval_sh(1, m.sh, torch.nn.functional.normalize(m.means - torch.tensor([0, 0, 1.0]), dim=-1)).clamp(min=0)
    a = G.rasterize(m2d, z, conic, m.opacity, col, valid, K, radii=rad, max_radius=1000)
    b = G.rasterize_dense(m2d, z, conic, m.opacity, col, valid, K)
    assert (a[0] - b[0]).abs().max() < 2e-3 and (a[2] - b[2]).abs().max() < 2e-3

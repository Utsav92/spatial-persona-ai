import numpy as np, torch
from spatial_persona import dynamic_gs as D, pointcloud as P, camera as C
from spatial_persona import gnm_io

def test_binding_reproduces_mesh_points_and_follows_rotation():
    h = gnm_io.Head(); v = h(); col = h.synthetic_vertex_colors()
    pc = P.sample_surface(v, h.faces, col, 2000)
    m = D.DynamicGaussians(pc, h.faces, v, cond_dim=33, use_deform=False)
    p = m.pose(torch.tensor(v))
    assert np.abs(p["means"].detach().numpy() - pc.xyz).max() < 1e-5          # rest pose == sampled points
    th = 0.4; Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]], np.float32)
    v2 = v @ Ry.T
    p2 = m.pose(torch.tensor(v2))
    assert np.abs(p2["means"].detach().numpy() - pc.xyz @ Ry.T).max() < 1e-4  # Gaussians ride with the mesh
    assert np.abs(torch.det(p2["Rw"]).detach().numpy() - 1).max() < 1e-3      # still proper rotations

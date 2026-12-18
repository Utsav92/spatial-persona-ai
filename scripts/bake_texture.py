import sys, pickle, numpy as np, cv2, time
from spatial_persona import gnm_io, texture as TX
pkl, out = sys.argv[1], sys.argv[2]
d = pickle.load(open(pkl, "rb")); g, c = d["params"]["gnm"], d["params"]["camera"]; val = lambda x: np.asarray(x.value)
ident = val(g.identity)[0, 0, 0]; ex = val(g.expression)[0, :, 0]; ro = val(g.rotations)[0, :, 0]; tr = val(g.translation)[0, :, 0]
imgs = d["images"]; T, H, W = imgs.shape[:3]; head = gnm_io.Head(); f = val(c.focal_length)[0, 0, 0]; pp = val(c.principal_point)[0, 0, 0]
K = dict(fx=float(f[0]), fy=float(f[1]), cx=float(pp[0]), cy=float(pp[1]), W=W, H=H)
Vc = np.stack([head(ident, ex[i], ro[i], tr[i]) for i in range(T)]).astype(np.float32)
px, tile, uv01 = TX.packed_uvs(np.asarray(head.gnm.triangle_uvs_udim, np.float32)); t0 = time.time()
print('triangles per tile', np.bincount(tile, minlength=7))
tex, conf, obs, tid = TX.bake(imgs.astype(np.float32) / 255, Vc, head.faces, px, K)
np.save(out + '_uv01.npy', uv01)
print("bake s", round(time.time() - t0), " observed texels share of covered:", round(float(obs[tid >= 0].mean()), 3))
cv2.imwrite(out + "_texture.png", (np.clip(tex, 0, 1)[..., ::-1] * 255).astype(np.uint8)); cv2.imwrite(out + "_conf.png", (conf * 255).astype(np.uint8))
np.save(out + "_tex.npy", tex.astype(np.float16))

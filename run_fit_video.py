import sys, pickle, time, numpy as np, jax
from spatial_persona import fit_real
path, out, mf = sys.argv[1], sys.argv[2], (int(sys.argv[3]) if len(sys.argv) > 3 else None)
t = time.time()
s, obs, params, g = fit_real.fit(path, max_frames=mf, verbose=True)
to_np = lambda tree: jax.tree_util.tree_map(lambda a: np.asarray(a) if hasattr(a, "shape") else a, tree)
d = dict(params=to_np(params.to_dict()), images=np.asarray(s.images), landmarks=np.asarray(obs.landmarks) if obs.landmarks is not None else None,
         landmark_mask=None, secs=time.time() - t)
try: d["weights"] = np.asarray(obs.weights)
except Exception as e: d["weights_err"] = str(e)
pickle.dump(d, open(out, "wb")); print("DONE", time.time() - t, flush=True)

"""Copy only the files the visionOS app reads from a pipeline bundle into visionos/SpatialPersona/SampleAssets/<id>/ (full bundle stays in runs/)."""
import json, os, shutil, sys
NEED = ["manifest.json", "mesh.bin", "mesh_uv.bin", "head_texture.png", "frames_verts.bin", "blendshapes.bin", "binding.bin", "gaussians_4d.spg4", "input_frame.jpg", "landmarks.jpg", "mesh_overlay.jpg", "depth.png", "animation.json"]
for src in sys.argv[1:]:
    a = f"{src}/assets" if os.path.isdir(f"{src}/assets") else src; mid = json.load(open(f"{a}/manifest.json"))["id"]
    dst = f"visionos/SpatialPersona/SampleAssets/{mid}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
    for f in NEED:
        if os.path.exists(f"{a}/{f}"): shutil.copy(f"{a}/{f}", dst)
    print(mid, round(sum(os.path.getsize(f"{dst}/{f}") for f in os.listdir(dst)) / 1e6, 1), "MB")

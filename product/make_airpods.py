"""Procedural AirPods Pro + charging case (parts: case_body, case_lid, hinge, bud_left, bud_right).
Approximate public dimensions (case 60.6 x 45.2 x 21.7 mm). An independent approximation for demo use, NOT Apple CAD/assets.
Run: Blender -b -P make_airpods.py -- <out_dir>"""
import bpy, bmesh, math, sys
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
W, D, Hh = 0.0606, 0.0217, 0.0452          # x width, y depth, z height (Blender Z-up); exported Y-up
SEAM = 0.0287                                # body/lid split height
HINGE = Vector((0, D / 2 - 0.0022, SEAM))

def mat(name, base, rough=0.3, metal=0.0, emit=None, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    for k in ("Coat Weight",):
        if k in b.inputs: b.inputs[k].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = 6.0
    return m
PLASTIC = mat("AP_Plastic", (0.93, 0.93, 0.94), 0.22, coat=0.4); SILICONE = mat("AP_Silicone", (0.9, 0.9, 0.92), 0.65)
METAL = mat("AP_Metal", (0.72, 0.72, 0.74), 0.28, 1.0); GRILLE = mat("AP_Grille", (0.12, 0.12, 0.13), 0.5); LED = mat("AP_LED", (0.1, 0.6, 0.2), 0.4, emit=(0.2, 1.0, 0.35))
PORT = mat("AP_Port", (0.04, 0.04, 0.045), 0.6)

def finish(o, material, smooth=True, bevel=None):
    o.data.materials.clear(); o.data.materials.append(material)
    if bevel:
        bm = o.modifiers.new("bev", "BEVEL"); bm.width = bevel; bm.segments = 4; bm.limit_method = "ANGLE"; bm.angle_limit = math.radians(35)
    if smooth: bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.shade_smooth()
    return o

def rounded_profile(w, z0, z1, r_bot, r_top, n=14):
    """XZ outline (counter-clockwise) of a rect with different bottom/top corner radii."""
    pts = []
    def arc(cx, cz, r, a0, a1):
        for i in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * i / n); pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    hw = w / 2
    arc(hw - r_bot, z0 + r_bot, r_bot, -90, 0); arc(hw - r_top, z1 - r_top, r_top, 0, 90)
    arc(-hw + r_top, z1 - r_top, r_top, 90, 180); arc(-hw + r_bot, z0 + r_bot, r_bot, 180, 270)
    return pts

def extrude_profile(name, pts, depth, y0=None):
    me = bpy.data.meshes.new(name); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    bm = bmesh.new(); y0 = -depth / 2 if y0 is None else y0
    vs = [bm.verts.new((x, y0, z)) for x, z in pts]; f = bm.faces.new(vs); f.normal_flip() if f.normal.y > 0 else None
    r = bmesh.ops.extrude_face_region(bm, geom=[f]); mv = [e for e in r["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0, depth, 0), verts=mv); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free(); return o

def boolean(o, cutter, op="DIFFERENCE"):
    m = o.modifiers.new("b", "BOOLEAN"); m.operation = op; m.object = cutter; m.solver = "EXACT"
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(cutter, do_unlink=True)

def cyl(name, r, h, loc, rot=(0, 0, 0), verts=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=loc, rotation=rot); o = bpy.context.object; o.name = name; return o

def origin_to(o, p):
    bpy.context.scene.cursor.location = p; bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")

# ---------------- bottom enclosure (hollow shell, open at the top) ----------------
WALL = 0.0016
body = extrude_profile("bottom_enclosure", rounded_profile(W, 0, SEAM - 0.0004, 0.0135, 0.0015), D)
boolean(body, extrude_profile("cav", rounded_profile(W - 2 * WALL, WALL, SEAM + 0.01, 0.0119, 0.0015), D - 2 * WALL))
finish(body, PLASTIC, bevel=0.0022)
# ---------------- bottom insert (tray with the two earbud sockets) ----------------
INS_Z0 = 0.0066
ins = extrude_profile("bottom_insert", rounded_profile(W - 2 * WALL - 0.0004, INS_Z0, SEAM - 0.0006, 0.0010, 0.0010), D - 2 * WALL - 0.0004)
for sx in (-1, 1): boolean(ins, cyl("sock", 0.0043, 0.030, (sx * 0.0165, 0.0005, 0.0075 + 0.015)))
INSERT_MAT = mat("AP_Insert", (0.80, 0.80, 0.82), 0.45); finish(ins, INSERT_MAT, bevel=0.0006)
# ---------------- internal components (illustrative placement) ----------------
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.0005, 0.0044)); bat = bpy.context.object; bat.name = "battery"; bat.scale = (0.030, 0.0128, 0.0030)
finish(bat, mat("AP_Battery", (0.55, 0.62, 0.72), 0.5), bevel=0.0006)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.0005, 0.0024)); pcb = bpy.context.object; pcb.name = "logic_board"; pcb.scale = (0.046, 0.0150, 0.0010)
finish(pcb, mat("AP_PCB", (0.05, 0.38, 0.22), 0.4, 0.2), smooth=False)
for (cx, cy, sx_, sy_) in ((-0.0205, 0.003, 0.005, 0.004), (0.0205, -0.002, 0.005, 0.005), (-0.0205, -0.004, 0.003, 0.003)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, 0.0024 + 0.0005 + 0.0006)); c = bpy.context.object; c.scale = (sx_, sy_, 0.0012); c.name = "chip"
    finish(c, mat("AP_Chip", (0.08, 0.08, 0.09), 0.35), smooth=False); c.parent = pcb; c.matrix_parent_inverse = pcb.matrix_world.inverted()
# ---------------- top enclosure (lid, hollow) ----------------
lid = extrude_profile("top_enclosure", rounded_profile(W, SEAM + 0.0004, Hh, 0.0015, 0.0135), D)
inner = extrude_profile("lidcav", rounded_profile(W - 0.0046, SEAM - 0.001, Hh - 0.0023, 0.0015, 0.011), D - 0.0046)
boolean(lid, inner); finish(lid, PLASTIC, bevel=0.0028); origin_to(lid, HINGE)
# lid retention magnets (two discs in the lid rim, front)
mg = []
for sx in (-1, 1):
    m_ = cyl("mag", 0.0020, 0.0012, (sx * 0.0150, -D / 2 + 0.0035, SEAM + 0.0022), verts=24); finish(m_, METAL); mg.append(m_)
bpy.ops.object.select_all(action="DESELECT"); [m_.select_set(True) for m_ in mg]; bpy.context.view_layer.objects.active = mg[0]; bpy.ops.object.join()
mag = bpy.context.object; mag.name = "lid_retention_magnet"; origin_to(mag, HINGE)
# ---------------- hinge ----------------
hinge = cyl("hinge", 0.0032, 0.030, tuple(HINGE), rot=(0, math.radians(90), 0), verts=32); finish(hinge, METAL)
# ---------------- body details ----------------
led = cyl("led", 0.0011, 0.0008, (0, -D / 2 - 0.0001, 0.0105), rot=(math.radians(90), 0, 0), verts=20); finish(led, LED, smooth=False)
port = cyl("port", 0.0022, 0.0006, (0, 0, 0.0001), verts=24); port.scale = (2.2, 1.0, 1.0); finish(port, PORT, smooth=False)
btn = cyl("button", 0.0030, 0.0008, (0, D / 2 + 0.0001, 0.0125), rot=(math.radians(90), 0, 0), verts=28); finish(btn, METAL)
for d in (led, port, btn): d.parent = body; d.matrix_parent_inverse = body.matrix_world.inverted()

# ---------------- earbuds ----------------
def make_bud(name, side):
    parts = []
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=1, location=(0, 0, 0.0215)); h = bpy.context.object; h.scale = (0.0100, 0.0074, 0.0088); h.name = name + "_head"
    finish(h, PLASTIC); parts.append(h)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=1, location=(-side * 0.0086, -0.0022, 0.0222)); t = bpy.context.object; t.scale = (0.0054, 0.0058, 0.0062); t.name = name + "_tip"; t.rotation_euler = (0, 0, 0)
    finish(t, SILICONE); parts.append(t)
    g = cyl(name + "_grille", 0.0026, 0.0006, (-side * 0.0136, -0.0022, 0.0222), rot=(0, math.radians(90), 0), verts=24); finish(g, GRILLE, smooth=False); parts.append(g)
    s = cyl(name + "_stem", 0.0031, 0.0190, (0, 0.0010, 0.0095), verts=32); s.scale = (1.0, 0.85, 1.0); finish(s, PLASTIC); parts.append(s)
    c = cyl(name + "_contact", 0.0032, 0.0016, (0, 0.0010, 0.0014), verts=32); c.scale = (1.0, 0.85, 1.0); finish(c, METAL); parts.append(c)
    mic = cyl(name + "_mic", 0.0007, 0.0004, (0, -0.0042, 0.0180), rot=(math.radians(90), 0, 0), verts=12); finish(mic, GRILLE, smooth=False); parts.append(mic)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts: p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.join(); o = bpy.context.object; o.name = name
    o.data.name = name + "_mesh"; origin_to(o, (0, 0.0010, 0.0))
    return o
bl = make_bud("bud_left", -1); br = make_bud("bud_right", +1)
FLOOR = 0.0075; bl.location = (-0.0165, 0.0005, FLOOR + 0.0004); br.location = (0.0165, 0.0005, FLOOR + 0.0004)
bl.rotation_euler = (0, 0, 0); br.rotation_euler = (0, 0, 0)

# ---------------- export ----------------
for o in bpy.context.scene.objects: o.select_set(True)
import os; os.makedirs(out, exist_ok=True)
bpy.ops.export_scene.gltf(filepath=f"{out}/airpods_pro.glb", export_format="GLB", use_selection=True, export_apply=True)
try:
    bpy.ops.wm.usd_export(filepath=f"{out}/airpods_pro.usdz", selected_objects_only=True, export_materials=True, generate_preview_surface=True,
                          convert_orientation=True, export_global_up_selection="Y", export_global_forward_selection="NEGATIVE_Z", root_prim_path="/AirPods")
except TypeError as e:
    print("usd_export args:", e); bpy.ops.wm.usd_export(filepath=f"{out}/airpods_pro.usdz", selected_objects_only=True, export_materials=True)
bpy.ops.wm.save_as_mainfile(filepath=f"{out}/airpods_pro.blend")
print("OK parts:", [o.name for o in bpy.context.scene.objects])

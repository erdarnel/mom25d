"""Palace: two 50 ohm GCPW lines in one stitched pour, copper as solid PEC blocks, port 1 driven (test_viawave.test_thick_stitched_line_pair_vs_palace).
Reference only (not run by the tests); needs gmsh. Then: palace -np 8 config.json in the output folder.
args: <out dir> <mesh size at the slots, 0.08> <copper thickness, 0.035> (mm)"""
import os
import numpy as np
from shapely.geometry import box
W, G, P, X = 0.5, 0.2, float(os.environ.get("PITCH", 4)), 4.0
H, ER, TD = 0.254, 3.66, 0.0037
XP, YP, DR = 5.5, P / 2 + 3, 0.3                  # pour half sizes, drill
YL = (-P / 2, P / 2)
lines = [box(-X, y - W / 2, X, y + W / 2) for y in YL]
pour = box(-XP, -YP, XP, YP)
for l in lines: pour = pour.difference(l.buffer(G, join_style=2))
VIAS = [(x, y + s * 0.85) for y in YL for s in (-1, 1) for x in np.arange(-4.5, 4.6, 1.5)] + [(s * 4.5, y) for y in YL for s in (-1, 1)]
PORTS = [(s * X, s * (X + G), y) for y in YL for s in (-1, 1)]   # (line end, pour edge, y)
F = [5, 10, 15, 20, 25, 30]                       # GHz
NOVIA = "NOVIA" in os.environ; VIAS = [] if NOVIA else VIAS; SQ = DR / 2 * np.sqrt(np.pi)   # side of the equal-area square via
import json, sys
import gmsh, shapely
out, h, T = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); os.makedirs(out, exist_ok=True)
BX, BY, ZT = 10.0, YP + 4.5, 5.0
gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 2); gmsh.option.setNumber("General.NumThreads", 8); gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-5); occ = gmsh.model.occ
def face(ring):
    p = [occ.addPoint(x, y, H) for x, y in list(ring.coords)[:-1]]; return occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])])])
sheets = [face(l.exterior) for l in lines] + [t for _, t in occ.cut([(2, face(pour.exterior))], [(2, face(r)) for r in pour.interiors])[0]]
bars = [t for s_ in sheets for d, t in occ.extrude([(2, s_)], 0, 0, T) if d == 3]
sub = occ.addBox(-BX, -BY, 0, 2*BX, 2*BY, H); air = occ.addBox(-BX, -BY, H, 2*BX, 2*BY, ZT - H)
vias = [occ.addBox(x - SQ/2, y - SQ/2, 0, SQ, SQ, H) for x, y in VIAS]
ports = [occ.addRectangle(min(a, b), y - W/2, H, abs(a - b), W) for a, b, y in PORTS]
inp = [(3, sub), (3, air)] + [(3, t) for t in vias + bars] + [(2, t) for t in sheets + ports]
_, mp = occ.fragment(inp, []); occ.synchronize()
kid = [{t for d, t in ch if d == k[0]} for k, ch in zip(inp, mp)]; nb = len(vias) + len(bars); nv = nb
V = set().union(*kid[2:2+nv]); S, A = kid[0] - V, kid[1] - V
assert abs(sum(occ.getMass(3, t) for t in S | A | V) - 4*BX*BY*ZT) < 1e-4
if V: occ.remove([(3, t) for t in V]); occ.synchronize()
cnt = {}
for v in S | A:
    for d, t in gmsh.model.getBoundary([(3, v)], combined=False, oriented=False): cnt[t] = cnt.get(t, 0) + 1
cu = set().union(*kid[2+nv:2+nv+len(sheets)]) & set(cnt); pf = kid[2+nv+len(sheets):]; wall, pec = set(), set(cu)
area = sum(occ.getMass(2, t) for t in cu); want = sum(p.area for p in lines) + pour.area
print("copper area on z = H outside vias", area, "drawn", want)
for t, n in cnt.items():
    if n == 1 and t not in cu:
        b = gmsh.model.getBoundingBox(2, t); fl = lambda i, v: abs(b[i] - v) < 1e-3 and abs(b[i+3] - v) < 1e-3
        (wall if fl(0, -BX) or fl(0, BX) or fl(1, -BY) or fl(1, BY) or fl(2, ZT) else pec).add(t)
for d, n, s, k in [(3, "air", A, 1), (3, "sub", S, 2), (2, "pec", pec, 3), (2, "wall", wall, 4)] + [(2, f"port{i+1}", s, 5+i) for i, s in enumerate(pf)]:
    assert s, n; gmsh.model.addPhysicalGroup(d, sorted(s), k)
ed = lambda s: sorted({abs(q) for t in s for _, q in gmsh.model.getBoundary([(2, t)], oriented=False)})
F_ = gmsh.model.mesh.field; fl = []
def thr(c, s0, s1, d0, d1):
    d = F_.add("Distance"); F_.setNumbers(d, "CurvesList", c); F_.setNumber(d, "Sampling", 200); q = F_.add("Threshold")
    [F_.setNumber(q, k, v) for k, v in dict(InField=d, SizeMin=s0, SizeMax=s1, DistMin=d0, DistMax=d1).items()]; fl.append(q)
side = lambda t: (lambda b: b[2] > H - 1e-3 and b[5] < H + T + 1e-3)(gmsh.model.getBoundingBox(2, t))
near = lambda t, d: any(shapely.geometry.box(*np.array(gmsh.model.getBoundingBox(2, t))[[0, 1, 3, 4]]).distance(l) < d for l in lines)
cf = {t for t in pec if side(t)}
def small(t): b = gmsh.model.getBoundingBox(2, t); return b[5] - b[2] > 0.5 * T
walls = {t for t in cf if small(t)}
print("walls", len(walls), "copper faces", len(cf))
thr(ed({t for t in walls if near(t, G + 1e-3)} | set().union(*pf)), h, 1.5, 0.05, 4.0)
thr(ed(cf), 2.5*h, 1.5, 0.05, 3.0)                                        # vias, outer edge of the pour
m = F_.add("Min"); F_.setNumbers(m, "FieldsList", fl); F_.setAsBackgroundMesh(m)
for k in ("MeshSizeFromPoints", "MeshSizeFromCurvature", "MeshSizeExtendFromBoundary"): gmsh.option.setNumber("Mesh." + k, 0)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.option.setNumber("Mesh.Algorithm3D", 10); gmsh.model.mesh.generate(3)
e = np.concatenate(gmsh.model.mesh.getElements(3)[1]); q = np.array(gmsh.model.mesh.getElementQualities(e, "gamma")); l = np.array(gmsh.model.mesh.getElementQualities(e, "minEdge"))
print(f"{out}: tets {len(e)}; gamma min {q.min():.3f}, below 0.05: {(q < .05).sum()}; shortest edge {1000*l.min():.0f} um; copper {area:.3f} mm2 as drawn", flush=True)
json.dump(dict(ATTR=dict(air=1, sub=2, pec=3, wall=4)), open(out + "/attrs.json", "w")); gmsh.write(out + "/m.msh"); gmsh.finalize()
json.dump({"Problem": {"Type": "Driven", "Verbose": 2, "Output": "post"}, "Model": {"Mesh": "m.msh", "L0": 1e-3},
 "Domains": {"Materials": [{"Attributes": [1], "Permittivity": 1.0, "Permeability": 1.0}, {"Attributes": [2], "Permittivity": ER, "Permeability": 1.0, "LossTan": TD}]},
 "Boundaries": {"PEC": {"Attributes": [3]}, "Absorbing": {"Attributes": [4], "Order": 1},
  "LumpedPort": [{"Index": i+1, "Attributes": [5+i], "R": 50.0, "Direction": "+X" if b > a else "-X", **({"Excitation": 1} if i == 0 else {})} for i, (a, b, y) in enumerate(PORTS)]},
 "Solver": {"Order": 2, "Device": "CPU", "Driven": {"Samples": [{"Type": "Point", "Freq": F}], "AdaptiveTol": 0}, "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-7, "MaxIts": 400}}}, open(out + "/config.json", "w"), indent=1)

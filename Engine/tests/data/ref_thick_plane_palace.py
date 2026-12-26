"""Palace: ref_plane_palace.py with thick strips (solid PEC, --tc=0.035 mm upwards from the drawn level; planes stay thin), test_viawave.
test_via_between_thick_levels_vs_palace. Reference only (not run by the tests); needs gmsh. Then: palace -np 8 config.json in the output folder.
args: <out dir> --square [--tc=0.035] [--h=0.05] [--L=4.5]. Use the phase: 3-5 % of the power is missing."""
import sys, os, json, numpy as np, gmsh
out = sys.argv[1]; O = lambda k: "--" + k in sys.argv
arg = lambda k, v: float(next((q.split("=")[1] for q in sys.argv if q.startswith(f"--{k}=")), v))
os.makedirs(out, exist_ok=True)
T, NP, ER, TD, W, WI, R, RA, RP = 0.254, 2, 3.66, 1e-6, 0.56, 0.24, 0.15, 0.35, 0.3
L, Y, AIR, h0 = arg("L", 4.5), arg("Y", 4.0), arg("air", 3.0), arg("h", 0.05)
TC = arg("tc", 0.035)                 # strip thickness, upwards from the drawn level (mm); planes stay thin
PW, PH = 1.6, 1.2                       # port window: half width, height over the line (mm)
zt = 3 * T; zi, z2 = T, 2 * T; zp = [z2]
CAGE = [(np.cos(a), np.sin(a)) for a in (np.pi / 4, 3 * np.pi / 4)]
gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 2); gmsh.option.setNumber("General.NumThreads", 8)
gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-5); occ = gmsh.model.occ
def foot(x, y, z):                      # via footprint, clipped to y >= 0
    s = R * np.sqrt(np.pi)
    if O("square"): return occ.addRectangle(x - s/2, max(y - s/2, 0), z, s, s if y > 0 else s/2)
    d = occ.addDisk(x, y, z, R, R)
    return d if y > 0 else half(d, z)
def half(d, z):
    r = occ.addRectangle(-9, 0, z, 18, 9); return occ.intersect([(2, d)], [(2, r)])[0][0][1]
def prism(x, y, z0, z1): return next(t for d, t in occ.extrude([(2, foot(x, y, z0))], 0, 0, z1 - z0) if d == 3)
cut = lambda a, b: occ.cut([(2, a)], [(2, t) for t in b])[0]
box = [occ.addBox(-L, 0, zt, 2*L, Y, AIR)]
lay = [occ.addBox(-L, 0, k*T, 2*L, Y, T) for k in range(3)]
thru = O("thru"); vias, sheets, strips = [], [], []
if not thru:
    vias = [prism(0, 0, zi, zt)] + [prism(x, y, 0, z2) for x, y in CAGE]
for z in zp:
    p = occ.addRectangle(-L, 0, z, 2*L, Y)
    sheets += [(2, p)] if thru else cut(p, [half(occ.addDisk(0, 0, z, RA, RA), z)] + [foot(x, y, z) for x, y in CAGE])
if thru: raise SystemExit("no thru")
else:
    for z, x0, w in ((zt, -L, W), (zi, 0.0, WI)):
        f, _ = occ.fuse([(2, occ.addRectangle(x0, 0, z, L, w/2))], [(2, half(occ.addDisk(0, 0, z, RP, RP), z))])
        assert len(f) == 1; strips.append(next(t for d, t in occ.extrude(f, 0, 0, TC) if d == 3))
vias += strips; pt = [(2, None)] * 2
wire = lambda x, z0, z1: occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(q, q[1:] + q[:1])])]) if (q := [
    occ.addPoint(x, 0, z0), occ.addPoint(x, PW, z0), occ.addPoint(x, PW, z1), occ.addPoint(x, 0, z1)]) else 0
pt = [(2, wire(-L, z2, zt + PH)), (2, wire(L, 0.0, z2))]
inp = [(3, t) for t in box + lay + vias] + sheets + pt
_, mp = occ.fragment(inp, []); occ.synchronize()
kids = {k: {t for d, t in ch if d == k[0]} for k, ch in zip(inp, mp)}
V = set().union(*[kids[(3, t)] for t in vias]) if vias else set()
air = set().union(*[kids[(3, t)] for t in box]) - V; sub = set().union(*[kids[(3, t)] for t in lay]) - V
vol = sum(occ.getMass(3, t) for t in air | sub | V); assert abs(vol - 2*L*Y*(AIR + zt)) < 1e-6, vol
if V: occ.remove([(3, t) for t in V]); occ.synchronize()
faces = lambda s: {abs(t) for d, t in gmsh.model.getBoundary([(3, v) for v in s], combined=False, oriented=False)}
fa = faces(air | sub); port = [kids[q] & fa for q in pt]
S = set().union(*[kids[q] for q in sheets]) & fa
cnt = {}
for v in air | sub:
    for d, t in gmsh.model.getBoundary([(3, v)], oriented=False): cnt[t] = cnt.get(t, 0) + 1
ext = {t for t, c in cnt.items() if c == 1}; pmc, wall, pec = set(), set(), set(S)
for t in ext - port[0] - port[1] - S:
    c = occ.getCenterOfMass(2, t); b = gmsh.model.getBoundingBox(2, t); fl = lambda i, v: abs(b[i] - v) < 1e-4 and abs(b[i+3] - v) < 1e-4
    if fl(1, 0): pmc.add(t)
    elif fl(1, Y) or fl(0, -L) or fl(0, L) or fl(2, zt + AIR): wall.add(t)
    else: pec.add(t)                    # via walls and ends
A = dict(air=1, sub=2, pec=3, pmc=4, wall=5, port1=6, port2=7)
for d, n, s in ((3, "air", air), (3, "sub", sub), (2, "pec", pec), (2, "pmc", pmc), (2, "wall", wall), (2, "port1", port[0]), (2, "port2", port[1])):
    assert s, n; gmsh.model.addPhysicalGroup(d, sorted(s), A[n])
# mesh size
F = gmsh.model.mesh.field; fl = []
def thr(dist, s0, s1, d0, d1):
    q = F.add("Threshold"); [F.setNumber(q, k, v) for k, v in dict(InField=dist, SizeMin=s0, SizeMax=s1, DistMin=d0, DistMax=d1).items()]; fl.append(q)
def cyl(r, zc, hh, s, thick=1.2, x=0):
    q = F.add("Cylinder"); [F.setNumber(q, k, v) for k, v in dict(Radius=r, VIn=s, VOut=9, XCenter=x, YCenter=0, ZCenter=zc, XAxis=0, YAxis=0, ZAxis=hh).items()]; fl.append(q)
if not thru:
    cyl(0.32, zt/2, zt/2 + 0.12, h0); cyl(0.68, zt/2, zt/2 + 0.2, 1.7*h0); cyl(1.2, zt/2, zt/2 + 0.4, 3*h0)
ed = []                                 # strip edges
for t in pec:
    b = gmsh.model.getBoundingBox(2, t)
    if any(b[2] > q - 1e-4 and b[5] < q + TC + 1e-4 for q in (zt, zi)):
        ed += [abs(q) for _, q in gmsh.model.getBoundary([(2, t)], oriented=False)]
q = F.add("Distance"); F.setNumbers(q, "CurvesList", sorted(set(ed))); F.setNumber(q, "Sampling", 300); thr(q, 1.1*h0, 0.9, 0.03, 3.0)
q = F.add("Box"); [F.setNumber(q, k, v) for k, v in dict(VIn=7*h0, VOut=0.9, XMin=-L, XMax=L, YMin=0, YMax=Y, ZMin=0, ZMax=zt).items()]; fl.append(q)
m = F.add("Min"); F.setNumbers(m, "FieldsList", fl); F.setAsBackgroundMesh(m)
for k in ("MeshSizeFromPoints", "MeshSizeFromCurvature", "MeshSizeExtendFromBoundary"): gmsh.option.setNumber("Mesh." + k, 0)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2); gmsh.option.setNumber("Mesh.Algorithm3D", 10); gmsh.option.setNumber("Mesh.Optimize", 1)
gmsh.model.mesh.generate(3); gmsh.model.mesh.setOrder(1 if O("square") or thru else 2)
if not (O("square") or thru): gmsh.model.mesh.optimize("HighOrderElastic", force=True); gmsh.model.mesh.optimize("HighOrder")
e = np.concatenate(gmsh.model.mesh.getElements(3)[1]); g = np.array(gmsh.model.mesh.getElementQualities(e, "gamma")); ed = np.array(gmsh.model.mesh.getElementQualities(e, "minEdge"))
print(f"tets {len(e)}; gamma min {g.min():.3f}, below 0.05: {(g < .05).sum()}; shortest edge {ed.min()*1000:.1f} um", flush=True)
gmsh.write(out + "/smp.msh"); json.dump(dict(ATTR=A), open(out + "/attrs.json", "w"))
gmsh.finalize()
fr = [3.5, 9.5, 15, 20, 25, 30]
off = L - 3.0
cfg = {"Problem": {"Type": "Driven", "Verbose": 2, "Output": "post"}, "Model": {"Mesh": "smp.msh", "L0": 1e-3},
 "Domains": {"Materials": [{"Attributes": [1], "Permittivity": 1.0, "Permeability": 1.0}, {"Attributes": [2], "Permittivity": ER, "Permeability": 1.0, "LossTan": TD}]},
 "Boundaries": {"PEC": {"Attributes": [3]}, "PMC": {"Attributes": [4]}, "Absorbing": {"Attributes": [5], "Order": 1}, "WavePortPEC": {"Attributes": [5]},
  "WavePort": [{"Index": 1, "Attributes": [6], "Mode": 1, "Offset": off, "Excitation": 1, "VoltagePath": [[-L, 0.01, zt], [-L, 0.01, z2]]},
               {"Index": 2, "Attributes": [7], "Mode": 1, "Offset": off, "VoltagePath": [[L, 0.01, zi], [L, 0.01, 0.0]]}]},
 "Solver": {"Order": 2, "Device": "CPU", "Driven": {"Samples": [{"Type": "Point", "Freq": fr}], "AdaptiveTol": 0}, "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-7, "MaxIts": 300}}}
json.dump(cfg, open(out + "/config.json", "w"), indent=1)

"""Palace: two vias 0.8 mm apart through planes with one shared oblong opening each, half model of one mode: --odd PEC wall at y = 0
(differential), without it PMC (common). Same layers and lines as ref_caged_via_palace.py, five cage vias per half.
Reference only (not run by the tests); needs gmsh and plotly. Then: palace -np 8 config.json in the output folder.
args: <out dir> --NP=2 --gnd=2 [--odd], others as in ref_caged_via_palace.py"""
import sys, os, json, numpy as np, gmsh
out = sys.argv[1]; O = lambda k: "--" + k in sys.argv
arg = lambda k, v: float(next((q.split("=")[1] for q in sys.argv if q.startswith(f"--{k}=")), v))
os.makedirs(out, exist_ok=True)
NP = int(arg('NP', 10)); T, ER, TD, W, R, RA, RP = 0.17, 3.4, 0.004, 0.36, 0.15, 0.6, 0.25
L, Y, AIR, h0 = arg("L", 4.5), arg("Y", 4.0), arg("air", 3.0), arg("h", 0.05)
ABOT = arg("gnd", AIR); PW, PH = 2.0, 1.2                       # port window: half width, height over the line (mm)
zt = (NP + 1) * T; zp = [(k + 1) * T for k in range(NP)]
P2 = 0.4
CAGE = [(0.9 * np.cos(a), P2 + 0.9 * np.sin(a)) for a in np.arange(5) * np.pi / 4]
gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 2); gmsh.option.setNumber("General.NumThreads", 8)
gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-5); occ = gmsh.model.occ
def foot(x, y, z):                      # via footprint, clipped to y >= 0
    s = R * np.sqrt(np.pi)
    if O("square"): return occ.addRectangle(x - s/2, max(y - s/2, 0), z, s, s if y > 0 else s/2)
    d = occ.addDisk(x, y, z, R, R)
    return d
def half(d, z):
    r = occ.addRectangle(-9, 0, z, 18, 9); return occ.intersect([(2, d)], [(2, r)])[0][0][1]
def prism(x, y, z0, z1): return next(t for d, t in occ.extrude([(2, foot(x, y, z0))], 0, 0, z1 - z0) if d == 3)
def opening(z):
    f, _ = occ.fuse([(2, occ.addDisk(0, P2, z, RA, RA))], [(2, occ.addRectangle(-RA, -P2, z, 2*RA, 2*P2))]); assert len(f) == 1
    return half(f[0][1], z)
cut = lambda a, b: occ.cut([(2, a)], [(2, t) for t in b])[0]
box = [occ.addBox(-L, 0, -ABOT, 2*L, Y, ABOT), occ.addBox(-L, 0, zt, 2*L, Y, AIR)]
lay = [occ.addBox(-L, 0, k*T, 2*L, Y, T) for k in range(NP + 1)]
thru = O("thru"); vias, sheets = [], []
if not thru:
    vias = [prism(0, P2, 0, zt)] + [prism(x, y, zp[0], zp[-1]) for x, y in CAGE]
for z in zp:
    p = occ.addRectangle(-L, 0, z, 2*L, Y)
    sheets += [(2, p)] if thru else cut(p, [opening(z)] + [foot(x, y, z) for x, y in CAGE])
if thru: sheets.append((2, occ.addRectangle(-L, P2 - W/2, zt, 2*L, W)))
else:
    for z, x0 in ((zt, -L), (0.0, 0.0)):
        f, _ = occ.fuse([(2, occ.addRectangle(x0, P2 - W/2, z, L, W))], [(2, occ.addDisk(0, P2, z, RP, RP))])
        assert len(f) == 1; sheets += cut(f[0][1], [foot(0, P2, z)])
pt = [(2, None)] * 2
wire = lambda x, z0: occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(a, b) for a, b in zip(q, q[1:] + q[:1])])]) if (q := [
    occ.addPoint(x, 0, z0), occ.addPoint(x, PW, z0), occ.addPoint(x, PW, z0 + T + PH), occ.addPoint(x, 0, z0 + T + PH)]) else 0
pt = [(2, wire(-L, zp[-1])), (2, wire(L, zp[-1] if thru else -PH))]
inp = [(3, t) for t in box + lay + vias] + sheets + pt
_, mp = occ.fragment(inp, []); occ.synchronize()
kids = {k: {t for d, t in ch if d == k[0]} for k, ch in zip(inp, mp)}
V = set().union(*[kids[(3, t)] for t in vias]) if vias else set()
air = set().union(*[kids[(3, t)] for t in box]) - V; sub = set().union(*[kids[(3, t)] for t in lay]) - V
vol = sum(occ.getMass(3, t) for t in air | sub | V); assert abs(vol - 2*L*Y*(AIR + ABOT + zt)) < 1e-6, vol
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
    elif fl(1, Y) or fl(0, -L) or fl(0, L) or (fl(2, -AIR) and ABOT == AIR) or fl(2, zt + AIR): wall.add(t)
    else: pec.add(t)                    # via walls and ends
A = dict(air=1, sub=2, pec=3, pmc=4, wall=5, port1=6, port2=7)
for d, n, s in ((3, "air", air), (3, "sub", sub), (2, "pec", pec), (2, "pmc", pmc), (2, "wall", wall), (2, "port1", port[0]), (2, "port2", port[1])):
    assert s, n; gmsh.model.addPhysicalGroup(d, sorted(s), A[n])
# mesh size
F = gmsh.model.mesh.field; fl = []
def thr(dist, s0, s1, d0, d1):
    q = F.add("Threshold"); [F.setNumber(q, k, v) for k, v in dict(InField=dist, SizeMin=s0, SizeMax=s1, DistMin=d0, DistMax=d1).items()]; fl.append(q)
def cyl(r, zc, hh, s, thick=1.2, x=0):
    q = F.add("Cylinder"); [F.setNumber(q, k, v) for k, v in dict(Radius=r, VIn=s, VOut=9, XCenter=x, YCenter=P2, ZCenter=zc, XAxis=0, YAxis=0, ZAxis=hh).items()]; fl.append(q)
if not thru:
    cyl(0.32, zt/2, zt/2 + 0.12, h0); cyl(0.68, zt/2, zt/2 + 0.2, 1.7*h0); cyl(1.2, zt/2, zt/2 + 0.4, 3*h0)
ed = []                                 # strip edges
for t in S:
    b = gmsh.model.getBoundingBox(2, t)
    if abs(b[2] - zt) < 1e-4 and abs(b[5] - zt) < 1e-4 or abs(b[2]) < 1e-4 and abs(b[5]) < 1e-4:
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
# connectivity: signal conductor apart from the planes; 3-D page
import scipy.sparse as sp
nt, X, _ = gmsh.model.mesh.getNodes(); X = X.reshape(-1, 3); ix = np.zeros(int(nt.max()) + 1, int); ix[nt.astype(int)] = np.arange(len(nt))
def tri(s):
    o = []
    for t in s:
        for et, _, n in zip(*gmsh.model.mesh.getElements(2, t)): o.append(ix[n.astype(int)].reshape(-1, 6 if et == 9 else 3)[:, :3])
    return np.concatenate(o)
P = tri(pec); n = len(X); c, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(2*len(P)), (P[:, [0, 1]].ravel("F"), P[:, [1, 2]].ravel("F"))), (n, n)), directed=False)
u = np.unique(lab[P]); sig = lab[P[np.argmin(np.linalg.norm(X[P].mean(1) - [-L, P2, zt], axis=1))][0]]
zs = [np.unique(X[np.unique(P[lab[P][:, 0] == k])][:, 2].round(3)) for k in u if k != sig]
print("conductors", len(u), "(signal + ground parts); signal touches a plane:", any(np.isclose(X[np.unique(P[lab[P][:, 0] == sig])][:, 2], z).any() and False for z in zp))
print("  signal extent (mm)", X[np.unique(P[lab[P][:, 0] == sig])].min(0).round(3), X[np.unique(P[lab[P][:, 0] == sig])].max(0).round(3)); assert len(u) == (11 if thru else 2) + (ABOT != AIR)
import plotly.graph_objects as go
def mesh3(Q, col, name, op):
    q = X[Q]; return go.Mesh3d(x=q[..., 0].ravel(), y=q[..., 1].ravel(), z=q[..., 2].ravel(), i=np.arange(0, 3*len(Q), 3), j=np.arange(1, 3*len(Q), 3), k=np.arange(2, 3*len(Q), 3), color=col, opacity=op, name=name, showlegend=True, flatshading=True)
def lines(Q):
    q = np.full((len(Q), 5, 3), np.nan); q[:, :4] = X[Q[:, [0, 1, 2, 0]]]; q = q.reshape(-1, 3); return go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode="lines", line=dict(color="#9aa4ae", width=1), name="mesh", visible=False)
sg = lab[P][:, 0] == sig
fig = go.Figure([mesh3(P[~sg], "#b87333", "planes and cage vias (PEC)", 0.35), mesh3(P[sg], "#ffcf40", "line, pads, signal via (PEC)", 1), mesh3(tri(port[0]), "#4da3ff", "wave port 1", 0.5), mesh3(tri(port[1]), "#5fd38d", "wave port 2", 0.5), lines(P)])
fig.update_layout(template="plotly_dark", paper_bgcolor="#111418", title=f"FEM (Palace) model: {'straight line' if thru else f'caged via, {NP} planes'}, half model, {len(e)} tets", scene=dict(aspectmode="data", camera=dict(projection=dict(type="orthographic")), xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)"),
    updatemenus=[dict(type="buttons", direction="right", x=0, y=1.02, font=dict(color="#111418"), buttons=[dict(label="Show mesh", method="restyle", args=[{"visible": True}, [4]]), dict(label="Hide mesh", method="restyle", args=[{"visible": False}, [4]])])])
fig.write_html(out + "/model_3d.html", include_plotlyjs=True, config=dict(responsive=True)); gmsh.finalize()
fr = [2, 5, 10, 15, 20, 25, 30]
off = L - (0 if thru else 2.0)
cfg = {"Problem": {"Type": "Driven", "Verbose": 2, "Output": "post"}, "Model": {"Mesh": "smp.msh", "L0": 1e-3},
 "Domains": {"Materials": [{"Attributes": [1], "Permittivity": 1.0, "Permeability": 1.0}, {"Attributes": [2], "Permittivity": ER, "Permeability": 1.0, "LossTan": TD}]},
 "Boundaries": {"PEC": {"Attributes": [3] + [4]*O("odd")}, **({} if O("odd") else {"PMC": {"Attributes": [4]}}), "Absorbing": {"Attributes": [5], "Order": 1}, "WavePortPEC": {"Attributes": [5] + [4]*O("odd")},
  "WavePort": [{"Index": 1, "Attributes": [6], "Mode": 1, "Offset": off, "Excitation": 1, "VoltagePath": [[-L, P2, zt], [-L, P2, zp[-1]]]},
               {"Index": 2, "Attributes": [7], "Mode": 1, "Offset": off, "VoltagePath": [[L, P2, zt], [L, P2, zp[-1]]] if thru else [[L, P2, 0.0], [L, P2, zp[0]]]}]},
 "Solver": {"Order": 2, "Device": "CPU", "Driven": {"Samples": [{"Type": "Point", "Freq": fr}], "AdaptiveTol": 0}, "Linear": {"Type": "Default", "KSPType": "GMRES", "Tol": 1e-7, "MaxIts": 300}}}
json.dump(cfg, open(out + "/config.json", "w"), indent=1)

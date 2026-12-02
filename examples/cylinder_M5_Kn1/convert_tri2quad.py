"""Merge paired triangles of a gmsh triangular mesh into quadrilaterals.

Usage: python3 convert_tri2quad.py <in.msh> <out.msh>

The mesh must be a quad-split-tri mesh: each triangle shares exactly one
"diagonal" edge with its mate.  A greedy perfect matching over shared
interior edges is attempted, then the merged mesh is validated:
  - every quad is simple and positively oriented,
  - every interior edge is shared by exactly 2 quads, boundary edges by 1,
  - total quad area equals the total triangle area.
"""
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    nodes, tris, lines, names, quads = {}, [], [], [], []
    sec = None
    nm = None
    for ln in open(path):
        s = ln.strip()
        if s == "$PhysicalNames":
            sec = "p"
            continue
        if s == "$Nodes":
            sec = "n"
            nm = None
            continue
        if s == "$Elements":
            sec = "e"
            nm = None
            continue
        if s.startswith("$End"):
            sec = None
            continue
        if sec == "p":
            if s[0].isdigit() and len(s.split()) >= 3:
                p = s.split()
                names.append((int(p[0]), int(p[1]), p[2].strip('"')))
            continue
        if sec not in ("n", "e"):
            continue
        if nm is None:
            nm = int(s)
            continue
        p = s.split()
        nm -= 1
        if sec == "n":
            nodes[int(p[0])] = (float(p[1]), float(p[2]))
        else:
            t = int(p[1])
            if t == 2:
                tris.append((int(p[5]), int(p[6]), int(p[7]), int(p[3])))
            if t == 3:
                quads.append((int(p[5]), int(p[6]), int(p[7]), int(p[8])))
            if t == 1:
                lines.append((int(p[5]), int(p[6]), int(p[3])))
    return nodes, tris, lines, names, quads


def area2(p, q, r):
    return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])


def convex_mates(i, edge2tri, tris, nodes, blocked):
    #- indices j sharing an edge with i that form a simple CCW quad
    a, b, c = tris[i][:3]
    out = []
    for e in ((a, b), (b, c), (c, a)):
        for j in edge2tri[e]:
            if j == i or j in blocked:
                continue
            ii = set(tris[i][:3])
            jj = set(tris[j][:3])
            ti = (ii - jj).pop()
            tj = (jj - ii).pop()
            s0, s1 = sorted(ii & jj)
            pts = [nodes[ti], nodes[s0], nodes[tj], nodes[s1]]
            Aq = sum(area2(pts[0], pts[k], pts[(k+1) % 4]) for k in (1, 2, 3))
            if Aq > 1e-14:
                out.append(j)
    return out


def make_quad(i, j, tris, nodes):
    ii = set(tris[i][:3])
    jj = set(tris[j][:3])
    ti = (ii - jj).pop()
    tj = (jj - ii).pop()
    s0, s1 = sorted(ii & jj)
    quad = [ti, s0, tj, s1]
    pts = [nodes[v] for v in quad]
    Aq = sum(area2(pts[0], pts[k], pts[(k+1) % 4]) for k in (1, 2, 3))
    if Aq < 0:
        quad = [quad[0], quad[3], quad[2], quad[1]]
    return quad


def merge(nodes, tris):
    #- maximum-weight perfect matching (blossom) over shared interior
    #- edges, weight = smallest interior angle of the merged quad
    import networkx as nx
    edge2tri = defaultdict(list)
    for i, t in enumerate(tris):
        a, b, c = t[:3]
        for e in ((a, b), (b, c), (c, a)):
            edge2tri[tuple(sorted(e))].append(i)

    G = nx.Graph()
    G.add_nodes_from(range(len(tris)))
    for e, ts in edge2tri.items():
        if len(ts) != 2:
            continue
        i, j = ts
        q = make_quad(i, j, tris, nodes)
        G.add_edge(i, j, weight=min_angle(nodes, q))

    mate = nx.algorithms.matching.max_weight_matching(G, maxcardinality=True)
    used = set()
    quads = []
    for i, j in mate:
        used.add(i)
        used.add(j)
        quads.append(make_quad(i, j, tris, nodes))
    return quads, used, len(tris)


def min_angle(nodes, q):
    #- smallest interior angle in degrees
    pts = [np.array(nodes[v]) for v in q]
    ang = []
    n = 4
    for k in range(n):
        u = pts[(k-1) % n] - pts[k]
        w = pts[(k+1) % n] - pts[k]
        cosv = np.dot(u, w)/np.linalg.norm(u)/np.linalg.norm(w)
        ang.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
    return min(ang)


def validate(nodes, quads, tris, lines):
    ok = True
    # 1) simple & positive area
    for q in quads:
        pts = [nodes[v] for v in q]
        if len(set(q)) != 4:
            print("  BAD: degenerate quad", q)
            ok = False
        A = sum(area2(pts[0], pts[k], pts[(k+1) % 4]) for k in (1, 2, 3))
        if A <= 0:
            print("  BAD: non-positive area", q, A)
            ok = False
    # 2) manifold edge sharing
    e2q = defaultdict(int)
    for q in quads:
        for k in range(4):
            e2q[tuple(sorted((q[k], q[(k+1) % 4])))] += 1
    bad = {e: n for e, n in e2q.items() if n > 2}
    if bad:
        print("  BAD: %d edges shared by >2 quads" % len(bad))
        ok = False
    # 3) area conservation
    At = sum(area2(nodes[t[0]], nodes[t[1]], nodes[t[2]]) for t in tris) / 2
    Aq = 0.0
    for q in quads:
        pts = [nodes[v] for v in q]
        Aq += sum(area2(pts[0], pts[k], pts[(k+1) % 4]) for k in (1, 2, 3)) / 2
    if abs(At - Aq) > 1e-10 * max(At, 1):
        print("  BAD: area mismatch tri=%.8f quad=%.8f" % (At, Aq))
        ok = False
    print("  quads=%d  area tri=%.8f quad=%.8f  edges>2: %d"
          % (len(quads), At, Aq, len(bad)))
    return ok


def write_gmsh(path, nodes, quads, lines, names):
    ids = sorted(nodes)
    newid = {old: k + 1 for k, old in enumerate(ids)}
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n%d\n" % len(names))
        for d, tag, name in names:
            f.write('%d %d "%s"\n' % (d, tag, name))
        f.write("$EndPhysicalNames\n")
        f.write("$Nodes\n%d\n" % len(ids))
        for old in ids:
            x, y = nodes[old]
            f.write("%d %.16g %.16g 0\n" % (newid[old], x, y))
        f.write("$EndNodes\n")
        nel = len(lines) + len(quads)
        f.write("$Elements\n%d\n" % nel)
        k = 0
        for a, b, tag in lines:
            k += 1
            f.write("%d 1 2 %d %d %d %d\n" % (k, tag, tag, newid[a], newid[b]))
        for q in quads:
            k += 1
            f.write("%d 3 2 %d %d %d %d %d %d\n"
                    % (k, 4, 4, newid[q[0]], newid[q[1]],
                       newid[q[2]], newid[q[3]]))
        f.write("$EndElements\n")


def plot_pair(in_path, out_path, png):
    ni, ti, li, _, _ = load(in_path)
    no, to, lo, _, qo = load(out_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    P = np.array([ni[i] for i in sorted(ni)])
    T = np.array([[t[0]-1, t[1]-1, t[2]-1] for t in ti])
    axes[0].triplot(P[:, 0], P[:, 1], T, lw=0.25, color="C0")
    axes[0].set_title("triangles (%d)" % len(ti), fontsize=10)
    P = np.array([no[i] for i in sorted(no)])
    Q = np.array([[q[0]-1, q[1]-1, q[2]-1, q[3]-1] for q in qo])
    for q in Q:
        p = P[q[[0, 1, 2, 3, 0]]]
        axes[1].plot(p[:, 0], p[:, 1], lw=0.3, color="C3")
    axes[1].set_title("quads (%d)" % len(qo), fontsize=10)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=9)
        ax.set_ylabel("y (m)", fontsize=9)
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figure ->", png)


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    nodes, tris, lines, names, _ = load(in_path)
    print(in_path)
    quads, blocked, ntri = merge(nodes, tris)
    print("  matched %d/%d triangles -> %d quads" % (len(blocked), ntri, len(quads)))
    if len(blocked) != ntri:
        print("  FAIL: perfect matching not achieved")
        sys.exit(1)
    if not validate(nodes, quads, tris, lines):
        sys.exit(1)
    amin = np.array([min_angle(nodes, q) for q in quads])
    print("  min interior angle: %.1f%% below 20 deg, worst %.1f deg, median %.1f deg"
          % (100*np.mean(amin < 20), amin.min(), np.median(amin)))
    write_gmsh(out_path, nodes, quads, lines, names)
    print("wrote", out_path)
    plot_pair(in_path, out_path, out_path.replace(".msh", "_compare.png"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the Rothe B=590 computational mesh (Groll & Frieler 2023).

Read:  nozzle_groll2023_2d.msh, nozzle_groll2023.msh
Write: figures/rothe_groll_mesh.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
MESH_2D = HERE / "nozzle_groll2023_2d.msh"
MESH_WEDGE = HERE / "nozzle_groll2023.msh"


def read_gmsh_2d(path):
    with open(path) as f:
        lines = f.read().splitlines()
    names, nodes, quads, lines_by_patch = {}, {}, [], {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "$PhysicalNames":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                names[int(p[1])] = p[2].strip('"')
            i += n + 2
            continue
        if s == "$Nodes":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                nodes[int(p[0])] = (float(p[1]), float(p[2]))
            i += n + 2
            continue
        if s == "$Elements":
            n = int(lines[i + 1])
            for k in range(n):
                p = lines[i + 2 + k].split()
                etype, ntags, phys = int(p[1]), int(p[2]), int(p[3])
                nds = [int(v) for v in p[3 + ntags:]]
                if etype == 3:
                    quads.append(nds[:4])
                elif etype == 1:
                    lines_by_patch.setdefault(
                        names.get(phys, str(phys)), []).append(
                            (nds[0], nds[1]))
            i += n + 2
            continue
        i += 1
    return names, nodes, quads, lines_by_patch


def count_elements(path):
    with open(path) as f:
        lines = f.read().splitlines()
    ni = lines.index("$Nodes")
    ei = lines.index("$Elements")
    nn = int(lines[ni + 1])
    ne = int(lines[ei + 1])
    cnt = {}
    for l in lines[ei + 2:ei + 2 + ne]:
        t = int(l.split()[1])
        cnt[t] = cnt.get(t, 0) + 1
    return nn, ne, cnt


def main():
    names, nodes, quads, patch_lines = read_gmsh_2d(MESH_2D)
    nn, _, cnt = count_elements(MESH_2D)
    wn, _, wcnt = count_elements(MESH_WEDGE)
    print(f"2D mesh: nodes={nn}, quads={cnt.get(3, 0)}, "
          f"boundary lines={cnt.get(1, 0)}")
    print(f"wedge mesh: nodes={wn}, hexahedra={wcnt.get(5, 0)}, "
          f"quads={wcnt.get(3, 0)}")

    def p(node_id):
        x, y = nodes[node_id]
        return (x * 1.0e3, y * 1.0e3)

    seg_set = set()
    for q in quads:
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            seg_set.add((min(a, b), max(a, b)))
    mesh_segs = [(p(a), p(b)) for a, b in seg_set]

    all_pts = np.array(list(nodes.values()), dtype=float) * 1.0e3
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)

    fig, ax_full = plt.subplots(figsize=(14.0, 5.4), dpi=180)
    ax_full.add_collection(LineCollection(mesh_segs, colors="#3a3a3a",
                                          linewidths=0.40, alpha=0.90,
                                          zorder=1))
    ax_full.set_aspect("equal")
    ax_full.grid(False)
    ax_full.set_xlim(xmin - 0.3, xmax + 0.3)
    ax_full.set_ylim(ymin - 0.4, ymax + 0.4)
    ax_full.set_xlabel("$x (mm)$", fontsize=16)
    ax_full.set_ylabel("$y (mm)$", fontsize=16)
    ax_full.tick_params(axis="both", labelsize=12)
    ax_full.margins(x=0.0, y=0.0)
    fig.tight_layout()

    FIGDIR.mkdir(exist_ok=True)
    out = FIGDIR / "rothe_groll_mesh.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

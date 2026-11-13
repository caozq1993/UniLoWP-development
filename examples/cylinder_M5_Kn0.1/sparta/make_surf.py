#!/usr/bin/env python3
"""Write a 2d SPARTA SURF file for a circle of radius R (line segments).

usage: make_surf.py R nseg out

The points go counter-clockwise (the natural SPARTA example ordering), so the
right-hand-rule normal of every segment points INWARD; read the file with
`read_surf ... invert` to flip it outward for a solid cylinder.
"""
import math
import sys

R = float(sys.argv[1])
n = int(sys.argv[2])
out = sys.argv[3]

with open(out, "w") as f:
    f.write("circle R=%g, %d line segments, counter-clockwise\n" % (R, n))
    f.write("%d points\n" % n)
    f.write("%d lines\n\n" % n)
    f.write("Points\n\n")
    for i in range(n):
        t = 2.0 * math.pi * i / n
        f.write("%d %.12g %.12g\n" % (i + 1, R * math.cos(t), R * math.sin(t)))
    f.write("\nLines\n\n")
    for i in range(n):
        f.write("%d %d %d\n" % (i + 1, i + 1, (i + 1) % n + 1))

print("wrote %s: R=%g nseg=%d" % (out, R, n))

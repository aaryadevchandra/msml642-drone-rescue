"""Geodesic distance-to-target over free space, for potential-based shaping."""
import heapq
import numpy as np


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


class GeodesicField:
    """
    boxes: list of (centre_xyz, half_extents_xyz, quaternion_xyzw) — the same
           tuples you pass to createMultiBody in _addObstacles().
    """

    _NB = None

    def __init__(self, lo, hi, cell, boxes, drone_radius=0.15):
        self.lo = np.asarray(lo, float)
        self.cell = float(cell)
        self.shape = tuple(np.ceil((np.asarray(hi, float) - self.lo) / cell).astype(int))
        self.occ = self._occupancy(boxes, drone_radius)
        self.field = None

    # ---------------------------------------------------------------- geometry
    def _occupancy(self, boxes, pad):
        """Only test voxels inside each box's world AABB, not the whole grid."""
        occ = np.zeros(self.shape, bool)
        shp = np.array(self.shape)
        for centre, half, quat in boxes:
            R = _quat_to_mat(quat)
            centre = np.asarray(centre, float)
            half = np.asarray(half, float) + pad
            ext = np.abs(R) @ half                              # world AABB half-size
            lo_i = np.maximum(((centre - ext - self.lo) / self.cell).astype(int), 0)
            hi_i = np.minimum(((centre + ext - self.lo) / self.cell).astype(int) + 2, shp)
            if np.any(lo_i >= hi_i):
                continue
            axes = [self.lo[d] + (np.arange(lo_i[d], hi_i[d]) + 0.5) * self.cell
                    for d in range(3)]
            g = np.meshgrid(*axes, indexing="ij")
            pts = np.stack([a.ravel() for a in g], axis=1)
            inside = np.all(np.abs((pts - centre) @ R) <= half, axis=1)
            occ[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]] |= \
                inside.reshape([len(a) for a in axes])
        return occ

    # ---------------------------------------------------------------- the fill
    @classmethod
    def _neighbours(cls):
        if cls._NB is None:
            cls._NB = [(i, j, k, float(np.linalg.norm((i, j, k))))
                       for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                       if (i, j, k) != (0, 0, 0)]
        return cls._NB

    def _nearest_free(self, c):
        if not self.occ[c]:
            return c
        for r in range(1, 25):
            lo = [max(0, c[d] - r) for d in range(3)]
            hi = [min(self.shape[d], c[d] + r + 1) for d in range(3)]
            sub = self.occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            free = np.argwhere(~sub)
            if len(free):
                best = free[np.argmin(np.abs(free + lo - np.array(c)).sum(1))]
                return tuple(best + lo)
        raise RuntimeError("no free cell near target — obstacles fully enclose it")

    def build(self, targets):
        """Multi-source Dijkstra: field holds distance to the NEAREST target."""
        d = np.full(self.shape, np.inf)
        pq = []
        for t in np.atleast_2d(np.asarray(targets, float)):
            c = self._nearest_free(self.index(t))
            d[c] = 0.0
            heapq.heappush(pq, (0.0, c))

        nb, occ, (sx, sy, sz), cell = self._neighbours(), self.occ, self.shape, self.cell
        while pq:
            dist, (a, b, c) = heapq.heappop(pq)
            if dist > d[a, b, c]:
                continue
            for i, j, k, w in nb:
                x, y, z = a + i, b + j, c + k
                if 0 <= x < sx and 0 <= y < sy and 0 <= z < sz and not occ[x, y, z]:
                    nd = dist + w * cell
                    if nd < d[x, y, z]:
                        d[x, y, z] = nd
                        heapq.heappush(pq, (nd, (x, y, z)))

        self.field = d
        finite = d[np.isfinite(d)]
        self._lookup = np.where(np.isinf(d), finite.max() * 1.5 if finite.size else 1e3, d)
        return self

    # ---------------------------------------------------------------- queries
    def index(self, pos):
        i = ((np.asarray(pos, float) - self.lo) / self.cell).astype(int)
        return tuple(np.clip(i, 0, np.array(self.shape) - 1))

    def distance(self, pos):
        """Trilinearly interpolated. Nearest-cell lookup would make the potential
        piecewise constant: no shaping inside a cell, a spike at every boundary."""
        c = (np.asarray(pos, float) - self.lo) / self.cell - 0.5
        c = np.clip(c, 0.0, np.array(self.shape, float) - 1.001)
        i0 = c.astype(np.intp)
        i1 = np.minimum(i0 + 1, np.array(self.shape) - 1)
        f = c - i0
        g = self._lookup
        c00 = g[i0[0], i0[1], i0[2]] * (1 - f[2]) + g[i0[0], i0[1], i1[2]] * f[2]
        c01 = g[i0[0], i1[1], i0[2]] * (1 - f[2]) + g[i0[0], i1[1], i1[2]] * f[2]
        c10 = g[i1[0], i0[1], i0[2]] * (1 - f[2]) + g[i1[0], i0[1], i1[2]] * f[2]
        c11 = g[i1[0], i1[1], i0[2]] * (1 - f[2]) + g[i1[0], i1[1], i1[2]] * f[2]
        c0 = c00 * (1 - f[1]) + c01 * f[1]
        c1 = c10 * (1 - f[1]) + c11 * f[1]
        return float(c0 * (1 - f[0]) + c1 * f[0])

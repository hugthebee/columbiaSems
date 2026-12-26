"""
Grasp rectangle geometry for the Cornell dataset.

A grasp rectangle is stored as 4 corner points in (row, col) pixel coordinates,
in the order they appear in the Cornell label file:
    p0 -> p1 : the gripper-opening direction ("length", the distance the jaws open)
    p1 -> p2 : the jaw-size direction ("width" of each jaw plate)

Conventions follow the official GR-ConvNet code [2] so our numbers are comparable:
    angle  = direction of p0 -> p1, measured counter-clockwise from the image x-axis
             (rows point down, so dy is negated), wrapped to [-pi/2, pi/2)
    length = |p1 - p0|  (this is what the "width" output map predicts: gripper opening)
    width  = |p2 - p1|
"""
import numpy as np
import cv2


class GraspRect:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64).reshape(4, 2)  # (row, col)

    # ---------- derived quantities ----------
    @property
    def center(self):
        return self.points.mean(axis=0)

    @property
    def angle(self):
        dx = self.points[1, 1] - self.points[0, 1]
        dy = self.points[1, 0] - self.points[0, 0]
        return (np.arctan2(-dy, dx) + np.pi / 2) % np.pi - np.pi / 2

    @property
    def length(self):
        return float(np.linalg.norm(self.points[1] - self.points[0]))

    @property
    def width(self):
        return float(np.linalg.norm(self.points[2] - self.points[1]))

    # ---------- construction from parameters ----------
    @classmethod
    def from_params(cls, center, angle, length, width):
        """Rectangle from (centre (row, col), angle, length, width). Same layout as the official code."""
        cy, cx = center
        xo, yo = np.cos(angle), np.sin(angle)
        y1, x1 = cy + length / 2 * yo, cx - length / 2 * xo
        y2, x2 = cy - length / 2 * yo, cx + length / 2 * xo
        return cls([[y1 - width / 2 * xo, x1 - width / 2 * yo],
                    [y2 - width / 2 * xo, x2 - width / 2 * yo],
                    [y2 + width / 2 * xo, x2 + width / 2 * yo],
                    [y1 + width / 2 * xo, x1 + width / 2 * yo]])

    def compact(self):
        """The central third of the rectangle along its length (used to draw the Q target)."""
        return GraspRect.from_params(self.center, self.angle, self.length / 3, self.width)

    # ---------- transforms (return a new rectangle) ----------
    def offset(self, d_row, d_col):
        return GraspRect(self.points + np.array([d_row, d_col]))

    def rot90(self, k, size):
        """Match np.rot90(img, k) on a size x size image (k quarter turns counter-clockwise)."""
        p = self.points.copy()
        for _ in range(k % 4):
            p = np.stack([size - 1 - p[:, 1], p[:, 0]], axis=1)
        return GraspRect(p)

    def scale(self, s, d_row=0.0, d_col=0.0):
        """Match cropping rows/cols starting at (d_row, d_col) and resizing by factor s (cv2 pixel-centre convention)."""
        p = (self.points - np.array([d_row, d_col]) + 0.5) * s - 0.5
        return GraspRect(p)

    # ---------- rasterising ----------
    def polygon_mask(self, shape):
        """Boolean mask of the pixels inside this rectangle, for an image of the given (rows, cols)."""
        mask = np.zeros(shape, dtype=np.uint8)
        shift = 4  # sub-pixel accuracy for fillPoly
        pts = np.round(self.points[:, ::-1] * (1 << shift)).astype(np.int32)  # (x, y) for OpenCV
        cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=shift)
        return mask.astype(bool)

    def __repr__(self):
        c = self.center
        return (f"GraspRect(center=({c[0]:.1f},{c[1]:.1f}), angle={np.degrees(self.angle):.1f}deg, "
                f"length={self.length:.1f}, width={self.width:.1f})")


def load_cornell_rects(path):
    """Read a pcdNNNNcpos.txt / cneg.txt file.

    Returns (rects, n_dropped). A rectangle is dropped if any corner is NaN/inf or it is degenerate
    (an edge shorter than 1 pixel).
    """
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    rects, dropped = [], 0
    for i in range(0, len(lines) - 3, 4):
        try:
            pts = np.array([[float(l[1]), float(l[0])] for l in lines[i:i + 4]])  # file is "x y" -> (row, col)
        except (ValueError, IndexError):
            dropped += 1
            continue
        if not np.all(np.isfinite(pts)):
            dropped += 1
            continue
        r = GraspRect(pts)
        if r.length < 1 or r.width < 1:
            dropped += 1
            continue
        rects.append(r)
    return rects, dropped


def draw_targets(rects, size):
    """Ground-truth maps for the network (section 5.2 of the README).

    Returns four float32 arrays of shape (size, size):
        q     : 1 inside the central third of every rectangle, else 0
        cos2  : cos(2 * angle) inside, 1 outside
        sin2  : sin(2 * angle) inside, 0 outside
        width : gripper opening (rect length) / (size / 2), clipped to [0, 1]
    Where rectangles overlap, the later one wins (as in the official code).
    """
    q = np.zeros((size, size), np.float32)
    ang = np.zeros((size, size), np.float32)
    w = np.zeros((size, size), np.float32)
    for r in rects:
        m = r.compact().polygon_mask((size, size))
        q[m] = 1.0
        ang[m] = r.angle
        w[m] = r.length
    w = np.clip(w, 0.0, size / 2) / (size / 2)
    # Like the official code, the angle map is 0 outside grasps, so cos2 = 1 and sin2 = 0 there.
    return q, np.cos(2 * ang).astype(np.float32), np.sin(2 * ang).astype(np.float32), w.astype(np.float32)

"""Real 20 Newsgroups map for the slides: a fast point cloud plus helpers for topics, hulls and labels.

Data comes from prep/fit_20ng.py and prep/queries.py (files in data/).
"""

import itertools
import json
from functools import lru_cache

import numpy as np
from manim import *
from manim.camera.camera import Camera
from scipy.spatial import ConvexHull

from review_common import ACCENT_COLOR, DEFAULT_COLOR, HERE, HIGHLIGHT_COLOR, crisp_text

DATA = HERE / "data"
NOISE_RGB = np.array(color_to_rgb(ManimColor("#dde1ea")))
BACKGROUND_RGB = np.array(color_to_rgb(WHITE))
TOP_PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#b07aa1", "#9c755f", "#ff9da7"]


# ---------------------------------------------------------------------------
# Cairo point-cloud patches: round points, drawn in painter's order
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _disc_nudges(thickness):
    r = range(-thickness // 2 + 1, thickness // 2 + 1)
    nudges = [(dy, dx) for dy, dx in itertools.product(r, r) if dx * dx + dy * dy <= (thickness / 2.0) ** 2]
    return np.array(nudges) if nudges else np.array([[0, 0]])


def _display_point_cloud(self, pmobject, points, rgbas, thickness, pixel_array):
    if len(points) == 0:
        return
    coords = self.points_to_pixel_coords(pmobject, points)
    nudges = self.get_thickening_nudges(thickness)
    coords = (coords[:, None, :] + nudges[None, :, :]).reshape(-1, 2)
    rgbas = np.repeat((self.rgb_max_val * rgbas).astype(self.pixel_array_dtype), len(nudges), axis=0)
    keep = self.on_screen_pixels(coords)
    coords, rgbas = coords[keep], rgbas[keep]
    height, width, depth = pixel_array.shape
    flat = pixel_array.reshape((height * width, depth))
    flat[(coords[:, 0] + width * coords[:, 1]).astype(int)] = rgbas
    pixel_array[:, :] = flat.reshape((height, width, depth))


Camera.get_thickening_nudges = lambda self, t: _disc_nudges(int(t))
Camera.display_point_cloud = _display_point_cloud


class PMRecolor(Animation):
    """Blend point colours to a target; Cairo ignores point alpha, so fades blend towards white."""

    def __init__(self, mob, target_rgb, **kwargs):
        self._target = np.broadcast_to(np.asarray(target_rgb, dtype=float), (len(mob.rgbas), 3)).copy()
        kwargs.setdefault("suspend_mobject_updating", False)
        super().__init__(mob, **kwargs)

    def create_starting_mobject(self):
        return Mobject()

    def begin(self):
        self._start = self.mobject.rgbas[:, :3].copy()
        self.mobject.rgbas[:, 3] = 1.0
        super().begin()

    def interpolate_mobject(self, alpha):
        # alpha runs past 1 when a longer animation shares the play call
        alpha = self.rate_func(min(max(alpha, 0.0), 1.0))
        self.mobject.rgbas[:, :3] = (1 - alpha) * self._start + alpha * self._target


def blend(rgb, amount, towards=BACKGROUND_RGB):
    return (1 - amount) * np.asarray(rgb) + amount * towards


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class Corpus:
    def __init__(self, prefix="20ng"):
        arrays = np.load(DATA / f"{prefix}_toponymy.npz")
        self.coords = arrays["coords"].astype(float)
        self.labels = arrays["labels"].astype(int)
        self.newsgroup = arrays["newsgroup"] if "newsgroup" in arrays.files else None
        self.excerpt = arrays["excerpt"]
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())
        self.meta = topics["meta"]
        self.nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
        queries = DATA / f"{prefix}_queries.json"
        self.queries = json.loads(queries.read_text()) if queries.exists() else {}
        self.n_layers = self.labels.shape[0]

    def node(self, layer, cluster):
        return self.nodes[(layer, cluster)]

    def name(self, layer, cluster):
        name = self.nodes[(layer, cluster)]["name"]
        return name[:1].upper() + name[1:]

    def members(self, layer, cluster):
        return np.flatnonzero(self.labels[layer] == cluster)

    def top_ancestor(self, layer, cluster):
        key = (layer, cluster)
        while self.nodes[key]["parent"] and self.nodes[key]["parent"][0] < self.n_layers:
            key = tuple(self.nodes[key]["parent"])
        return key

    def top_topics(self):
        top = self.n_layers - 1
        return sorted((k for k in self.nodes if k[0] == top), key=lambda k: -self.nodes[k]["size"])


@lru_cache(maxsize=None)
def corpus(prefix="20ng"):
    return Corpus(prefix)


# ---------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------
class RealMap:
    def __init__(self, data=None, width=11.0, height=5.8, center=ORIGIN, point_px=2.6, indices=None, fit="all", pct=0.5):
        self.data = data or corpus()
        self.idx = np.arange(len(self.data.coords)) if indices is None else np.asarray(indices)
        xy = self.data.coords[self.idx]
        frame = self.data.coords if fit == "all" else xy
        lo, hi = np.percentile(frame, pct, axis=0), np.percentile(frame, 100 - pct, axis=0)
        scale = min(width / (hi[0] - lo[0]), height / (hi[1] - lo[1]))
        mid = (lo + hi) / 2
        self._to_scene = lambda p: np.column_stack([(p[:, 0] - mid[0]) * scale, (p[:, 1] - mid[1]) * scale, np.zeros(len(p))]) + np.asarray(center)
        self.points = self._to_scene(xy)
        thickness = max(1, round(point_px * config.pixel_height / 720))
        self.cloud = PMobject(stroke_width=thickness)
        self.top_colour = {k: np.array(color_to_rgb(ManimColor(TOP_PALETTE[i % len(TOP_PALETTE)]))) for i, k in enumerate(self.data.top_topics())}
        self.base_rgb = self.layer_rgb(self.data.n_layers - 1)
        self.cloud.add_points(self.points, rgbas=np.column_stack([self.base_rgb, np.ones(len(self.points))]))

    # -- colours ---------------------------------------------------------
    def topic_rgb(self, layer, cluster):
        top = self.data.top_ancestor(layer, cluster)
        base = self.top_colour.get(top, np.array(color_to_rgb(ACCENT_COLOR)))
        if layer == top[0]:
            return base
        siblings = sorted(k for k in self.data.nodes if k[0] == layer and self.data.top_ancestor(*k) == top)
        shade = (siblings.index((layer, cluster)) % 4) / 3.0 if (layer, cluster) in siblings else 0
        return blend(base, 0.12 + 0.3 * shade) if shade < 0.5 else base * (0.95 - 0.25 * (shade - 0.5))

    def layer_rgb(self, layer):
        labels = self.data.labels[layer][self.idx]
        rgb = np.tile(NOISE_RGB, (len(labels), 1))
        for c in np.unique(labels[labels >= 0]):
            rgb[labels == c] = self.topic_rgb(layer, int(c))
        return rgb

    def grey_rgb(self):
        return np.tile(blend(np.array(color_to_rgb(DEFAULT_COLOR)), 0.72), (len(self.idx), 1))

    def highlight_rgb(self, original_idx, colour=HIGHLIGHT_COLOR, base=None, dim=0.75):
        base = self.base_rgb if base is None else base
        rgb = blend(base, dim)
        mask = np.isin(self.idx, original_idx)
        rgb[mask] = np.array(color_to_rgb(ManimColor(colour)))
        return rgb

    def recolor(self, rgb, **kwargs):
        return PMRecolor(self.cloud, rgb, **kwargs)

    def appear(self, rgb=None, **kwargs):
        """Fade in from white; add self.cloud to the scene before playing."""
        target = self.cloud.rgbas[:, :3].copy() if rgb is None else rgb
        self.cloud.rgbas[:, :3] = 1.0
        return PMRecolor(self.cloud, target, **kwargs)

    def front(self, original_idx):
        """Draw these points last so they sit on top."""
        mask = np.isin(self.idx, original_idx)
        order = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)])
        self.cloud.points = self.cloud.points[order]
        self.cloud.rgbas = self.cloud.rgbas[order]
        self.idx, self.points, self.base_rgb = self.idx[order], self.points[order], self.base_rgb[order]

    # -- geometry --------------------------------------------------------
    def scene_xy(self, original_idx):
        return self._to_scene(self.data.coords[np.atleast_1d(original_idx)])

    def topic_points(self, layer, cluster):
        return self.scene_xy(self.data.members(layer, cluster))

    def centre(self, layer, cluster):
        return np.median(self.topic_points(layer, cluster), axis=0)

    def hull(self, layer, cluster, colour=None, trim=0.9, buff=0.12, width=3):
        pts = self.topic_points(layer, cluster)[:, :2]
        d = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        pts = pts[d <= np.quantile(d, trim)]
        corners = pts[ConvexHull(pts).vertices]
        centre = corners.mean(axis=0)
        corners = centre + (corners - centre) * (1 + buff / max(np.linalg.norm(corners - centre, axis=1).mean(), 1e-6))
        colour = colour or ManimColor(rgb_to_hex(self.topic_rgb(layer, cluster)))
        shape = Polygon(*[np.array([x, y, 0]) for x, y in corners], color=colour, stroke_width=width)
        return shape.round_corners(radius=0.12)

    def label(self, layer, cluster, size=20, colour=DEFAULT_COLOR, wrap=24, at=None, title=False):
        import textwrap

        name = self.data.name(layer, cluster)
        if title:
            small = {"a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with"}
            name = " ".join(w if i and w in small else w[:1].upper() + w[1:] for i, w in enumerate(name.split()))
        lines = textwrap.wrap(name, wrap)
        text = VGroup(*[crisp_text(line, size, color=colour) for line in lines]).arrange(DOWN, buff=0.04)
        backing = BackgroundRectangle(text, color=WHITE, fill_opacity=0.75, buff=0.05)
        return VGroup(backing, text).move_to(self.centre(layer, cluster) if at is None else at)

    def labels(self, keys, size=18, wrap=24, gap=0.06, steps=200, title=False):
        """Labels at topic centres, nudged apart until no two overlap."""
        return separate(VGroup(*[self.label(*k, size=size, wrap=wrap, title=title) for k in keys]), gap, steps)


def separate(group, gap=0.06, steps=200):
    """Nudge the members of a VGroup apart until no two bounding boxes overlap."""
    for _ in range(steps):
        moved = False
        for a, b in itertools.combinations(group, 2):
            dx = (a.width + b.width) / 2 + gap - abs(a.get_x() - b.get_x())
            dy = (a.height + b.height) / 2 + gap - abs(a.get_y() - b.get_y())
            if dx > 0 and dy > 0:
                moved = True
                if dy <= dx:
                    sign = 1 if a.get_y() >= b.get_y() else -1
                    a.shift(UP * sign * dy / 2)
                    b.shift(DOWN * sign * dy / 2)
                else:
                    sign = 1 if a.get_x() >= b.get_x() else -1
                    a.shift(RIGHT * sign * dx / 2)
                    b.shift(LEFT * sign * dx / 2)
        if not moved:
            break
    return group

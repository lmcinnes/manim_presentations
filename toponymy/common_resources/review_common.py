"""Shared helpers for the Toponymy research review deck.

Scenes import this module, which applies the root TIMC theme on import.
"""

import json
import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # the repository root, for config.py

from config import (  # noqa: E402
    ACCENT_COLOR,
    COLOR_CYCLE,
    DEFAULT_COLOR,
    HIGHLIGHT_COLOR,
    TIMCSlide,
    apply_defaults,
)

apply_defaults()

from speaker_notes import NOTES  # noqa: E402

ASSETS = HERE / "assets"
IMG_UN_COMPARISON = ASSETS / "un-thematic-vs-semantic.png"
IMG_DEPENDENTS_MAP = ASSETS / "umap_github_dependencies.png"
IMG_CITATION_MAP = ASSETS / "healy_citation_map.png"
CITATION_MAP_BOX = (40, 118, 605, 630)  # plot area, without the figure's title and frame
IMG_FOCUSEDLEAP = ASSETS / "toponymy_focusedleap.png"
IMG_CLOUDTRAIL = ASSETS / "CloudTrail_cyber_toponymy.png"
IMG_OLD_ARCHITECTURE = ASSETS / "toponymy_old_architecture.png"
IMG_NEW_ARCHITECTURE = ASSETS / "ToponymyAnnotationCartoon_simpler_no_background.png"
IMG_EXECUTOR = ASSETS / "Toponymy_executor.png"
IMG_TOPONYMY_LOGO = ASSETS / "toponymy_text_horizontal.png"
IMG_20NG_MAP = ASSETS / "Interactive_20newsgroups_with_tree_example.png"
IMG_QUERY_SCHEMA = (
    ASSETS / "kalebruscitti-thematic-search-8150300/docs/source/data_migrations.PNG"
)
IMG_QUERY_ENTRIES = ASSETS / "kalebruscitti-thematic-search-8150300/docs/source/query_entries.PNG"

MONO_FONT = "DejaVu Sans Mono"
SC_FONT = "Marcellus SC"

SECTIONS = [
    "Making Collections\nLegible",
    "Taking It to\nCyber Data",
    "An Extensible\nArchitecture",
    "Beyond the Map",
    "Toponymy\nfor Search",
    "Agentic\nToponymy",
    "Future\nDirections",
    "Are the Names\nAny Good?",
    "Agents Put to\nthe Test",
]

REPEL_COLOR = COLOR_CYCLE[3]  # rose: outliers, leakage, "strict" answers
BROAD_COLORS = [COLOR_CYCLE[0], COLOR_CYCLE[2], COLOR_CYCLE[4]]

# Illustrative collection used throughout; not real data.
BROAD_NAMES = ["Trade and Economy", "Conflict and Security", "Environment"]
TOPIC_NAMES = [
    "Tariffs",
    "Development Finance",
    "Labour Markets",
    "Peacekeeping Missions",
    "Arms Control",
    "Sanctions",
    "Climate Policy",
    "Oceans",
    "Biodiversity",
]
PEACEKEEPING = 3


# ===========================================================================
# Text and small widgets
# ===========================================================================
def crisp_text(text, font_size=36, **kwargs):
    """Text laid out large and scaled down, which keeps Marcellus spacing even."""
    render_size = max(float(font_size), 96.0)
    mob = Text(text, font_size=render_size, **kwargs)
    if render_size != font_size:
        mob.scale(font_size / render_size)
    return mob


def crisp_lines(lines, font_size=30, buff=0.15, aligned_edge=LEFT, **kwargs):
    group = VGroup(*[crisp_text(line, font_size, **kwargs) for line in lines])
    return group.arrange(DOWN, aligned_edge=aligned_edge, buff=buff)


def headline(text, size=46, max_width=11.5):
    mob = crisp_text(text, size)
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob.to_edge(UP, buff=1.0)


def caption(text, size=26, color=ACCENT_COLOR):
    return crisp_text(text, size, color=color)


def box(label, width=3.2, height=1.0, color=DEFAULT_COLOR, size=28, fill=None, dashed=False, font=None):
    rect = RoundedRectangle(corner_radius=0.15, width=width, height=height, color=color, stroke_width=3)
    if dashed:
        rect = DashedVMobject(rect, num_dashes=40)
    elif fill is not None:
        rect.set_fill(fill, opacity=0.15)
    lines = label.split("\n")
    text = crisp_lines(lines, size, buff=0.08, aligned_edge=ORIGIN, **({"font": font} if font else {}))
    limit = width - 0.3
    if text.width > limit:
        text.scale_to_fit_width(limit)
    text.move_to(rect.get_center())
    return VGroup(rect, text)


def flow_arrow(start, end, color=ACCENT_COLOR):
    return Arrow(start, end, buff=0.12, color=color, stroke_width=4, max_tip_length_to_length_ratio=0.3)


def status_tag(text, color=HIGHLIGHT_COLOR):
    label = crisp_text(text, 22, color=color)
    frame = RoundedRectangle(
        corner_radius=0.1, width=label.width + 0.4, height=label.height + 0.3, color=color, stroke_width=3
    )
    label.move_to(frame)
    return VGroup(frame, label).to_edge(DOWN, buff=0.25)


def credit(text):
    return crisp_text(text, 18, color=ACCENT_COLOR).to_corner(DL, buff=0.3)


def code_block(source, font_size=20):
    """Syntax-highlighted Python in a light panel."""
    return Code(
        code_string=source.strip("\n"),
        language="python",
        formatter_style="friendly",
        add_line_numbers=False,
        background="rectangle",
        background_config={"stroke_color": ACCENT_COLOR, "stroke_width": 2, "fill_color": "#f4f6fb", "fill_opacity": 1},
        paragraph_config={"font": MONO_FONT, "font_size": font_size},
    )


def page_icon(color=ACCENT_COLOR, width=0.42, height=0.56):
    page = RoundedRectangle(corner_radius=0.05, width=width, height=height, color=color, stroke_width=2)
    rules = VGroup(
        *[
            Line(LEFT * width * 0.3, RIGHT * width * 0.3, color=color, stroke_width=1.5)
            for _ in range(3)
        ]
    ).arrange(DOWN, buff=0.1)
    return VGroup(page, rules.move_to(page))


SIM_DELUGE = ASSETS / "icon_deluge_simulation.json"  # pymunk run from evoc_tmls/falling_icon_simulation.py


class Deluge:
    """Document icons falling into a pile, replaying a pymunk simulation (1/100 units, 30 fps)."""

    def __init__(self):
        self.sim = json.loads(SIM_DELUGE.read_text())
        self.tracker = ValueTracker(0)
        self.icons = VGroup(*[self._icon() for _ in self.sim])
        self.icons.add_updater(self._update)

    @staticmethod
    def _icon():
        icon = page_icon(width=0.34, height=0.4)
        icon[0].set_fill(WHITE, 1)  # opaque pages so the pile occludes itself
        icon.current_angle = 0.0
        return icon.move_to(UP * 10)  # parked above the frame until its spawn frame

    def _update(self, icons):
        frame = int(self.tracker.get_value())
        for icon, item in zip(icons, self.sim):
            path = item["path"]
            start = path[0][3]
            if frame < start:
                continue
            x, y, angle, _ = path[min(frame - start, len(path) - 1)]
            icon.move_to([x / 100, y / 100, 0]).rotate(angle - icon.current_angle)
            icon.current_angle = angle

    def play(self, scene, end_frame=350, speed=1.5):
        scene.add(self.icons)
        scene.play(self.tracker.animate.set_value(end_frame), run_time=end_frame / 30 / speed, rate_func=linear)
        self.icons.remove_updater(self._update)

    def on_screen(self):
        """Icons that landed in the frame; the rest slid off the ends of the floor."""
        return [i for i in self.icons if -3.4 < i.get_center()[1] < 4 and abs(i.get_center()[0]) < 6.9]


def picture(path, width, max_height=None, trim=False, crop_box=None):
    """ImageMobject fitted to width (and optionally height); trim crops white margins, crop_box is (left, top, right, bottom) pixels, in memory."""
    if trim or crop_box:
        from PIL import Image, ImageChops

        rgba = Image.open(path).convert("RGBA")
        flat = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
        if crop_box:
            flat = flat.crop(crop_box)
        crop = flat
        if trim:
            left, top, right, bottom = ImageChops.difference(flat, Image.new("RGB", flat.size, (255, 255, 255))).getbbox()
            pad = 16
            crop = flat.crop((max(left - pad, 0), max(top - pad, 0), min(right + pad, flat.width), min(bottom + pad, flat.height)))
        mob = ImageMobject(np.array(crop))
    else:
        mob = ImageMobject(str(path))
    mob.scale_to_fit_width(width)
    if max_height is not None and mob.height > max_height:
        mob.scale_to_fit_height(max_height)
    return mob


# ===========================================================================
# Reusable collection map (seeded, illustrative)
# ===========================================================================
class MapView:
    """One fixed toy map, drawn as layers so scenes can reveal structure in steps.

    Every layer shares the same pose p -> f * p + s, so ``pose`` can move them
    together. Layers not yet on screen are repositioned without animation.
    """

    POINTS_PER_TOPIC = 45

    def __init__(self, scale=0.85, shift=DOWN * 0.4, seed=7):
        rng = np.random.default_rng(seed)
        broad_centers = [(-4.4, 0.0), (0.0, 0.0), (4.4, 0.0)]
        angles = np.radians([90, 210, 330])
        self.topic_broad = []
        self.topic_points = []
        for b, (bx, by) in enumerate(broad_centers):
            for angle in angles:
                center = np.array([bx + 1.1 * np.cos(angle), by + 1.1 * np.sin(angle)])
                self.topic_points.append(center + rng.normal(0, 0.22, (self.POINTS_PER_TOPIC, 2)))
                self.topic_broad.append(b)

        self.grey = VGroup(
            *[
                Dot([x, y, 0], radius=0.045, color=ACCENT_COLOR).set_opacity(0.75)
                for pts in self.topic_points
                for x, y in pts
            ]
        )
        self.topic_dots = [
            VGroup(*[Dot([x, y, 0], radius=0.05, color=BROAD_COLORS[b]) for x, y in pts])
            for pts, b in zip(self.topic_points, self.topic_broad)
        ]
        self.colored = VGroup(*self.topic_dots)
        self.parts = [self.grey, self.colored]
        for part in self.parts:
            part.scale(scale, about_point=ORIGIN).shift(shift)
        self.f, self.s = 1.0, np.zeros(3)

    # -- geometry ---------------------------------------------------------
    def topic_center(self, i):
        return self.topic_dots[i].get_center()

    def broad_group(self, b):
        return VGroup(*[d for d, tb in zip(self.topic_dots, self.topic_broad) if tb == b])

    def topic_copy(self, i, color=None):
        copy = self.topic_dots[i].copy()
        if color is not None:
            copy.set_color(color)
        return copy

    def grey_dot(self, topic, index):
        return self.grey[topic * self.POINTS_PER_TOPIC + index]

    # -- labels (created at the current pose, then tracked) ---------------
    def broad_labels(self, size=26):
        labels = VGroup()
        for b, name in enumerate(BROAD_NAMES):
            group = self.broad_group(b)
            labels.add(crisp_text(name, size, color=BROAD_COLORS[b]).next_to(group, UP, buff=0.35))
        self.parts.append(labels)
        return labels

    def broad_outlines(self):
        outlines = VGroup()
        for b in range(3):
            group = self.broad_group(b)
            frame = RoundedRectangle(
                corner_radius=0.3, width=group.width + 1.2, height=group.height + 0.95,
                color=BROAD_COLORS[b], stroke_width=3,
            ).move_to(group.get_center() + DOWN * 0.3)
            outlines.add(frame)
        self.parts.append(outlines)
        return outlines

    def topic_labels(self, size=16, topics=None):
        labels = VGroup()
        for i in range(9) if topics is None else topics:
            lines = TOPIC_NAMES[i].replace(" ", "\n", 1).split("\n")
            label = crisp_lines(lines, size, buff=0.04, aligned_edge=ORIGIN)
            labels.add(label.next_to(self.topic_dots[i], DOWN, buff=0.08))
        self.parts.append(labels)
        return labels

    # -- pose -------------------------------------------------------------
    def pose(self, scene, f=1.0, s=ORIGIN, run_time=1.0):
        rel_f = f / self.f
        rel_s = np.asarray(s, dtype=float) - rel_f * self.s
        animations = []
        for part in self.parts:
            if part in scene.mobjects:
                animations.append(part.animate.scale(rel_f, about_point=ORIGIN).shift(rel_s))
            else:
                part.scale(rel_f, about_point=ORIGIN).shift(rel_s)
        if animations:
            scene.play(*animations, run_time=run_time)
        self.f, self.s = f, np.asarray(s, dtype=float)


# ===========================================================================
# Illustrative treemap
# ===========================================================================
TREEMAP_SIZES = [[4, 3, 2], [5, 2, 2], [3, 3, 1]]


def treemap(width=9.0, height=4.8, label_size=18):
    """Returns (VGroup, cells) where cells[i] = (rect, label, broad, topic_index)."""
    totals = [sum(col) for col in TREEMAP_SIZES]
    cells, group, x = [], VGroup(), -width / 2
    topic_index = 0
    for b, col in enumerate(TREEMAP_SIZES):
        col_width = width * totals[b] / sum(totals)
        y = height / 2
        for size in col:
            h = height * size / totals[b]
            rect = Rectangle(width=col_width, height=h, stroke_color=WHITE, stroke_width=4)
            rect.set_fill(BROAD_COLORS[b], opacity=0.45)
            rect.move_to([x + col_width / 2, y - h / 2, 0])
            label = crisp_text(TOPIC_NAMES[topic_index], label_size, color=DEFAULT_COLOR)
            if label.width > col_width - 0.2:
                label.scale_to_fit_width(col_width - 0.2)
            label.move_to(rect)
            cells.append((rect, label, b, topic_index))
            group.add(rect, label)
            y -= h
            topic_index += 1
        x += col_width
    return group, cells


# ===========================================================================
# Year-in-review chart (real data)
# ===========================================================================
# Pull requests merged per month, September 2025 to September 2026, all branches; from the
# GitHub API for TutteInstitute/toponymy, fetched October 6, 2026. The total is 78.
MONTHLY_MERGES = [5, 2, 2, 2, 0, 7, 9, 9, 8, 15, 3, 9, 7]
MONTH_INITIALS = "SONDJFMAMJJAS"
# (version, month index from September 2025, day, days in that month)
RELEASES = [
    ("0.4.0", 1, 9, 31),
    ("0.5.0", 7, 21, 30),
    ("0.5.1", 8, 26, 31),
    ("0.5.2", 8, 26, 31),
    ("0.5.3", 11, 17, 31),
    ("0.5.4", 12, 4, 30),
]


def release_marker():
    return Square(side_length=0.2).rotate(PI / 4).set_fill(HIGHLIGHT_COLOR, 1).set_stroke(width=0)


def merge_chart(width=11.0, height=3.0, annotate=False):
    """Merged pull requests per month as bars, with public releases as diamonds above them."""
    slot = width / len(MONTHLY_MERGES)
    tallest = max(MONTHLY_MERGES)
    base_y = -height / 2
    parts = VGroup(Line([-width / 2, base_y, 0], [width / 2, base_y, 0], color=DEFAULT_COLOR, stroke_width=2))
    for i, count in enumerate(MONTHLY_MERGES):
        bar_height = max(height * count / tallest, 0.02)
        x = -width / 2 + slot * (i + 0.5)
        bar = Rectangle(width=slot * 0.62, height=bar_height, stroke_width=0).set_fill(COLOR_CYCLE[0], 0.75)
        bar.move_to([x, base_y + bar_height / 2, 0])
        parts.add(bar, crisp_text(MONTH_INITIALS[i], 20, color=ACCENT_COLOR).move_to([x, base_y - 0.3, 0]))
        if annotate:
            parts.add(crisp_text(str(count), 18).move_to([x, base_y + bar_height + 0.22, 0]))
    for year, first, last in (("2025", 0, 3), ("2026", 4, 12)):
        centre = -width / 2 + slot * (first + last + 1) / 2
        parts.add(crisp_text(year, 18, color=ACCENT_COLOR).move_to([centre, base_y - 0.65, 0]))
    row_y = base_y + height + 0.75
    same_day = {}
    for version, month, day, days in RELEASES:
        x = -width / 2 + slot * (month + (day - 1) / days)
        same_day.setdefault((month, day), []).append((version, x))
    for group in same_day.values():
        for k, (version, x) in enumerate(group):
            x_k = x + (k - (len(group) - 1) / 2) * 0.3
            parts.add(release_marker().move_to([x_k, row_y, 0]))
        if annotate:
            label = ", ".join(v for v, _ in group)
            parts.add(crisp_text(label, 16, color=ACCENT_COLOR).move_to([group[0][1], row_y + 0.32, 0]))
    return parts


# ===========================================================================
# Slide base class
# ===========================================================================
class _PointsFadeOut(Animation):
    """Cairo ignores point alpha, so a point cloud fades by blending to the white background."""

    def __init__(self, mob, **kwargs):
        kwargs.setdefault("remover", True)
        super().__init__(mob, **kwargs)

    def create_starting_mobject(self):
        return Mobject()

    def begin(self):
        self._start = self.mobject.rgbas[:, :3].copy()
        super().begin()

    def interpolate_mobject(self, alpha):
        alpha = self.rate_func(min(max(alpha, 0.0), 1.0))
        self.mobject.rgbas[:, :3] = (1 - alpha) * self._start + alpha

    def clean_up_from_scene(self, scene):
        super().clean_up_from_scene(scene)
        self.mobject.rgbas[:, :3] = self._start


def pipeline_strip(stages, lit=(), colour=DEFAULT_COLOR, width=11.4, box_height=0.7, size=26, dim=0.35):
    """The talk's pipeline as a row of stage boxes and arrows; stages in `lit` are bright, the rest faded.
    'loop' in `lit` adds a bright arrow from the second-to-last (judging) stage back to the first."""
    n = len(stages)
    slot = width / n
    boxes = VGroup()
    for i, name in enumerate(stages):
        on = i in lit
        rect = RoundedRectangle(corner_radius=0.12, width=slot * 0.74, height=box_height, color=colour, stroke_width=4 if on else 2)
        if on:
            rect.set_fill(colour, 0.18)
        text = crisp_text(name, size, color=colour)
        if text.width > slot * 0.68:
            text.scale_to_fit_width(slot * 0.68)
        stage = VGroup(rect, text.move_to(rect)).move_to([-width / 2 + slot * (i + 0.5), 0, 0])
        if not on and lit:
            stage.set_opacity(dim)
        boxes.add(stage)
    arrows = VGroup(
        *[
            Arrow(a.get_right(), b.get_left(), buff=0.06, color=colour, stroke_width=3, max_tip_length_to_length_ratio=0.35).set_opacity(0.6 if lit else 1)
            for a, b in zip(boxes, boxes[1:])
        ]
    )
    strip = VGroup(boxes, arrows)
    if "loop" in lit:  # from the judging stage (second to last) back to the first
        loop = CurvedArrow(boxes[-2].get_bottom() + DOWN * 0.1, boxes[0].get_bottom() + DOWN * 0.1, angle=-PI / 5, color=colour, stroke_width=4)
        label = crisp_text("search over representations", 24, color=colour).next_to(loop, DOWN, buff=0.12)
        strip.add(loop, label)
    return strip


class ReviewSlide(TIMCSlide):
    """TIMCSlide plus beat helpers and per-slide speaker notes from speaker_notes.NOTES."""

    persistent = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scene_notes = NOTES.get(type(self).__name__, [])
        self._slide_no = 0
        self._base_slide_config.notes = self._notes_for(0)

    def _notes_for(self, index):
        text = self._scene_notes[index] if index < len(self._scene_notes) else ""
        return text.replace("**", "")  # PowerPoint's notes pane shows Markdown markers literally

    def next_slide(self, *args, **kwargs):
        """manim-slides attaches notes to the slide that starts here, so look them up by position."""
        if self._current_animation > self._start_animation:
            self.wait(0.3)  # players can freeze on a frame before the last, so end on a settled state
            self._slide_no += 1
        kwargs.pop("notes", None)
        super().next_slide(*args, notes=self._notes_for(self._slide_no), **kwargs)

    def tear_down(self):
        super().tear_down()
        slides = self._slide_no + 1
        if slides != len(self._scene_notes):
            print(
                f"WARNING: {type(self).__name__} has {slides} slides but {len(self._scene_notes)} notes "
                "in speaker_notes.py"
            )

    def next_beat(self, run_time=0.5):
        self.marked_next_slide()
        self.clear_beat(run_time)

    # Variants (the IGNITE deck) leave whole slides out by naming them in CUT. A clip starts on the previous clip's
    # last frame, so cuts are made here, before rendering, never by hiding slides in PowerPoint.
    CUT = frozenset()

    def keep(self, beat):
        return beat not in self.CUT

    # Slides only some variants show, named in EXTRA; the base decks leave them out.
    EXTRA = frozenset()

    def extra(self, beat):
        return beat in self.EXTRA

    def close_beat(self, *later):
        """End a slide that is the last one before a section divider whenever every beat in `later` is cut."""
        if not later or any(self.keep(b) for b in later):
            self.next_beat()

    # Set to a list of stage names to make each section divider a pipeline strip with that section's stages lit.
    # PIPELINE_LIT maps a section title to the indices of its stages; "loop" lights the arrow from the last stage back.
    PIPELINE = None
    PIPELINE_LIT = {}

    # Set to a list of (question, [section titles]) to turn each section divider into a "you are here" roadmap.
    ROADMAP = None
    AGENDA_DETAIL = ()  # one line under each roadmap question on the agenda slide

    def agenda_slide(self):
        """The roadmap as a numbered agenda: question, then a line of detail."""
        words = {3: "Three", 4: "Four", 5: "Five", 6: "Six"}
        h = headline(f"{words.get(len(self.ROADMAP), len(self.ROADMAP))} questions.", 46)
        rows = VGroup()
        for (question, _), detail in zip(self.ROADMAP, self.AGENDA_DETAIL):
            rows.add(VGroup(crisp_text(question, 32), caption(detail, 22)).arrange(DOWN, aligned_edge=LEFT, buff=0.1))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.32 if len(rows) > 4 else 0.42).move_to(DOWN * 0.3 + RIGHT * 0.4)
        badges = VGroup(*[crisp_text(str(n), 34, color=HIGHLIGHT_COLOR).move_to([rows.get_left()[0] - 0.55, r[0].get_y(), 0]) for n, r in enumerate(rows, 1)])
        self.play(FadeIn(h), LaggedStart(*[FadeIn(VGroup(b, r), shift=RIGHT * 0.2) for b, r in zip(badges, rows)], lag_ratio=0.3))

    def _build_section_slide(self, section_name):
        slide = super()._build_section_slide(section_name)
        if self.PIPELINE is not None:
            background, title = slide
            title.scale(0.85).move_to(UP * 1.3)
            lit = self.PIPELINE_LIT.get(section_name, ())
            strip = pipeline_strip(self.PIPELINE, lit, colour=WHITE).move_to(DOWN * 1.1)
            return VGroup(background, title, strip)
        if self.ROADMAP is None:
            return slide
        background, title = slide
        title.scale(0.8).move_to(UP * 1.9)
        rows = VGroup()
        for number, (question, sections) in enumerate(self.ROADMAP, 1):
            here = section_name in sections
            text = crisp_text(f"{number}.  {question}", 34 if here else 28, color=WHITE)
            if not here:
                text.set_opacity(0.45)
            rows.add(text)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.32).next_to(title, DOWN, buff=0.7)
        rows.set_x(0)
        current = next(r for r, (_, s) in zip(rows, self.ROADMAP) if section_name in s)
        marker = Triangle(color=WHITE).set_fill(WHITE, 1).rotate(-PI / 2).scale(0.13).next_to(current, LEFT, buff=0.3)
        return VGroup(background, title, rows, marker)

    def clear_beat(self, run_time=0.5):
        keep = [self.logo, *self.persistent]
        fades = [
            _PointsFadeOut(m) if isinstance(m, PMobject) else FadeOut(m)
            for m in self.mobjects
            if not any(m is k for k in keep)
        ]
        if fades:
            self.play(*fades, run_time=run_time)

    def section_out(self, title):
        """Drop the divider over the scene; the next scene opens with section_in."""
        self.marked_next_slide()
        # above anything a scene raised with set_z_index
        divider = self._build_section_slide(title).set_z_index(100)
        divider.move_to(UP * config.frame_height)
        self.play(divider.animate.shift(DOWN * config.frame_height), run_time=1)
        self.wait(0.5)  # hold: players can freeze a frame before the last

    def section_in(self, title):
        """Open a scene already under the divider and wipe it away as part of the first slide."""
        divider = self._build_section_slide(title).set_z_index(100)
        self.add(divider)
        self.play(divider.animate.shift(UP * config.frame_height), run_time=1)

    def swap_headline(self, old, text, **kwargs):
        new = headline(text, **kwargs)
        self.play(FadeTransform(old, new))
        return new

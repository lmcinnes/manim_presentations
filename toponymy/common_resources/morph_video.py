"""Video: the sentence-embedding map of the CloudTrail sessions morphs into the counts-of-events map.

Data from prep/morph_export.py (the two fits' maps, Procrustes-aligned). Each session moves in a straight
line between its two positions; colours stay with the sentence fit's broadest topics. Names start with the
sentence fit's broadest topics in front and the counts fit's broadest topics faint, and swap at the end.
The counts map's UMAP was initialised from the sentence map, so the morph shows changes in grouping, not layout.

Render from toponymy/:  .venv/bin/manim -qh common_resources/morph_video.py EmbeddingMorph
"""

import textwrap

import numpy as np
from manim import *

from real_map import DATA, NOISE_RGB, TOP_PALETTE, PMRecolor, separate
from review_common import DEFAULT_COLOR, caption, credit, crisp_text, headline
from config import add_logo_to_background

FAINT = 0.12
LABEL_SIZE = 16
LABEL_TOP = 1.9  # keep labels clear of the headline
LABEL_BOTTOM = -2.65  # and of the caption
POINT_PX = 4.0
CORE_PCT = 3  # frame on the dense core; a few far islands fall outside


class EmbeddingMorph(Scene):
    def construct(self):
        add_logo_to_background(self)
        d = np.load(DATA / "cloudtrail_morph.npz")
        start, end = d["start"], d["end"]
        both = np.vstack([start, end])
        lo, hi = np.percentile(both, CORE_PCT, axis=0), np.percentile(both, 100 - CORE_PCT, axis=0)
        scale = min(12.0 / (hi[0] - lo[0]), 5.0 / (hi[1] - lo[1]))
        to_scene = lambda p: np.column_stack([(p - (lo + hi) / 2) * scale, np.zeros(len(p))]) + DOWN * 0.35
        s_xyz, e_xyz = to_scene(start), to_scene(end)

        s_labels = d["start_labels"]
        rgb = np.tile(NOISE_RGB, (len(start), 1))
        for rank, c in enumerate(by_size(s_labels)):
            rgb[s_labels == c] = color_to_rgb(ManimColor(TOP_PALETTE[rank % len(TOP_PALETTE)]))
        cloud = PMobject(stroke_width=max(1, round(POINT_PX * config.pixel_height / 720)))
        cloud.add_points(s_xyz, rgbas=np.column_stack([np.ones_like(rgb), np.ones(len(rgb))]))

        sentence = label_set(d["start_names"], s_labels, s_xyz, e_xyz)
        counts = label_set(d["end_names"], d["end_labels"], s_xyz, e_xyz)
        set_alpha(sentence[0], 1.0)
        set_alpha(counts[0], FAINT)

        h = headline("Two maps of the same 9,739 sessions.", 44)
        how = caption("Grouped by the embedding of a one-sentence description", 24).to_edge(DOWN, buff=0.75)
        new_how = caption("Grouped by counts of calls, errors, identities, tool and OS", 24).move_to(how)
        cred = credit("flaws.cloud CloudTrail; maps aligned with Procrustes; names by Toponymy (Cohere command-a)")
        self.add(cloud)
        self.play(FadeIn(h), PMRecolor(cloud, rgb), FadeIn(counts[0]), FadeIn(sentence[0]), FadeIn(how), FadeIn(cred))
        self.wait(2)

        t = ValueTracker(0)
        cloud.add_updater(lambda m: setattr(m, "points", (1 - t.get_value()) * s_xyz + t.get_value() * e_xyz))
        for group, at_start, at_end in (sentence, counts):
            for label, p0, p1 in zip(group, at_start, at_end):
                label.add_updater(lambda m, p0=p0, p1=p1: m.move_to((1 - t.get_value()) * p0 + t.get_value() * p1))
        self.play(FadeOut(how, run_time=0.6), t.animate(run_time=8, rate_func=smooth).set_value(1))
        cloud.clear_updaters()
        for group, *_ in (sentence, counts):
            for label in group:
                label.clear_updaters()
        self.play(
            FadeIn(new_how),
            *[alpha_to(label, FAINT) for label in sentence[0]],
            *[alpha_to(label, 1.0) for label in counts[0]],
            run_time=1.2,
        )
        self.wait(3)


def by_size(labels):
    clusters, counts = np.unique(labels[labels >= 0], return_counts=True)
    return clusters[np.argsort(-counts)]


def label_set(names, labels, s_xyz, e_xyz):
    """One fit's labels, placed and separated at both ends of the morph."""
    keys = [c for c in range(len(names)) if (labels == c).any()]

    def placed(xyz):
        group = separate(VGroup(*[name_label(str(names[c])).move_to(np.median(xyz[labels == c], axis=0)) for c in keys]))
        for m in group:
            if m.get_top()[1] > LABEL_TOP:
                m.shift(DOWN * (m.get_top()[1] - LABEL_TOP))
            if m.get_bottom()[1] < LABEL_BOTTOM:
                m.shift(UP * (LABEL_BOTTOM - m.get_bottom()[1]))
        return separate(group)

    at_start, at_end = placed(s_xyz), placed(e_xyz)
    return VGroup(*[m.copy() for m in at_start]), [m.get_center() for m in at_start], [m.get_center() for m in at_end]


def name_label(name, wrap=22):
    text = VGroup(*[crisp_text(line, LABEL_SIZE, color=DEFAULT_COLOR) for line in textwrap.wrap(name, wrap)]).arrange(DOWN, buff=0.04)
    return VGroup(BackgroundRectangle(text, color=WHITE, fill_opacity=0.75, buff=0.05), text)


def set_alpha(group, alpha):
    for label in group:
        label[0].set_fill(opacity=0.75 * alpha)
        label[1].set_opacity(alpha)


def alpha_to(label, alpha):
    return AnimationGroup(label[0].animate.set_fill(opacity=0.75 * alpha), label[1].animate.set_opacity(alpha))

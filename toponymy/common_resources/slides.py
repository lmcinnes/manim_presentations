"""Toponymy research review: one scene per storyboard block.

Render a scene:   uv run manim -ql slides.py Opening
Export to pptx:   see README.md and scene_order.txt
"""

from review_common import *  # noqa: F401,F403
import json
import math
import re
from scipy.optimize import linear_sum_assignment
import textwrap
from real_map import DATA, RealMap, blend, corpus
from review_common import _PointsFadeOut
from review_common import (
    BROAD_COLORS,
    IMG_20NG_MAP,
    IMG_CLOUDTRAIL,
    IMG_CITATION_MAP,
    CITATION_MAP_BOX,
    IMG_DEPENDENTS_MAP,
    IMG_FOCUSEDLEAP,
    IMG_OLD_ARCHITECTURE,
    IMG_QUERY_ENTRIES,
    IMG_QUERY_SCHEMA,
    IMG_TOPONYMY_LOGO,
    IMG_UN_COMPARISON,
    MONO_FONT,
    PEACEKEEPING,
    REPEL_COLOR,
    SC_FONT,
    SECTIONS,
    TOPIC_NAMES,
    MapView,
    ReviewSlide,
    box,
    caption,
    credit,
    crisp_lines,
    crisp_text,
    flow_arrow,
    headline,
    merge_chart,
    page_icon,
    picture,
    status_tag,
    treemap,
)


RING_COLOURS = [ManimColor(c) for c in ("#d1495b", "#f28e2b", "#e9b949", "#8fb3d9")]
NEWSGROUP_PALETTE = [
    "#4e79a7", "#a0cbe8", "#f28e2b", "#ffbe7d", "#59a14f", "#8cd17d", "#b6992d", "#f1ce63", "#499894", "#86bcb6",
    "#e15759", "#ff9d9a", "#79706e", "#bab0ac", "#d37295", "#fabfd2", "#b07aa1", "#d4a6c8", "#9d7660", "#d7b5a6",
]


def excerpt_card(text, width=5.2, size=17, limit=150):
    """A real post excerpt in a light card."""
    import textwrap

    text = re.sub(r"\s+", " ", re.sub(r"([-=_*#])\1{2,}", " ", str(text))).strip()
    text = text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "\u2026"
    lines = crisp_lines(textwrap.wrap(f"\u201c{text}\u201d", 50), size, buff=0.06, color=DEFAULT_COLOR)
    if lines.width > width - 0.35:
        lines.scale_to_fit_width(width - 0.35)
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=lines.height + 0.35, color=ACCENT_COLOR, stroke_width=2)
    frame.set_fill(WHITE, 1)
    return VGroup(frame, lines.move_to(frame))


MAP_GREY = ManimColor("#a9b0c3")


def cover_lines(realmap, sample_idx, pick_idx, colour=ACCENT_COLOR):
    """A faint line from each sampled point to its nearest pick, in scene coordinates."""
    pts = realmap.scene_xy(sample_idx)
    picks = realmap.scene_xy(pick_idx)
    nearest = picks[np.argmin(np.linalg.norm(pts[:, None, :2] - picks[None, :, :2], axis=2), axis=1)]
    return VGroup(*[Line(a, b, color=colour, stroke_width=1.6).set_opacity(0.7) for a, b in zip(pts, nearest)])


def greedy_facility_location(points, k):
    """Greedy maximiser of f(S) = sum_i max_{j in S} sim(i, j), with sim = max distance - distance."""
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)
    sim = dist.max() - dist
    chosen, best = [], np.zeros(len(points))
    for _ in range(k):
        gains = np.maximum(sim, best[:, None]).sum(axis=0) - best.sum()
        gains[chosen] = -1
        j = int(np.argmax(gains))
        chosen.append(j)
        best = np.maximum(best, sim[:, j])
    return chosen


def coverage_lines(dots, centers):
    """A faint line from every dot to its nearest chosen centre."""
    centers = np.array(centers)
    lines = VGroup()
    for dot in dots:
        p = dot.get_center()
        c = centers[np.argmin(np.linalg.norm(centers - p[:2], axis=1))]
        lines.add(Line(p, [c[0], c[1], 0], color=ACCENT_COLOR, stroke_width=2.5).set_opacity(0.8))
    return lines


# ===========================================================================
# 1. Title and opening (storyboard 1-2)
# ===========================================================================
class Opening(ReviewSlide):
    SUBTITLE = ["Next-generation Toponymy for cyber and complex data", "SANAR2026"]

    def construct(self):
        logo = picture(IMG_TOPONYMY_LOGO, 9.0).shift(UP * 1.2)
        title = crisp_text("Beyond the Map", 56, font=SC_FONT).next_to(logo, DOWN, buff=0.7)
        sub = crisp_lines(
            self.SUBTITLE,
            28,
            buff=0.12,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).next_to(title, DOWN, buff=0.35)
        who = VGroup(
            crisp_text("John Healy", 30),
            crisp_text("Tutte Institute for Mathematics and Computing", 24, color=ACCENT_COLOR),
        ).arrange(DOWN, buff=0.1).next_to(sub, DOWN, buff=0.45)
        self.add(logo)
        self.play(FadeIn(title), FadeIn(sub), FadeIn(who))
        self.wait(1)
        self.next_beat()

        m = RealMap(width=10.0, height=3.9, center=DOWN * 1.75)
        h = headline("How do we know what questions are worth asking?", 42)
        sub = caption("Search needs a question. A collection doesn't come with one.", 26).next_to(h, DOWN, buff=0.25)
        search = RoundedRectangle(width=6.4, height=0.75, corner_radius=0.375, color=DEFAULT_COLOR, stroke_width=3)
        search.next_to(sub, DOWN, buff=0.3)
        ring = Circle(radius=0.13, stroke_width=3, color=ACCENT_COLOR)
        handle = Line(ring.get_corner(DR), ring.get_corner(DR) + DR * 0.12, stroke_width=3, color=ACCENT_COLOR)
        glass = VGroup(ring, handle).move_to(search.get_left() + RIGHT * 0.45)
        prompt = caption("what would you search for?", 24).next_to(glass, RIGHT, buff=0.25)
        self.play(FadeIn(h), FadeIn(sub), Create(search), FadeIn(glass), FadeIn(prompt))
        self.add(m.cloud)
        self.play(m.appear(m.grey_rgb()), run_time=1.5)
        if self.extra("agenda"):
            self.next_beat()
            self.agenda_slide()
        self.section_out(SECTIONS[0])


# ===========================================================================
# 2. Making Collections Legible (storyboard 3-10)
# ===========================================================================
class Legible(ReviewSlide):
    def whole_cluster_test(self):
        """UN speeches: every topic named from its whole cluster vs from Toponymy's evidence, same held-out judge game."""
        from agent_slides import chart_caption, preliminary_tag, result_bars, show_bars

        test = json.loads((DATA / "whole_cluster_test.json").read_text())
        tokens = test["tokens"]
        h = headline(f"We tried it: {tokens['ratio']:.0f}× the tokens, no better names.", 40)
        scores = test["forward_local_name_summary"]
        series = [("Toponymy's evidence", HIGHLIGHT_COLOR), ("the whole cluster", REPEL_COLOR)]
        values = [[scores[f"Toponymy|{m}"], scores[f"Whole|{m}"]] for m in ("Sonnet", "Haiku")]
        frame, bars, extras = result_bars(["Claude Sonnet\nas namer", "Claude Haiku\nas namer"], series, values, centre=LEFT * 2.6 + UP * 0.05, width=6.6, height=2.7, chance=1 / 8)
        unnamed = sum(tokens["unnamed_by_layer"][l] for l in ("2", "3"))
        broad = sum(tokens["topics_by_layer"][l] for l in ("2", "3"))
        facts = VGroup()
        for number, text in (
            (f"{tokens['ratio']:.0f}×", f"the input tokens: {tokens['whole_tokens_cl100k_all_topics'] / 1e6:.1f}M against {tokens['toponymy_tokens_cl100k'] / 1e6:.1f}M"),
            (f"{unnamed} of {broad}", "broadest topics couldn't be named: over a million tokens each"),
            ("Rate limits", "the gateway's tokens-a-minute cap, hit within minutes"),
        ):
            value = crisp_text(number, 30, color=HIGHLIGHT_COLOR)
            words = crisp_lines(textwrap.wrap(text, 30), 18, buff=0.04, color=DEFAULT_COLOR)
            facts.add(VGroup(value, words).arrange(DOWN, aligned_edge=LEFT, buff=0.06))
        facts.arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to(RIGHT * 4.3 + DOWN * 0.1)
        line = chart_caption(
            f"UN speeches, {test['n_topics_forward']} topics, nearest-topic decoys, held-out passages. Judge: Claude Haiku.",
            "Two other games agree. In 2 of 20 comparisons the whole cluster did slightly worse.",
        )
        show_bars(self, frame, bars, extras, h)
        self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in facts], lag_ratio=0.3), FadeIn(line))
        self.play(FadeIn(preliminary_tag("Preliminary: one corpus, one judge, run this week")))
        self.next_beat()

    def whole_cluster_cost(self):
        """Why not hand the language model every document in the cluster? Token counts on the real 20 Newsgroups fit."""
        cost = json.loads((DATA / "naming_cost.json").read_text())
        h = headline("Why not give the language model the whole cluster?", 40)
        rows = [
            ("Every post in every topic, at every layer", cost["naive_tokens"], REPEL_COLOR),
            (f"Toponymy's evidence ({cost['exemplars_per_topic']} posts a topic, plus keyphrases)", cost["toponymy_tokens"], HIGHLIGHT_COLOR),
        ]
        x0, span, top = -5.6, 8.4, max(t for _, t, _ in rows)
        bars = VGroup()
        for i, (label, tokens, colour) in enumerate(rows):
            y = 1.15 - i * 1.15
            bar = Rectangle(width=span * tokens / top, height=0.5, stroke_width=0).set_fill(colour, 0.9).move_to([x0, y, 0], aligned_edge=LEFT)
            value = crisp_text(f"{tokens / 1e6:.1f}M tokens", 26, color=DEFAULT_COLOR).next_to(bar, RIGHT, buff=0.2)
            name = caption(label, 22).next_to(bar, UP, buff=0.12).align_to(bar, LEFT)
            bars.add(VGroup(bar, value, name))
        space, big = cost["space_topic"], cost["biggest_topic"]
        facts = crisp_lines(
            [
                f"One topic, {space['name']} ({space['posts']} posts): {space['naive_tokens']:,} tokens, against about {round(space['toponymy_tokens'], -3):,.0f}.",
                f"The biggest topic ({big['posts']:,} posts): {big['tokens']:,} tokens in one prompt, more than many models accept.",
                "Does all that reading buy better names? We tried it on the UN speeches.",
            ],
            21,
            buff=0.16,
            color=DEFAULT_COLOR,
        ).move_to(DOWN * 1.75)
        if facts.width > 12.6:
            facts.scale_to_fit_width(12.6)
        cred = credit(f"20 Newsgroups, {cost['corpus_posts']:,} posts, {cost['topics']} topics; GPT-4 tokenizer as a yardstick")
        self.play(FadeIn(h), FadeIn(cred), LaggedStart(*[AnimationGroup(GrowFromEdge(b[0], LEFT), FadeIn(b[2])) for b in bars], lag_ratio=0.4))
        self.play(LaggedStart(*[FadeIn(b[1]) for b in bars], lag_ratio=0.3))
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in facts], lag_ratio=0.4))
        self.next_beat()

    def construct(self):
        self.section_in(SECTIONS[0])
        data = corpus()
        space = next(k for k in data.nodes if k[0] == 2 and "space" in data.nodes[k]["name"].lower())
        node = data.node(*space)
        members = data.members(*space)
        exemplars = np.array(node["exemplar_indices"][:6])
        rng = np.random.default_rng(0)

        deluge = Deluge()
        deluge.play(self, speed=3.0)
        h = headline("More material than we can read.")
        self.play(FadeIn(h))
        self.marked_next_slide()

        m = RealMap(width=11.0, height=5.6, center=DOWN * 0.45)
        note = credit("Real data: 20 Newsgroups, 18,170 posts")
        self.persistent = (note,)
        pages = deluge.on_screen()
        landed = {id(p) for p in pages}
        self.remove(*[i for i in deluge.icons if id(i) not in landed])
        # Each landed page flies to a real post's position on the map.
        targets = m.points[rng.choice(len(m.points), len(pages), replace=False)]
        page_xy = np.array([p.get_center()[:2] for p in pages])
        rows, cols = linear_sum_assignment(np.linalg.norm(page_xy[:, None] - targets[None, :, :2], axis=2))
        dots = [Dot(targets[c], radius=0.035, color=MAP_GREY) for c in cols]
        new_h = headline("Similarity gives us a starting point.")
        self.play(FadeTransform(h, new_h), FadeIn(note), *[ReplacementTransform(pages[r], d) for r, d in zip(rows, dots)], run_time=2.5)
        h = new_h
        self.add(m.cloud, *dots)
        self.play(m.appear(m.grey_rgb()), run_time=1.5)
        self.remove(*dots)
        self.marked_next_slide()

        h = self.swap_headline(h, "Groups are not yet an explanation.")
        biggest = sorted((k for k in data.nodes if k[0] == 2), key=lambda k: -data.nodes[k]["size"])[:9]
        questions = VGroup(*[crisp_text("?", 64, color=HIGHLIGHT_COLOR).set_stroke(WHITE, 3, background=True).move_to(m.centre(*k)) for k in biggest])
        self.play(m.recolor(m.layer_rgb(2)), LaggedStart(*[FadeIn(q, scale=0.5) for q in questions], lag_ratio=0.1), run_time=1.5)
        self.marked_next_slide()

        h = self.swap_headline(h, "Choose evidence that characterizes each group.")
        outline = m.hull(*space, colour=DEFAULT_COLOR, width=4)
        self.play(FadeOut(questions), Create(outline), m.recolor(m.highlight_rgb(members, m.topic_rgb(*space), base=m.layer_rgb(2), dim=0.85)))
        z = RealMap(width=5.8, height=4.9, center=LEFT * 3.5 + DOWN * 0.45, indices=members, fit="subset", point_px=5.0)
        topic_colour = z.topic_rgb(*space)
        z.cloud.rgbas[:, :3] = topic_colour
        zoom_from = outline.copy()
        rings = VGroup(*[Circle(radius=0.13, color=HIGHLIGHT_COLOR, stroke_width=4).move_to(z.scene_xy(i)[0]) for i in exemplars])
        cards = VGroup(*[excerpt_card(data.excerpt[i], width=5.6, size=16, limit=120) for i in exemplars[1:4]]).arrange(DOWN, buff=0.18)
        panel = VGroup(caption("Selected evidence: real posts", 24), cards).arrange(DOWN, buff=0.25).move_to(RIGHT * 3.55 + DOWN * 0.35)
        self.add(z.cloud)
        self.play(_PointsFadeOut(m.cloud), zoom_from.animate.become(SurroundingRectangle(z.cloud, buff=0.1, color=WHITE, stroke_width=0)), FadeOut(outline), z.appear(), run_time=1.2)
        self.remove(zoom_from)
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.15), FadeIn(panel, shift=LEFT * 0.3))
        self.marked_next_slide()

        h = self.swap_headline(h, "Spread the evidence across the group.")
        pts = z.scene_xy(members)[:, :2]
        central = members[np.argsort(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))[: len(exemplars)]]
        sample = members[rng.choice(len(members), min(220, len(members)), replace=False)]
        central_cover = cover_lines(z, sample, central)
        spread_cover = cover_lines(z, sample, exemplars)
        rows_ = VGroup(*[box(s, 4.2, 0.6, size=24, color=ACCENT_COLOR) for s in ("Random sample", "Most central", "Facility location")]).arrange(DOWN, buff=0.15)
        equation = MathTex(r"f(S)=\sum_{i}\max_{j\in S}\,\mathrm{sim}(i,j)", color=DEFAULT_COLOR).scale(0.8)
        gain = crisp_lines(["Each pick must cover", "what the others miss."], 22, aligned_edge=ORIGIN, color=ACCENT_COLOR)
        right = VGroup(rows_, equation, gain).arrange(DOWN, buff=0.45).move_to(RIGHT * 3.6 + DOWN * 0.3)
        self.play(FadeOut(panel), FadeIn(rows_), *[r.animate.move_to(z.scene_xy(i)[0]) for r, i in zip(rings, central)])
        self.play(Create(central_cover, lag_ratio=0.002), rows_[1][0].animate.set_stroke(ACCENT_COLOR, 5), run_time=1.2)
        self.play(
            *[r.animate.move_to(z.scene_xy(i)[0]) for r, i in zip(rings, exemplars)],
            ReplacementTransform(central_cover, spread_cover),
            rows_[1][0].animate.set_stroke(ACCENT_COLOR, 3),
            rows_[2][0].animate.set_stroke(HIGHLIGHT_COLOR, 5).set_fill(HIGHLIGHT_COLOR, 0.15),
            FadeIn(equation),
            FadeIn(gain),
            run_time=1.6,
        )
        self.marked_next_slide()

        h = self.swap_headline(h, "Then extract other useful features.")
        phrases = VGroup(*[box(k, 2.0, 0.5, size=20, color=ACCENT_COLOR) for k in node["keyphrases"][:6]]).arrange_in_grid(rows=2, cols=3, buff=0.12)
        subs = [s for s in node["subtopics"] if s.lower() != node["name"].lower()][:3]
        sub_list = crisp_lines([s[:1].upper() + s[1:] for s in subs], 19, buff=0.08, color=DEFAULT_COLOR)
        own = box("Your own features\nsuch as cluster statistics", 5.0, 0.95, size=21, color=HIGHLIGHT_COLOR, dashed=True)
        feats = VGroup(
            caption("Keyphrases", 22), phrases, caption("Subtopic names", 22), sub_list, own
        ).arrange(DOWN, buff=0.2).move_to(RIGHT * 3.6 + DOWN * 0.3)
        self.play(FadeOut(right), FadeOut(spread_cover), LaggedStart(*[FadeIn(f) for f in feats], lag_ratio=0.2))
        self.marked_next_slide()

        h = self.swap_headline(h, "Give the group a meaningful description.")
        llm = box("Language model", 3.2, 0.75, color=ACCENT_COLOR, size=24)
        name = box(data.name(*space), 5.2, 0.85, color=HIGHLIGHT_COLOR, size=26, fill=HIGHLIGHT_COLOR)
        summary = crisp_lines(textwrap.wrap(node["summary"].split(". ")[0] + ".", 48), 19, buff=0.06, aligned_edge=ORIGIN, color=ACCENT_COLOR)
        described = VGroup(llm, name, summary).arrange(DOWN, buff=0.55).move_to(RIGHT * 3.6 + DOWN * 0.3)
        to_llm = flow_arrow(llm.get_top() + UP * 0.55, llm.get_top())
        to_name = flow_arrow(llm.get_bottom(), name.get_top())
        cred = credit("Name and summary: Toponymy with Cohere command-a").shift(RIGHT * 6.0)
        self.play(FadeOut(feats), FadeIn(llm), GrowArrow(to_llm))
        self.play(FadeIn(name), GrowArrow(to_name), FadeIn(summary), FadeIn(cred))
        self.marked_next_slide()

        self.play(FadeOut(VGroup(llm, name, summary, to_llm, to_name, rings, cred)), _PointsFadeOut(z.cloud), FadeOut(h))
        h = headline("Start with the smallest, tightest groups.")
        n0 = sum(1 for k in data.nodes if k[0] == 0)
        count = caption(f"{n0} base topics", 26).move_to([6.6, -3.2, 0], aligned_edge=RIGHT)
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(m.layer_rgb(0)), FadeIn(count), run_time=1.5)
        self.marked_next_slide()

        h = self.swap_headline(h, "Then walk upward: new samples, names from below.")
        for layer in range(1, data.n_layers):
            n = sum(1 for k in data.nodes if k[0] == layer)
            new_count = caption(f"layer {layer}: {n} topics", 26).move_to(count, aligned_edge=RIGHT)
            self.play(m.recolor(m.layer_rgb(layer)), FadeTransform(count, new_count), run_time=1.1)
            count = new_count
            self.wait(0.3)
        top = data.n_layers - 1
        hulls = VGroup(*[m.hull(top, c, width=3) for (_, c) in data.top_topics()])
        names = VGroup(*[m.label(top, c, size=17) for (_, c) in data.top_topics()])
        self.play(LaggedStart(*[Create(x) for x in hulls], lag_ratio=0.1), LaggedStart(*[FadeIn(x, shift=UP * 0.15) for x in names], lag_ratio=0.1))
        self.persistent = ()
        self.next_beat()

        if self.extra("whole_cluster"):
            self.whole_cluster_cost()
        if self.extra("whole_cluster_test"):
            self.whole_cluster_test()

        h = headline("A broad overview. A specific place to look.", 44)
        shot = picture(IMG_20NG_MAP, 11.0, max_height=4.4).shift(DOWN * 0.4)
        frame = SurroundingRectangle(shot, buff=0.03, color=DEFAULT_COLOR, stroke_width=3)
        label = caption("Real data: 20 Newsgroups, topics named by Toponymy", 26).next_to(shot, DOWN, buff=0.3)
        cred = credit("Map made with DataMapPlot")
        self.play(FadeIn(h), FadeIn(shot), Create(frame), FadeIn(label), FadeIn(cred))
        self.next_beat()

        m = RealMap(width=10.6, height=5.3, center=DOWN * 0.55)
        h = headline("Toponymy began as signposts on a map.", 44)
        names = VGroup(*[m.label(top, c, size=17) for (_, c) in data.top_topics()])
        self.add(m.cloud)
        cred = credit("20 Newsgroups, topics named by Toponymy")
        self.play(FadeIn(h), m.appear(m.layer_rgb(2)), FadeIn(names), FadeIn(cred))
        self.marked_next_slide()

        h = self.swap_headline(h, "It is becoming enrichment for a whole collection.")
        chips = VGroup(
            *[box(s, 2.4, 0.7, size=24, color=c) for s, c in zip(("names", "summaries", "evidence", "hierarchy", "search"), COLOR_CYCLE)]
        ).arrange(RIGHT, buff=0.2).to_edge(DOWN, buff=0.7)
        for chip in chips:
            chip[0].set_fill(WHITE, 1)
        chips.set_z_index(3)
        self.play(m.recolor(blend(m.layer_rgb(2), 0.7)), names.animate.set_opacity(0.35), LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in chips], lag_ratio=0.15))
        self.marked_next_slide()

        # A glimpse of each chip, foreshadowing the rest of the talk.
        def focus(i):
            anims = [chips[i][0].animate.set_stroke(width=7).set_fill(interpolate_color(WHITE, COLOR_CYCLE[i], 0.25), 1)]
            if i:
                anims.append(chips[i - 1][0].animate.set_stroke(width=3).set_fill(WHITE, 1))
            return anims

        def text_card(lines, size=17, width=None, colour=DEFAULT_COLOR):
            body = crisp_lines(lines, size, buff=0.06, color=colour)
            frame = RoundedRectangle(corner_radius=0.12, width=(width or body.width + 0.4), height=body.height + 0.35, color=ACCENT_COLOR, stroke_width=2).set_fill(WHITE, 1)
            return VGroup(frame, body.move_to(frame))

        tops = data.top_topics()
        self.play(*focus(0), LaggedStart(*[n.animate.set_opacity(1) for n in names], lag_ratio=0.1))
        self.marked_next_slide()

        by_x = sorted(range(len(tops)), key=lambda i: names[i].get_x())
        summaries = VGroup()
        for i, side in ((by_x[0], LEFT), (by_x[-1], RIGHT)):
            first = data.node(*tops[i])["summary"].split(". ")[0].rstrip(".") + "."
            card = text_card(textwrap.wrap(textwrap.shorten(first, 130, placeholder="…"), 34), 16).to_edge(side, buff=0.4).set_y(-0.7)
            arrow = Arrow(card.get_top(), names[i].get_bottom(), buff=0.1, color=HIGHLIGHT_COLOR, stroke_width=4)
            summaries.add(VGroup(card, arrow))
        self.play(*focus(1), names.animate.set_opacity(0.2), *[names[i].animate.set_opacity(1) for i in (by_x[0], by_x[-1])], LaggedStart(*[FadeIn(s) for s in summaries], lag_ratio=0.3))
        self.marked_next_slide()

        sports = next(k for k in tops if "sports" in data.nodes[k]["name"].lower())
        # the first exemplar that reads as prose (some are box scores)
        prose = next(i for i in data.node(*sports)["exemplar_indices"] if sum(c.islower() for c in str(data.excerpt[i])) > 0.6 * len(str(data.excerpt[i])))
        post = excerpt_card(data.excerpt[prose], width=7.6, size=18, limit=260)
        evidence = VGroup(caption(f"Evidence for \u201c{data.name(*sports)}\u201d: a real post", 22), post).arrange(DOWN, buff=0.2).move_to(UP * 0.4)
        backing = BackgroundRectangle(evidence, color=WHITE, fill_opacity=0.85, buff=0.2)
        self.play(*focus(2), FadeOut(summaries), names.animate.set_opacity(0.2), FadeIn(backing), FadeIn(evidence, shift=UP * 0.2))
        self.marked_next_slide()

        root = Dot(LEFT * 5.6 + UP * 0.3, radius=0.12, color=DEFAULT_COLOR)
        branch_keys = [sports] + [k for k in tops if k != sports][:2]
        branches = VGroup(*[box(data.name(*k), 3.7, 0.7, size=19, color=DEFAULT_COLOR) for k in branch_keys]).arrange(DOWN, buff=0.45).move_to(LEFT * 2.6 + UP * 0.3)
        kids = [tuple(c) for c in data.node(*sports)["children"]][:3]
        leaves = VGroup(*[box(data.name(*k), 4.6, 0.6, size=17, color=COLOR_CYCLE[3]) for k in kids]).arrange(DOWN, buff=0.2).move_to(RIGHT * 2.9 + UP * 1.05)
        edges = VGroup(
            *[Line(root.get_center(), b.get_left(), color=ACCENT_COLOR, stroke_width=2) for b in branches],
            *[Line(branches[0].get_right(), leaf.get_left(), color=ACCENT_COLOR, stroke_width=2) for leaf in leaves],
        )
        tree = VGroup(edges, root, branches, leaves)
        tree_backing = BackgroundRectangle(tree, color=WHITE, fill_opacity=0.85, buff=0.3)
        self.play(*focus(3), FadeOut(evidence), FadeOut(backing), FadeIn(tree_backing), FadeIn(tree))
        self.marked_next_slide()

        query_string = "cheap launches to the Moon"
        hit = data.queries["topic_queries"][query_string][0]
        hit_key = (hit["layer"], hit["cluster"])
        pill = RoundedRectangle(width=6.4, height=0.75, corner_radius=0.37, color=DEFAULT_COLOR, stroke_width=3).set_fill(WHITE, 1).move_to(UP * 1.9)
        lens = VGroup(Circle(radius=0.13, color=ACCENT_COLOR, stroke_width=3), Line(ORIGIN, DR * 0.13, color=ACCENT_COLOR, stroke_width=3).shift(DR * 0.13)).move_to(pill.get_left() + RIGHT * 0.45)
        typed = caption(query_string, 24).next_to(lens, RIGHT, buff=0.3)
        found = m.hull(*hit_key, colour=HIGHLIGHT_COLOR, width=5)
        found_label = m.label(*hit_key, size=17).next_to(found, RIGHT, buff=0.15)
        hit_members = data.members(*hit_key)
        m.front(hit_members)
        self.play(*focus(4), FadeOut(tree), FadeOut(tree_backing), FadeIn(pill), FadeIn(lens))
        self.play(AddTextLetterByLetter(typed), run_time=0.8)
        self.play(Create(found), FadeIn(found_label), m.recolor(m.highlight_rgb(hit_members, HIGHLIGHT_COLOR, base=blend(m.layer_rgb(2), 0.7), dim=0.0)))
        self.section_out(SECTIONS[1])


# ===========================================================================
# 3. What People Did With It (storyboard 11-16)
# ===========================================================================
class UseCases(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[1])
        title = crisp_text("FOCUSEDLEAP", 64, font=SC_FONT).shift(UP * 1.5)
        context = crisp_lines(
            ["One of NSA's major unclassified knowledge-graph projects", "for understanding and exploring data."],
            30,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).next_to(title, DOWN, buff=0.4)
        decision = crisp_lines(
            ["Toponymy was chosen as its", "principal topic-modeling package."], 40, aligned_edge=ORIGIN
        ).next_to(context, DOWN, buff=0.9)
        self.play(FadeIn(title), FadeIn(context))
        self.play(FadeIn(decision))
        self.next_beat()

        h = headline("Papers, organized into hierarchical topics.", 44)
        screenshot = picture(IMG_FOCUSEDLEAP, 10.4, max_height=4.6).shift(DOWN * 0.45)
        cred = credit("Screenshot: FOCUSEDLEAP")
        self.play(FadeIn(h), FadeIn(screenshot), FadeIn(cred))
        self.next_beat()

        word = crisp_text("VICTORY TOAST", 84, font=SC_FONT)
        self.play(FadeIn(word))
        self.next_beat()

        word = crisp_text("CODEX", 120, font=SC_FONT)
        self.play(FadeIn(word))
        self.next_beat()

        word = crisp_text("IDEA", 120, font=SC_FONT)
        self.play(FadeIn(word))
        self.next_beat()

        name = crisp_text("VendReady", 96, font=SC_FONT).shift(UP * 0.4)
        soon = caption("Coming soon", 40).next_to(name, DOWN, buff=0.5)
        self.play(FadeIn(name), FadeIn(soon))
        self.next_beat()

        h = headline("The objects don't have to be documents.", 44)
        figure = picture(IMG_DEPENDENTS_MAP, 9.0, max_height=4.3, trim=True).shift(UP * 0.1)
        detail = crisp_lines(
            ["GitHub repositories, placed by the meaning of their READMEs.", "Regions named by Toponymy."],
            26,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).next_to(figure, DOWN, buff=0.3)
        cred = credit("Map: Steven Fazzio, dependents-map")
        self.play(FadeIn(h), FadeIn(figure), FadeIn(detail), FadeIn(cred))
        self.next_beat()

        h = headline("Two views of UMAP's impact.", 44)
        small_h, big_h = 3.7, 4.6
        academic = picture(IMG_CITATION_MAP, 9.0, max_height=big_h, crop_box=CITATION_MAP_BOX).move_to(DOWN * 1.0)
        software = picture(IMG_DEPENDENTS_MAP, 7.0, max_height=small_h, trim=True).move_to(RIGHT * 2.3 + DOWN * 0.8)
        labels = []
        for title, sub, x in [
            ("Academic impact", "the citation network", 0.0),
            ("Software impact", "GitHub projects that use umap-learn", 2.3),
        ]:
            labels.append(
                VGroup(crisp_text(title, 28), crisp_text(sub, 20, color=ACCENT_COLOR)).arrange(DOWN, buff=0.1).move_to([x, 1.7, 0])
            )
        academic_view = Group(academic, labels[0]).shift(LEFT * 9)
        software_view = Group(software, labels[1]).shift(RIGHT * 9)
        self.add(academic_view, software_view)
        cred_academic = credit("Citation map: J. Healy")
        self.play(FadeIn(h), FadeIn(cred_academic), academic_view.animate.shift(RIGHT * 9))
        self.marked_next_slide()

        cred_both = credit("Citation map: J. Healy; GitHub map: Steven Fazzio, dependents-map")
        self.play(
            academic.animate.scale(small_h / big_h).move_to(LEFT * 3.9 + DOWN * 0.8),
            labels[0].animate.move_to([-3.9, 1.65, 0]),
            software_view.animate.shift(LEFT * 9),
            FadeOut(cred_academic),
            FadeIn(cred_both),
            run_time=1.8,
        )
        self.next_beat()

        h = headline("An index to browse. A map to see.", 44)
        left = picture(IMG_FOCUSEDLEAP, 7.0, max_height=3.4).move_to(LEFT * 2.25 + DOWN * 0.7)
        right = picture(IMG_CITATION_MAP, 3.6, max_height=3.4, crop_box=CITATION_MAP_BOX).move_to(RIGHT * 4.0 + DOWN * 0.7)
        labels = VGroup()
        for pic, title, sub in [
            (left, "A hierarchy as an index", "folders to open and drill into"),
            (right, "A hierarchy as a map", "the whole collection at a glance"),
        ]:
            labels.add(VGroup(crisp_text(title, 28), crisp_text(sub, 20, color=ACCENT_COLOR)).arrange(DOWN, buff=0.1).move_to([pic.get_x(), 1.65, 0]))
        cred = credit("FOCUSEDLEAP; citation map: J. Healy")
        self.play(FadeIn(h), FadeIn(left), FadeIn(right), FadeIn(labels), FadeIn(cred))
        self.next_beat()

        h = headline("We want to do this with cyber data.", 44)
        workshop = crisp_text("GeekWeek", 40, font=SC_FONT, color=HIGHLIGHT_COLOR).move_to(UP * 1.9)
        figure = picture(IMG_CLOUDTRAIL, 9.0, max_height=3.2).shift(DOWN * 0.35)
        detail = crisp_lines(
            [
                "AWS CloudTrail logs, embedded instead of documents.",
                "A start, but harder than it looks.",
                "Different objects need different features.",
            ],
            24,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).next_to(figure, DOWN, buff=0.25)
        cred = credit("Screenshot: GeekWeek")
        self.play(FadeIn(h), FadeIn(workshop), FadeIn(figure), FadeIn(detail), FadeIn(cred))
        self.section_out(SECTIONS[2])


# ===========================================================================
# 4. Richer. Reusable. More Adaptable. (storyboard 17-26)
# ===========================================================================
def _raw_forest():
    ids = iter(range(100))

    def node(name, *kids):
        children = list(kids)
        return (next(ids), name, children)

    return [
        node(
            "Computers",
            node("Computers", node("Graphics"), node("Hardware", node("Hardware", node("Disk drives"), node("Monitors")))),
            node("Windows software"),
        ),
        node("Sports", node("Sports", node("Hockey"), node("Baseball"))),
        node("Science", node("Space"), node("Medicine")),
    ]


def prune_duplicate_children(node):
    """A child named like its parent is dropped and its children move up to the parent (as Toponymy's pruning does)."""
    nid, name, kids = node
    out = []
    for kid in kids:
        pruned = prune_duplicate_children(kid)
        out.extend(pruned[2] if pruned[1] == name else [pruned])
    return (nid, name, out)


def flatten_forest(forest):
    rows = []

    def walk(node, parent):
        rows.append((node[0], node[1], parent))
        for kid in node[2]:
            walk(kid, node[0])

    for root in forest:
        walk(root, None)
    return rows


RAW_FOREST = _raw_forest()
PRUNED_FOREST = [prune_duplicate_children(t) for t in RAW_FOREST]


def _leaf_ys(forest, top=1.6, step=0.5):
    leaves = []

    def walk(node):
        if node[2]:
            for kid in node[2]:
                walk(kid)
        else:
            leaves.append(node[0])

    for root in forest:
        walk(root)
    return {nid: top - i * step for i, nid in enumerate(leaves)}


LEAF_Y = _leaf_ys(RAW_FOREST)


def tree_layout(forest, x0, dx):
    """Columns by depth; leaves keep the same rows in the raw and pruned trees."""
    pos = {}

    def walk(node, depth):
        nid, _, kids = node
        for kid in kids:
            walk(kid, depth + 1)
        y = sum(pos[k[0]][1] for k in kids) / len(kids) if kids else LEAF_Y[nid]
        pos[nid] = np.array([x0 + depth * dx, y, 0.0])

    for root in forest:
        walk(root, 0)
    return pos


def tree_node(name, position):
    dot = Dot(position, radius=0.08, color=DEFAULT_COLOR)
    return VGroup(dot, crisp_text(name, 20).next_to(dot, RIGHT, buff=0.15))


def tree_edge(parent, child):
    """Runs from the end of the parent's label to the child's dot, so it never crosses a label."""
    start = parent.get_right() + RIGHT * 0.12
    end = child[0].get_left() + LEFT * 0.05
    return Line(start, end, color=ACCENT_COLOR, stroke_width=2).set_z_index(-1)


def static_tree(forest, pos):
    rows = flatten_forest(forest)
    nodes = {nid: tree_node(name, pos[nid]) for nid, name, _ in rows}
    edges = [tree_edge(nodes[p], nodes[nid]) for nid, _, p in rows if p is not None]
    return VGroup(*edges, *nodes.values())


class YearInReview(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[2])

        h = headline("Five things are new this year.", 44)
        cards = VGroup()
        for title, lines, color in [
            ("Dependable", ["stable enough to", "build on"], DEFAULT_COLOR),
            ("Richer", ["names, summaries,", "explanations"], COLOR_CYCLE[0]),
            ("Reusable", ["save, reload,", "reuse results"], COLOR_CYCLE[2]),
            ("Explorable", ["cleaner trees,", "interactive treemap"], COLOR_CYCLE[4]),
            ("Adaptable", ["more methods,", "more providers"], HIGHLIGHT_COLOR),
        ]:
            frame = RoundedRectangle(corner_radius=0.2, width=2.5, height=2.4, color=color, stroke_width=4)
            heading = crisp_text(title, 30).move_to(frame.get_top() + DOWN * 0.65)
            body = crisp_lines(lines, 18, aligned_edge=ORIGIN, color=ACCENT_COLOR).move_to(frame.get_center() + DOWN * 0.3)
            cards.add(VGroup(frame, heading, body))
        cards.arrange(RIGHT, buff=0.15)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(c) for c in cards], lag_ratio=0.2))
        self.next_beat()

        h = headline("Dependable enough to build on.")
        lead = crisp_lines(
            ["Hardened by real deployments, including air-gapped networks,", "so it fits into other people's tools and pipelines."],
            28,
            aligned_edge=ORIGIN,
        ).shift(UP * 1.2)
        pillars = VGroup()
        for title, subs in [
            ("Installs cleanly", ["standard packaging,", "dependencies included"]),
            ("Tested continuously", ["provider and notebook", "tests in CI"]),
            ("Fails clearly", ["handled provider errors,", "debugging callbacks"]),
            ("Configurable", ["API keys, token limits,", "saved models"]),
        ]:
            frame = RoundedRectangle(corner_radius=0.15, width=3.1, height=1.8, color=DEFAULT_COLOR, stroke_width=3)
            head = crisp_text(title, 22).move_to(frame.get_top() + DOWN * 0.5)
            body = crisp_lines(subs, 19, buff=0.08, aligned_edge=ORIGIN, color=ACCENT_COLOR).move_to(frame.get_center() + DOWN * 0.25)
            pillars.add(VGroup(frame, head, body))
        pillars.arrange(RIGHT, buff=0.2).shift(DOWN * 1.0)
        dep_tag = status_tag("New this year", COLOR_CYCLE[0])
        self.play(FadeIn(h), FadeIn(lead), FadeIn(dep_tag))
        self.play(LaggedStart(*[FadeIn(p) for p in pillars], lag_ratio=0.2))
        self.next_beat()

        note = credit("Illustrative example")
        new = status_tag("New this year", COLOR_CYCLE[0])
        self.persistent = (note, new)

        h = headline("More than a name.")
        name = crisp_text(TOPIC_NAMES[PEACEKEEPING], 72)
        self.play(FadeIn(h), FadeIn(name), FadeIn(note), FadeIn(new))
        self.marked_next_slide()

        h = self.swap_headline(h, "A summary when we need context.")
        self.play(name.animate.scale(0.6).move_to(UP * 1.5))
        summary = crisp_lines(
            [
                "Debates on mandating, deploying and funding missions",
                "that monitor ceasefires and protect civilians.",
            ],
            30,
            aligned_edge=ORIGIN,
        ).shift(UP * 0.3)
        self.play(FadeIn(summary))
        self.marked_next_slide()

        h = self.swap_headline(h, "An explanation when we need detail.")
        explanation = crisp_lines(
            [
                "Speeches repeatedly pair mission mandates with funding disputes,",
                "and keyphrases such as “ceasefire monitoring” recur across the group,",
                "unlike the neighbouring arms-control topic.",
            ],
            24,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).shift(DOWN * 1.4)
        rule = SurroundingRectangle(explanation, buff=0.3, corner_radius=0.15, color=ACCENT_COLOR)
        self.play(FadeIn(explanation), Create(rule))
        self.next_beat()

        h = headline("A result we can return to.")
        steps = VGroup(*[box(s, 2.6, 1.1, size=30) for s in ("Fit", "Save", "Reload", "Reuse")]).arrange(RIGHT, buff=0.8)
        links = VGroup(*[flow_arrow(a.get_right(), b.get_left()) for a, b in zip(steps, steps[1:])])
        line = caption("A model becomes an artifact beyond its original run.", 28).next_to(steps, DOWN, buff=0.8)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(s) for s in steps], lag_ratio=0.2), FadeIn(links), FadeIn(line))
        self.next_beat()

        h = headline("Cleaner trees to explore.")
        raw_pos = tree_layout(RAW_FOREST, -5.8, 2.45)
        pruned_pos = tree_layout(PRUNED_FOREST, -4.8, 3.2)
        raw_rows = flatten_forest(RAW_FOREST)
        kept = {nid for nid, _, _ in flatten_forest(PRUNED_FOREST)}
        pruned_parent = {nid: p for nid, _, p in flatten_forest(PRUNED_FOREST)}
        raw_parent = {nid: p for nid, _, p in raw_rows}
        nodes = {nid: tree_node(name, raw_pos[nid]) for nid, name, _ in raw_rows}
        edges = {(p, nid): tree_edge(nodes[p], nodes[nid]) for nid, _, p in raw_rows if p is not None}
        dups = [nid for nid in nodes if nid not in kept]
        edge_group = VGroup(*edges.values())
        say_a = caption("The same topic, repeated at several levels.", 26).move_to(DOWN * 2.85)
        self.play(
            FadeIn(h),
            FadeIn(edge_group),
            LaggedStart(*[FadeIn(n) for n in nodes.values()], lag_ratio=0.05),
            FadeIn(say_a),
        )
        self.play(*[nodes[i].animate.set_color(HIGHLIGHT_COLOR) for i in dups])
        self.marked_next_slide()

        say_b = caption("Redundant steps removed. Side topics stay.", 26).move_to(DOWN * 2.85)
        kept_edges = {e for e in edges if pruned_parent.get(e[1]) == e[0]}
        for p, c in kept_edges:
            edges[(p, c)].add_updater(
                lambda line, p=p, c=c: line.put_start_and_end_on(
                    nodes[p].get_right() + RIGHT * 0.12, nodes[c][0].get_left() + LEFT * 0.05
                )
            )

        def survivor(nid):
            while nid not in kept:
                nid = raw_parent[nid]
            return nid

        moves = []
        for nid, node in nodes.items():
            target = pruned_pos[nid] if nid in kept else pruned_pos[survivor(nid)]
            shift = target - node[0].get_center()
            moves.append(node.animate.shift(shift) if nid in kept else node.animate.shift(shift).set_opacity(0))
        self.play(
            *moves,
            *[FadeOut(edges[e]) for e in edges if e not in kept_edges],
            FadeOut(say_a),
            FadeIn(say_b),
            run_time=2,
        )
        new_edges = VGroup(
            *[tree_edge(nodes[p], nodes[c]) for c, p in pruned_parent.items() if p is not None and (p, c) not in kept_edges]
        )
        self.play(FadeIn(new_edges))
        self.next_beat()

        h = headline("More ways to explore the hierarchy.")
        tm, cells = treemap(10, 4.6)
        tm.shift(DOWN * 0.4)
        cred = credit("Interactive treemap: Kaleb Ruscitti").shift(UP * 0.4)
        self.play(FadeIn(h), FadeIn(tm), FadeIn(cred))
        self.play(
            *[rect.animate.set_fill(opacity=0.12) for rect, _, b, _ in cells if b != 1],
            *[rect.animate.set_stroke(HIGHLIGHT_COLOR, 8) for rect, _, b, _ in cells if b == 1],
        )
        self.next_beat()

        h = headline("More choice in how we build it.")
        rows = VGroup(
            VGroup(
                caption("Clustering methods", 26),
                VGroup(
                    box("Existing methods", 3.4, 0.9, size=26),
                    box("PLSCAN", 3.0, 0.9, color=HIGHLIGHT_COLOR, size=26, fill=HIGHLIGHT_COLOR),
                ).arrange(RIGHT, buff=0.5),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.3),
            VGroup(
                caption("Language-model providers", 26),
                VGroup(
                    box("OpenAI", 2.6, 0.9, size=26),
                    box("Anthropic", 2.6, 0.9, size=26),
                    box("Others via LiteLLM", 3.4, 0.9, color=HIGHLIGHT_COLOR, size=26, fill=HIGHLIGHT_COLOR),
                ).arrange(RIGHT, buff=0.5),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.3),
        ).arrange(DOWN, buff=0.8, aligned_edge=LEFT).shift(DOWN * 0.3)
        self.play(FadeIn(h), FadeIn(rows))
        self.next_beat()

        h = headline("We can see what happened.")
        prompt = crisp_lines(
            ["Here are keyphrases and examples", "for one group of documents:", "  ceasefire monitoring; mandate renewal", "Give the group a short topic name."],
            20,
            font=MONO_FONT,
        )
        response = crisp_lines(['{"topic_name":', f'  "{TOPIC_NAMES[PEACEKEEPING]}"}}'], 20, font=MONO_FONT)
        prompt_box = VGroup(SurroundingRectangle(prompt, buff=0.3, corner_radius=0.15, color=ACCENT_COLOR), prompt)
        response_box = VGroup(SurroundingRectangle(response, buff=0.3, corner_radius=0.15, color=HIGHLIGHT_COLOR), response)
        pair = VGroup(prompt_box, response_box).arrange(RIGHT, buff=1.2).shift(DOWN * 0.2)
        trace_arrow = flow_arrow(prompt_box.get_right(), response_box.get_left())
        labels = VGroup(
            caption("Prompt", 24).next_to(prompt_box, UP, buff=0.2),
            caption("Response", 24).next_to(response_box, UP, buff=0.2),
        )
        self.play(FadeIn(h), FadeIn(pair), FadeIn(labels), GrowArrow(trace_arrow))
        self.persistent = ()
        self.next_beat()

        h = headline("The biggest change is one you can't see.", 44)
        diagram = picture(IMG_OLD_ARCHITECTURE, 11.5, max_height=3.9).shift(DOWN * 0.55)
        stamp = crisp_text("STAMP", 40, font=SC_FONT, color=HIGHLIGHT_COLOR).move_to(UP * 1.9)
        why = caption("New kinds of data, such as cyber, were too hard to add.", 26).next_to(diagram, DOWN, buff=0.3)
        cred = credit("Diagram: Agustín Pabón")
        self.play(FadeIn(h), FadeIn(stamp), FadeIn(diagram), FadeIn(why), FadeIn(cred))
        self.next_beat()

        h = headline("So we made it modular.", 44)
        stages = VGroup(*[box(s, 2.0, 1.0, size=24) for s in ("Clustering", "Features", "Templates", "Naming", "Results")]).arrange(RIGHT, buff=0.7)
        stage_links = VGroup(*[flow_arrow(a.get_right(), b.get_left()) for a, b in zip(stages, stages[1:])])
        aim = crisp_lines(
            ["Separate, swappable pieces.", "Easier to build custom pipelines for new kinds of data."],
            28,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).next_to(stages, DOWN, buff=0.7)
        tag = status_tag("In progress")
        stamp = crisp_text("STAMP", 40, font=SC_FONT, color=HIGHLIGHT_COLOR).move_to(UP * 1.9)
        self.play(FadeIn(h), FadeIn(stamp), FadeIn(stages), FadeIn(stage_links), FadeIn(aim), FadeIn(tag))
        self.next_beat()

        h = headline("That creates room for the next questions.", 42)
        tree = static_tree(PRUNED_FOREST, tree_layout(PRUNED_FOREST, -6.0, 2.6))
        search = box("Search?", 2.6, 1.0, color=HIGHLIGHT_COLOR, size=30, fill=HIGHLIGHT_COLOR).move_to(RIGHT * 5.2 + DOWN * 0.15)
        to_search = flow_arrow(tree.get_right() + RIGHT * 0.2, search.get_left())
        self.play(FadeIn(h), FadeIn(tree), FadeIn(search), GrowArrow(to_search))
        self.section_out(SECTIONS[3])


# ===========================================================================
# 5. Experimental ways to explore the hierarchy (storyboard 27-37)
# ===========================================================================
class ThematicSearch(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[4])
        title = crisp_text("Thematic Search", 60, font=SC_FONT).shift(UP * 2.75)
        who = caption("Kaleb Ruscitti", 30).next_to(title, DOWN, buff=0.2)
        entries = picture(IMG_QUERY_ENTRIES, 9.4, max_height=4.0).shift(DOWN * 0.7)
        frame = SurroundingRectangle(entries, buff=0.03, color=DEFAULT_COLOR, stroke_width=3)
        line = caption("Composable queries over a topic hierarchy.", 26).move_to(DOWN * 3.25)
        cred = credit("Figure: Kaleb Ruscitti, Thematic Search documentation")
        self.play(FadeIn(title), FadeIn(who))
        self.play(FadeIn(entries), Create(frame), FadeIn(line), FadeIn(cred))
        self.next_beat()

        h = headline("Find something similar is one question.")
        data = corpus()
        neighbours = np.load(DATA / "20ng_query_neighbours.npz")
        moon, hockey = neighbours["cheap_launches_to_the_Moon"], neighbours["ice_hockey_playoffs"]
        m = RealMap(width=7.6, height=5.3, center=LEFT * 2.8 + DOWN * 0.45)
        m.front(hockey[:10])
        grey = m.grey_rgb()
        hits = grey.copy()
        hits[np.isin(m.idx, hockey[:10])] = color_to_rgb(RING_COLOURS[0])
        query = box("\u201cice hockey playoffs\u201d", 5.2, 0.75, size=24).move_to(RIGHT * 3.75 + UP * 1.75)
        cards = VGroup(*[excerpt_card(data.excerpt[i]) for i in hockey[[0, 3]]]).arrange(DOWN, buff=0.25)
        cards.next_to(query, DOWN, buff=0.4)
        found = caption("the 10 nearest posts, in red", 22).next_to(cards, DOWN, buff=0.3)
        cred = credit("Computed on 20 Newsgroups (all-mpnet-base-v2 embeddings)")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(grey), FadeIn(query), FadeIn(cred))
        markers = VGroup(*[Dot(p, radius=0.07, color=RING_COLOURS[0]).set_stroke(WHITE, 1.5) for p in m.scene_xy(hockey[:10])])
        self.play(m.recolor(hits), LaggedStart(*[GrowFromCenter(d) for d in markers], lag_ratio=0.05), LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.3), FadeIn(found))
        self.next_beat()

        if self.keep("membership"):
            h = headline("What belongs to this topic is another.")
            positions = {"rec": (0, 1.9), "sport": (-2.2, 0.4), "autos": (2.6, 0.4), "hockey": (-3.6, -1.1), "baseball": (-0.8, -1.1)}
            labels = {"rec": "rec", "sport": "rec.sport", "autos": "rec.autos", "hockey": "rec.sport.hockey", "baseball": "rec.sport.baseball"}
            nodes = {k: box(labels[k], 2.7, 0.7, size=22).move_to([*positions[k], 0]) for k in positions}
            edges = VGroup(
                *[Line(nodes[p].get_bottom(), nodes[c].get_top(), color=ACCENT_COLOR) for p, c in [("rec", "sport"), ("rec", "autos"), ("sport", "hockey"), ("sport", "baseball")]]
            )

            def doc_row(anchor, count=3, color=ACCENT_COLOR):
                return VGroup(*[page_icon(color) for _ in range(count)]).arrange(RIGHT, buff=0.12).next_to(anchor, DOWN, buff=0.55)

            hockey_docs, baseball_docs, autos_docs = doc_row(nodes["hockey"]), doc_row(nodes["baseball"]), doc_row(nodes["autos"])
            tree = VGroup(edges, *nodes.values(), hockey_docs, baseball_docs, autos_docs).shift(DOWN * 0.1)
            cred = credit("Hierarchy after Kaleb Ruscitti, Thematic Search (20 Newsgroups)")
            self.persistent = (cred,)
            self.play(FadeIn(h), FadeIn(tree), FadeIn(cred))
            self.play(nodes["sport"][0].animate.set_fill(HIGHLIGHT_COLOR, 0.3), nodes["sport"][0].animate.set_stroke(HIGHLIGHT_COLOR))
            self.marked_next_slide()

            h = self.swap_headline(h, "We can also go in the other direction.")
            picked = [hockey_docs[0], hockey_docs[1], baseball_docs[0], baseball_docs[1]]
            self.play(*[p.animate.set_color(HIGHLIGHT_COLOR) for p in picked])
            ups = VGroup(
                Arrow(hockey_docs.get_top(), nodes["hockey"].get_bottom(), buff=0.05, color=HIGHLIGHT_COLOR, stroke_width=4),
                Arrow(baseball_docs.get_top(), nodes["baseball"].get_bottom(), buff=0.05, color=HIGHLIGHT_COLOR, stroke_width=4),
                Arrow(nodes["hockey"].get_top(), nodes["sport"].get_bottom(), buff=0.05, color=HIGHLIGHT_COLOR, stroke_width=4),
                Arrow(nodes["baseball"].get_top(), nodes["sport"].get_bottom(), buff=0.05, color=HIGHLIGHT_COLOR, stroke_width=4),
            )
            ask = crisp_lines(["Given these results,", "what theme connects them?"], 26, aligned_edge=ORIGIN, color=ACCENT_COLOR)
            ask.move_to(RIGHT * 4.2 + DOWN * 2.1)
            self.play(LaggedStart(*[GrowArrow(a) for a in ups], lag_ratio=0.25), FadeIn(ask))
            self.marked_next_slide()

            h = self.swap_headline(h, "Hockey and baseball have a common theme.")
            theme = caption("theme: sports", 28, color=HIGHLIGHT_COLOR).next_to(nodes["sport"], LEFT, buff=0.3)
            self.play(FadeOut(ask), FadeIn(theme))
            self.marked_next_slide()

            h = self.swap_headline(h, "One outlier should not erase that theme.")
            outlier = Arrow(autos_docs[1].get_top(), nodes["autos"].get_bottom(), buff=0.1, color=REPEL_COLOR, stroke_width=4)
            strict = caption("strict common ancestor", 24, color=REPEL_COLOR).next_to(nodes["rec"], RIGHT, buff=0.3)
            self.play(autos_docs[1].animate.set_color(REPEL_COLOR), GrowArrow(outlier))
            self.play(nodes["rec"][0].animate.set_stroke(REPEL_COLOR, 6), FadeIn(strict))
            self.persistent = ()
            self.next_beat()

            h = headline("What is distinctive about this selection?")
            docs = VGroup(
                *[page_icon(c) for c in [COLOR_CYCLE[0]] * 5 + [COLOR_CYCLE[2]] * 4 + [REPEL_COLOR]]
            ).arrange(RIGHT, buff=0.15).move_to(UP * 1.35)
            docs_caption = caption("ten selected documents: 5 hockey, 4 baseball, 1 car", 22).next_to(docs, DOWN, buff=0.25)
            score_formula = MathTex(r"\mathrm{score}(T)=p_T\,\log\frac{p_T}{q_T}", color=DEFAULT_COLOR).scale(1.2).move_to(DOWN * 0.2)
            kl_note = caption("A term of the KL divergence: selection versus corpus", 24, color=HIGHLIGHT_COLOR).move_to(DOWN * 1.2)
            legend = crisp_lines(
                [
                    "membership: how strongly a document belongs to a topic, 0 to 1",
                    "p: average membership of the selected documents in T",
                    "q: average membership of the whole corpus in T",
                ],
                22,
                aligned_edge=ORIGIN,
                color=ACCENT_COLOR,
            ).move_to(DOWN * 2.45)
            self.play(FadeIn(h), LaggedStart(*[FadeIn(d) for d in docs], lag_ratio=0.08), FadeIn(docs_caption))
            self.play(FadeIn(score_formula), FadeIn(kl_note))
            self.play(FadeIn(legend))
            self.next_beat()

            h = headline("Score every topic. Keep the highest.")
            # q from the 18,846 posts of 20 Newsgroups: rec.* 3979, hockey 999, baseball 994, autos 990.
            n_posts = 18846
            topics = [
                ("rec", 1.0, 3979 / n_posts),
                ("rec.sport", 0.9, (999 + 994) / n_posts),
                ("rec.sport.hockey", 0.5, 999 / n_posts),
                ("rec.sport.baseball", 0.4, 994 / n_posts),
                ("rec.autos", 0.1, 990 / n_posts),
            ]
            scores = [p * math.log(p / q) for _, p, q in topics]
            best = max(range(len(topics)), key=scores.__getitem__)
            ys = [1.25 - 0.65 * i for i in range(len(topics))]
            heads = VGroup(
                MathTex("p", color=ACCENT_COLOR).move_to([-1.5, 1.95, 0]),
                MathTex("q", color=ACCENT_COLOR).move_to([-0.3, 1.95, 0]),
                MathTex(r"p\log(p/q)", color=ACCENT_COLOR).move_to([2.2, 1.95, 0]),
            )
            names, ps, qs, bars, values = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
            for (name, p, q), s, y in zip(topics, scores, ys):
                names.add(crisp_text(name, 22).move_to([0, y, 0]).align_to([-5.9, 0, 0], LEFT))
                ps.add(crisp_text(f"{p:.2f}", 22).move_to([-1.5, y, 0]))
                qs.add(crisp_text(f"{q:.2f}", 22).move_to([-0.3, y, 0]))
                bar = Rectangle(width=s * 1.5, height=0.35, color=ACCENT_COLOR, stroke_width=0).set_fill(ACCENT_COLOR, 0.6)
                bars.add(bar.move_to([1.0 + s * 0.75, y, 0]))
                values.add(crisp_text(f"{s:.2f}", 22).next_to(bar, RIGHT, buff=0.15))
            winner_frame = RoundedRectangle(corner_radius=0.12, width=11.4, height=0.6, color=HIGHLIGHT_COLOR, stroke_width=4).move_to([-0.4, ys[best], 0])
            strict = caption("strict common ancestor", 16, color=REPEL_COLOR).next_to(names[0], RIGHT, buff=0.3)
            takeaway = crisp_lines(
                ["A strict common ancestor must cover the car, so it is rec.", "The score averages: the car lowers p only from 1.0 to 0.9."],
                22,
                aligned_edge=ORIGIN,
                color=ACCENT_COLOR,
            ).move_to(DOWN * 2.75)
            cred = credit("q computed on 20 Newsgroups; score from Kaleb Ruscitti, Thematic Search")
            self.play(FadeIn(h), FadeIn(heads), FadeIn(names), FadeIn(ps), FadeIn(qs), FadeIn(cred))
            self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15), FadeIn(values))
            self.play(
                Create(winner_frame),
                bars[best].animate.set_fill(HIGHLIGHT_COLOR, 0.8),
                names[0].animate.set_color(REPEL_COLOR),
                FadeIn(strict),
                FadeIn(takeaway),
            )
            self.next_beat()

            h = headline("Any hierarchy will do.")
            m = RealMap(width=9.4, height=5.2, center=LEFT * 1.55 + DOWN * 0.5)
            groups = sorted(set(data.newsgroup))
            by_group = np.array([color_to_rgb(ManimColor(NEWSGROUP_PALETTE[groups.index(g) % 20])) for g in data.newsgroup[m.idx]])
            tag = caption("Supplied: the 20 newsgroup labels", 26).move_to([-6.6, 1.95, 0], aligned_edge=LEFT)
            cred = credit("Computed on 20 Newsgroups")
            key = VGroup()
            for prefix in dict.fromkeys(g.split(".")[0] for g in groups):
                block = VGroup(
                    *[
                        VGroup(Dot(radius=0.07, color=NEWSGROUP_PALETTE[groups.index(g) % 20]), crisp_text(str(g), 15, color=DEFAULT_COLOR)).arrange(RIGHT, buff=0.12)
                        for g in groups
                        if g.split(".")[0] == prefix
                    ]
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
                key.add(block)
            key.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            key.scale_to_fit_height(min(key.height, 5.3)).move_to([4.15, -0.5, 0], aligned_edge=LEFT)
            self.add(m.cloud)
            self.play(FadeIn(h), m.appear(by_group), FadeIn(tag), FadeIn(cred), LaggedStart(*[FadeIn(b, shift=LEFT * 0.2) for b in key], lag_ratio=0.15))
            self.marked_next_slide()

            learned = caption("Learned: Toponymy's 19 topics", 26).move_to(tag, aligned_edge=LEFT)
            top = data.n_layers - 1
            names = VGroup(*[m.label(top, c, size=16) for (_, c) in data.top_topics()])
            same = caption("Hand-labelled or learned, the same queries run on either.", 24).to_edge(DOWN, buff=0.3).shift(RIGHT * 1.4)
            self.play(m.recolor(m.layer_rgb(2)), FadeTransform(tag, learned), FadeOut(key), run_time=1.5)
            self.play(FadeIn(names), FadeIn(same))
            self.next_beat()

        h = headline("Close in meaning is not the same as in the topic.", 42)
        space = next(k for k in data.nodes if k[0] == 2 and "space" in data.nodes[k]["name"].lower())
        m = RealMap(width=9.0, height=4.9, center=LEFT * 1.9 + DOWN * 0.65)
        inside = data.queries["neighbours"]["cheap launches to the Moon"]["rings"]
        for k in (2500, 1000, 500, 100):
            m.front(moon[:k])
        grey = m.grey_rgb()
        outline = m.hull(*space, colour=DEFAULT_COLOR, width=4)
        topic = m.label(*space, size=18).next_to(outline, LEFT, buff=0.15)
        query = box("\u201ccheap launches to the Moon\u201d", 4.6, 0.65, size=21).move_to([-6.6, 2.05, 0], aligned_edge=LEFT)
        legend = VGroup(caption("share of the nearest posts", 21), caption("that sit inside the topic", 21)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        legend.move_to([3.35, 0.9, 0], aligned_edge=UL)
        cred = credit("Computed on 20 Newsgroups")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(grey), Create(outline), FadeIn(topic), FadeIn(query), FadeIn(cred), FadeIn(legend))
        rgb = grey.copy()
        below = legend
        for k, colour in zip((100, 500, 1000, 2500), RING_COLOURS):
            rgb[np.isin(m.idx, moon[:k]) & np.all(rgb == grey, axis=1)] = color_to_rgb(colour)
            line = VGroup(Dot(radius=0.11, color=colour), crisp_text(f"nearest {k:,}:", 24), crisp_text(f"{round(100 * inside[str(k)])}%", 24, color=DEFAULT_COLOR))
            line.arrange(RIGHT, buff=0.18).next_to(below, DOWN, buff=0.28 if below is legend else 0.2, aligned_edge=LEFT)
            self.play(m.recolor(rgb.copy()), FadeIn(line, shift=RIGHT * 0.2), run_time=0.9)
            below = line
            self.wait(0.5)
        spread = caption("The neighbours keep spreading. The topic stays put.", 24).to_edge(DOWN, buff=0.3).shift(RIGHT * 1.4)
        self.play(FadeIn(spread))
        self.next_beat()

        h = headline("Many ways in. One hierarchy.", 46)
        paths = [
            ["Semantic search\non topic descriptions", "A topic"],
            ["Keyword search", "A topic", "Move up or down\nthe tree"],
            ["Semantic search\non documents", "Find a theme", "Explore its\ncontents"],
        ]
        columns_x = [-4.6, 0.0, 4.6]
        grid = VGroup()
        links = VGroup()
        for r, labels in enumerate(paths):
            y = 1.3 - r * 1.35
            row = VGroup()
            for c, text in enumerate(labels):
                colour = HIGHLIGHT_COLOR if c == 1 else DEFAULT_COLOR
                row.add(box(text, 3.5, 1.0, size=22, color=colour).move_to([columns_x[c], y, 0]))
            for a, b in zip(row, row[1:]):
                links.add(flow_arrow(a.get_right(), b.get_left()))
            grid.add(row)
        way_in = caption("Annotated topics let a search land directly in the tree.", 28).move_to(DOWN * 2.95)
        self.play(FadeIn(h))
        for row in grid:
            self.play(FadeIn(row), run_time=0.8)
        self.play(LaggedStart(*[GrowArrow(a) for a in links], lag_ratio=0.15), FadeIn(way_in))
        self.persistent = ()
        self.close_beat("schema")

        if self.keep("schema"):
            h = headline("Queries move between documents and topics.", 44)
            schema = picture(IMG_QUERY_SCHEMA, 12.0).shift(DOWN * 0.2)
            follow = crisp_lines(
                ["Each arrow is one move between documents and topics.", "An investigation chains many moves."], 26, aligned_edge=ORIGIN, color=ACCENT_COLOR
            ).next_to(schema, DOWN, buff=0.6)
            cred = credit("Figure: Kaleb Ruscitti, Thematic Search")
            self.play(FadeIn(h), FadeIn(schema), FadeIn(follow), FadeIn(cred))
        self.section_out(SECTIONS[5])


# ===========================================================================
# 7. Closing (storyboard 52-54)
# ===========================================================================
class Closing(ReviewSlide):
    def construct(self):
        h = headline("This year: dependable, richer, reusable.", 44)
        items = VGroup(
            *[
                box(s, 3.1, 1.4, size=24)
                for s in (
                    "Dependable in other\npeople's tools",
                    "Summaries and\nexplanations",
                    "Saved, reloadable\nmodels",
                    "Explorable\nhierarchies",
                )
            ]
        ).arrange(RIGHT, buff=0.25)
        thanks = caption("With thanks to Kaleb Ruscitti and the Toponymy contributors", 28).next_to(items, DOWN, buff=0.9)
        self.play(FadeIn(h), FadeIn(items), FadeIn(thanks))
        self.next_beat()

        h = headline("Next: five concrete projects.", 44)
        projects = [
            ("Finish the refactoring", []),
            ("Build cyber annotation modules", []),
            ("Build an evaluation framework", []),
            ("Use it to find which modules and pipelines help", ["for cyber and for more traditional tasks"]),
            (
                "Incremental topic name updates",
                ["inject prior names, keep topics consistent over time", "preliminary work: Kaleb's temporal-mapper"],
            ),
        ]
        rows = VGroup()
        for number, (title, subs) in enumerate(projects, 1):
            frame = RoundedRectangle(
                corner_radius=0.15, width=11.6, height=0.7 + 0.28 * len(subs), color=DEFAULT_COLOR, stroke_width=3
            )
            badge = crisp_text(str(number), 30, color=HIGHLIGHT_COLOR).move_to(frame.get_left() + RIGHT * 0.55)
            text = crisp_text(title, 28)
            if subs:
                text = VGroup(text, crisp_lines(subs, 20, buff=0.05, color=ACCENT_COLOR)).arrange(
                    DOWN, buff=0.08, aligned_edge=LEFT
                )
            text.next_to(badge, RIGHT, buff=0.4)
            rows.add(VGroup(frame, badge, text))
        rows.arrange(DOWN, buff=0.15).shift(DOWN * 0.35)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.2))
        self.wait(1)


# ===========================================================================
# 6. From a Map to an Investigation (storyboard 38-51)
# ===========================================================================
class Investigation(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[4])

        h = headline("Ask. Discover. Explore.", max_width=10.5)
        cards = VGroup()
        for name, lines, color in [
            ("Ask", ["a specific question", "that needs an answer"], COLOR_CYCLE[0]),
            ("Discover", ["general interests and", "standing questions"], COLOR_CYCLE[2]),
            ("Explore", ["no precise question:", "what to investigate?"], COLOR_CYCLE[4]),
        ]:
            frame = RoundedRectangle(corner_radius=0.2, width=3.8, height=2.6, color=color, stroke_width=4)
            title = crisp_text(name, 44).move_to(frame.get_top() + DOWN * 0.7)
            body = crisp_lines(lines, 24, aligned_edge=ORIGIN, color=ACCENT_COLOR).move_to(frame.get_center() + DOWN * 0.45)
            cards.add(VGroup(frame, title, body))
        cards.arrange(RIGHT, buff=0.5).shift(DOWN * 0.1)
        framing = caption("The framing behind our research for the past five years.", 28).move_to(DOWN * 2.5)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(c) for c in cards], lag_ratio=0.25))
        self.play(FadeIn(framing))
        self.next_beat()

        h = headline("The map is a tool, not the goal.", 44)
        modes = VGroup(
            *[
                box(n, 2.8, 0.9, color=c, size=28)
                for n, c in (("Ask", COLOR_CYCLE[0]), ("Discover", COLOR_CYCLE[2]), ("Explore", COLOR_CYCLE[4]))
            ]
        ).arrange(RIGHT, buff=0.6).move_to(UP * 1.5)
        tools = VGroup(
            box("Map", 2.4, 1.0, color=HIGHLIGHT_COLOR, size=28, fill=HIGHLIGHT_COLOR),
            *[box(s, 2.4, 1.0, color=ACCENT_COLOR, size=26) for s in ("Search", "Topic tree", "Thematic query")],
        ).arrange(RIGHT, buff=0.35).move_to(DOWN * 0.5)
        serve = flow_arrow(tools.get_top(), modes.get_bottom())
        map_note = crisp_lines(
            ["broad awareness;", "relationships at a glance"], 20, aligned_edge=ORIGIN, color=HIGHLIGHT_COLOR
        ).next_to(tools[0], DOWN, buff=0.25)
        task = caption("The right tool depends on the task at hand.", 28).move_to(DOWN * 2.8)
        self.play(FadeIn(h), FadeIn(modes))
        self.play(FadeIn(tools), FadeIn(serve))
        self.play(FadeIn(map_note), FadeIn(task))
        self.next_beat()

        h = headline("One mode prompts a move in another.", 44)
        step_labels = [
            "Semantic\nsearch",
            "Walk the\ntopic tree",
            "See the topic\non the map",
            "Explore nearby topics\nand outliers",
            "Track it with a\ndiscovery card",
            "Alert when\nit changes",
        ]
        step_modes = [COLOR_CYCLE[0], COLOR_CYCLE[4], COLOR_CYCLE[4], COLOR_CYCLE[4], COLOR_CYCLE[2], COLOR_CYCLE[2]]
        steps = [box(s, 3.4, 1.2, size=24, color=c) for s, c in zip(step_labels, step_modes)]
        top = VGroup(*steps[:3]).arrange(RIGHT, buff=0.9).move_to(UP * 1.1)
        low = steps[3:]
        for step, above in zip(low, reversed(list(top))):
            step.move_to([above.get_x(), -0.7, 0])
        loop = VGroup(
            flow_arrow(top[0].get_right(), top[1].get_left()),
            flow_arrow(top[1].get_right(), top[2].get_left()),
            Arrow(top[2].get_bottom(), low[0].get_top(), buff=0.12, color=ACCENT_COLOR, stroke_width=4),
            flow_arrow(low[0].get_left(), low[1].get_right()),
            flow_arrow(low[1].get_left(), low[2].get_right()),
            Arrow(low[2].get_top(), top[0].get_bottom(), buff=0.12, color=HIGHLIGHT_COLOR, stroke_width=4),
        )
        again = caption("a new question", 18, color=HIGHLIGHT_COLOR).next_to(loop[5], RIGHT, buff=0.1)
        legend = VGroup(
            *[
                VGroup(Dot(radius=0.1, color=c), caption(n, 22)).arrange(RIGHT, buff=0.15)
                for n, c in (("Ask", COLOR_CYCLE[0]), ("Discover", COLOR_CYCLE[2]), ("Explore", COLOR_CYCLE[4]))
            ]
        ).arrange(RIGHT, buff=0.8).move_to(DOWN * 1.95)
        question = caption("Where does Thematic Search fit in this loop?", 28).move_to(DOWN * 2.7)
        self.play(
            FadeIn(h),
            LaggedStart(*[FadeIn(b) for b in steps], lag_ratio=0.15),
            FadeIn(loop),
            FadeIn(again),
            FadeIn(legend),
            FadeIn(question),
        )
        self.next_beat()

        h = headline("Where does document structure belong?", 44)
        tag = status_tag("Open research question")
        view = MapView(scale=0.5, shift=RIGHT * 3.3 + UP * 0.2)
        picks = [(0, 4), (3, 10), (7, 20), (3, 33), (5, 8), (1, 25)]
        chunks = VGroup()
        for order, (t, _) in enumerate(picks, 1):
            colour = BROAD_COLORS[view.topic_broad[t]]
            rect = Rectangle(width=2.4, height=0.45, color=colour, stroke_width=2).set_fill(colour, 0.25)
            rect.add(crisp_text(f"chunk {order}", 18).move_to(rect))
            chunks.add(rect)
        chunks.arrange(DOWN, buff=0.1).move_to(LEFT * 4.3 + UP * 0.4)
        doc_label = caption("one long document, in order", 22).next_to(chunks, DOWN, buff=0.25)
        threads, rings = VGroup(), VGroup()
        for rect, (t, j) in zip(chunks, picks):
            colour = BROAD_COLORS[view.topic_broad[t]]
            spot = view.topic_dots[t][j].get_center()
            threads.add(Line(rect.get_right(), spot, color=colour, stroke_width=2).set_opacity(0.7))
            rings.add(Circle(radius=0.12, color=colour, stroke_width=4).move_to(spot))
        asks = crisp_lines(
            ["Toponymy names chunks; someone must track the document.", "Which tool owns the pivot between chunks and documents?"],
            26,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).to_edge(DOWN, buff=1.0)
        self.play(
            FadeIn(h),
            FadeIn(tag),
            FadeIn(view.grey),
            FadeIn(view.colored),
            LaggedStart(*[FadeIn(c) for c in chunks], lag_ratio=0.15),
            FadeIn(doc_label),
        )
        self.play(LaggedStart(*[Create(line) for line in threads], lag_ratio=0.15), FadeIn(rings), FadeIn(asks))
        self.next_beat()

        h = headline("Toponymy is built for humans. What would agents need?", 42)
        tag = status_tag("Open research question")
        human_frame = RoundedRectangle(corner_radius=0.2, width=5.8, height=3.0, color=DEFAULT_COLOR, stroke_width=3)
        human_frame.move_to(LEFT * 3.6 + UP * 0.3)
        human = VGroup(
            crisp_text("For humans, today", 30),
            crisp_lines(["Titles: signposts", "Summaries: quick triage", "Explanations: deeper search"], 24, buff=0.2, color=ACCENT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to(human_frame)
        agent_frame = DashedVMobject(
            RoundedRectangle(corner_radius=0.2, width=5.8, height=3.0, color=HIGHLIGHT_COLOR, stroke_width=3),
            num_dashes=60,
        ).move_to(RIGHT * 3.6 + UP * 0.3)
        agent = VGroup(
            crisp_text("For agents?", 30, color=HIGHLIGHT_COLOR),
            crisp_lines(["Which summaries, statistics", "and information help an agent", "navigate a collection?"], 24, buff=0.2, color=ACCENT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to(agent_frame)
        phrase = crisp_lines(
            ["Human labels are brief.", "Agent descriptions must help decide membership."], 26, aligned_edge=ORIGIN
        ).move_to(DOWN * 2.4)
        self.play(FadeIn(h), FadeIn(tag), FadeIn(human_frame), FadeIn(human))
        self.play(FadeIn(agent_frame), FadeIn(agent))
        self.play(FadeIn(phrase))
        self.next_beat()

        view = MapView(scale=0.7, shift=DOWN * 1.7)
        banner = picture(IMG_TOPONYMY_LOGO, 4.2).to_edge(UP, buff=0.5)
        title = crisp_text("From Collections to Discovery", 52, font=SC_FONT).next_to(banner, DOWN, buff=0.3)
        sub = caption("Understanding a collection shows us what is worth asking.", 30).next_to(title, DOWN, buff=0.4)
        self.play(
            FadeIn(banner),
            FadeIn(title),
            FadeIn(sub),
            FadeIn(view.grey),
            FadeIn(view.colored),
            FadeIn(view.broad_labels(16)),
        )
        self.wait(1)


# ===========================================================================
# 8. Backup (not part of the 20 minutes)
# ===========================================================================
class Backup(ReviewSlide):
    def construct(self):
        title = crisp_text("Backup", 80, font=SC_FONT).shift(UP * 0.3)
        sub = caption("The year in releases and pull requests, for questions", 30).next_to(title, DOWN, buff=0.4)
        self.play(FadeIn(title), FadeIn(sub))
        self.next_beat()

        h = headline("A year of releases and merged work.", 44)
        chart = merge_chart(12.0, 2.4, annotate=True).shift(DOWN * 0.45)
        key = caption("Bars: pull requests merged per month, all branches (78 in total). Diamonds: public releases.", 22)
        key.next_to(chart, DOWN, buff=0.3)
        self.play(FadeIn(h), FadeIn(chart), FadeIn(key))
        self.next_beat()

        h = headline("Selected pull requests, by theme.", 44)
        themes = [
            (
                "Richer",
                COLOR_CYCLE[0],
                ["#102  2026-02-27  summaries and explanations", "#141  2026-04-21  summaries merged to main", "#144  2026-05-06  summary documentation"],
            ),
            (
                "Reusable",
                COLOR_CYCLE[2],
                ["#114  2026-03-18  save and reload models", "#181  2026-07-31  topic sizes saved with the model"],
            ),
            (
                "Explorable",
                COLOR_CYCLE[4],
                ["#94   2025-11-14  prune duplicate topic names", "#97   2025-12-11  cluster sizes in the HTML tree", "#103  2026-02-20  interactive treemap (Kaleb)"],
            ),
            (
                "Adaptable",
                HIGHLIGHT_COLOR,
                [
                    "#126  2026-04-12  LiteLLM namers",
                    "#151  2026-06-18  unified provider APIs",
                    "#156  2026-06-18  PLSCAN wrapper",
                    "#132  2026-05-05  prompt and response callbacks",
                    "#162  2026-08-06  executable documentation",
                ],
            ),
        ]
        panels = VGroup()
        for name, color, lines in themes:
            body = VGroup(crisp_text(name, 28), crisp_lines(lines, 17, buff=0.1, color=ACCENT_COLOR)).arrange(
                DOWN, aligned_edge=LEFT, buff=0.2
            )
            frame = RoundedRectangle(corner_radius=0.15, width=6.3, height=body.height + 0.5, color=color, stroke_width=3)
            body.move_to(frame, aligned_edge=LEFT).shift(RIGHT * 0.3)
            panels.add(VGroup(frame, body))
        panels.arrange_in_grid(rows=2, cols=2, buff=0.25).shift(DOWN * 0.2)
        opened = crisp_lines(
            ["Open when checked: #211 integrating refactor,", "#158 incremental label reuse and stability"],
            20,
            buff=0.05,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(p) for p in panels], lag_ratio=0.2), FadeIn(opened))

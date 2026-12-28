"""Agentic Toponymy and future directions for the SANAR2026 talk."""

import json
import textwrap

from real_map import DATA, RealMap

from review_common import *  # noqa: F401,F403
from review_common import (
    BROAD_COLORS,
    IMG_TOPONYMY_LOGO,
    MONO_FONT,
    REPEL_COLOR,
    SC_FONT,
    SECTIONS,
    MapView,
    ReviewSlide,
    box,
    caption,
    crisp_lines,
    crisp_text,
    flow_arrow,
    headline,
    picture,
    status_tag,
)


RESULTS_FILE = DATA / "ignite_results.json"  # written by prep/ignite_results_export.py from saved experiment outputs


def preliminary_tag(text="Preliminary: needs stronger evaluation"):
    return status_tag(text, color=REPEL_COLOR)


def result_bars(groups, series, values, centre=ORIGIN, width=9.0, height=3.0, chance=None, fmt="{:.0%}"):
    """Grouped bars with 95% whiskers. values[g][s] is [mean, low, high]. Returns (frame, bars, extras) to animate in turn."""
    left, bottom = centre[0] - width / 2, centre[1] - height / 2
    yp = lambda v: bottom + height * v
    slot = width / len(groups)
    bar_w = slot * 0.8 / len(series)
    bars, extras, labels = VGroup(), VGroup(), VGroup()
    for g, group in enumerate(groups):
        gx = left + slot * (g + 0.5)
        for s, (_, colour) in enumerate(series):
            mean, lo, hi = values[g][s]
            x = gx + (s - (len(series) - 1) / 2) * bar_w
            bars.add(
                Rectangle(width=bar_w * 0.82, height=max(height * mean, 0.02), stroke_width=0)
                .set_fill(colour, 0.9)
                .move_to([x, bottom, 0], aligned_edge=DOWN)
            )
            cap = bar_w * 0.18
            extras.add(
                VGroup(
                    Line([x, yp(lo), 0], [x, yp(hi), 0]),
                    Line([x - cap, yp(lo), 0], [x + cap, yp(lo), 0]),
                    Line([x - cap, yp(hi), 0], [x + cap, yp(hi), 0]),
                ).set_stroke(DEFAULT_COLOR, 2.5)
            )
            extras.add(caption(fmt.format(mean), 17, DEFAULT_COLOR).move_to([x, yp(hi) + 0.2, 0]))
        labels.add(crisp_lines(group.split("\n"), 21, buff=0.05, aligned_edge=ORIGIN, color=DEFAULT_COLOR).next_to([gx, bottom, 0], DOWN, buff=0.18))
    axis = Line([left - 0.15, bottom, 0], [left + width, bottom, 0], color=ACCENT_COLOR, stroke_width=2)
    legend = VGroup(
        *[
            VGroup(Rectangle(width=0.4, height=0.22, stroke_width=0).set_fill(colour, 0.9), caption(name, 19)).arrange(RIGHT, buff=0.12)
            for name, colour in series
        ]
    ).arrange(RIGHT, buff=0.45).next_to([centre[0], bottom + height, 0], UP, buff=0.35)
    frame = VGroup(axis, labels, legend)
    if chance is not None:
        levels = chance if isinstance(chance, (list, tuple)) else [chance] * len(groups)
        for g, level in enumerate(levels):
            seg = DashedLine([left + slot * g + 0.1, yp(level), 0], [left + slot * (g + 1) - 0.1, yp(level), 0], color=REPEL_COLOR, stroke_width=3)
            frame.add(seg)
        frame.add(caption("chance", 18, REPEL_COLOR).next_to(seg, RIGHT, buff=0.12))
    return frame, bars, extras


def chart_caption(main, small=None):
    """The slide's message, and an optional small line (judge, model) under it, both clear of the status tag."""
    lines = VGroup(caption(main, 25))
    if small:
        lines.add(caption(small, 19))
    return lines.arrange(DOWN, buff=0.1).move_to(DOWN * (2.72 if small else 2.85))


def show_bars(scene, frame, bars, extras, *also):
    scene.play(FadeIn(frame), *[FadeIn(m) for m in also])
    scene.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08))
    scene.play(FadeIn(extras))


# ===========================================================================
# 7. Agentic Toponymy
# ===========================================================================
MODE_COLOURS = {"Ask": COLOR_CYCLE[0], "Discover": COLOR_CYCLE[2], "Monitor": COLOR_CYCLE[5], "Explore": COLOR_CYCLE[4]}


class Agentic(ReviewSlide):
    NEXT_SECTION = 8  # the divider this scene ends on; decks without the agent experiments go straight to Future (6)

    def construct(self):
        self.section_in(SECTIONS[5])

        h = headline("Ask. Discover. Monitor. Explore.", max_width=10.5)
        modes = {
            "Ask": (["a specific question", "that needs an answer"], MODE_COLOURS["Ask"]),
            "Discover": (["what's new that", "I'd care about?"], MODE_COLOURS["Discover"]),
            "Monitor": (["known topics:", "tell me when they change"], MODE_COLOURS["Monitor"]),
            "Explore": (["no precise question:", "what to investigate?"], MODE_COLOURS["Explore"]),
        }

        def card(name, width, height, title_size):
            lines, color = modes[name]
            frame = RoundedRectangle(corner_radius=0.2, width=width, height=height, color=color, stroke_width=4)
            title = crisp_text(name, title_size)
            body = crisp_lines(lines, 22, buff=0.06, aligned_edge=ORIGIN, color=ACCENT_COLOR)
            return VGroup(frame, VGroup(title, body).arrange(DOWN, buff=0.2).move_to(frame))

        ask, explore = card("Ask", 3.5, 3.4, 44), card("Explore", 3.5, 3.4, 44)
        discover, monitor = card("Discover", 3.9, 1.6, 34), card("Monitor", 3.9, 1.6, 34)
        middle = VGroup(discover, monitor).arrange(DOWN, buff=0.2)
        cards = VGroup(ask, middle, explore).arrange(RIGHT, buff=0.45).shift(DOWN * 0.15)
        standing = caption("standing interests", 20).next_to(middle, UP, buff=0.12)
        axis = DoubleArrow(cards.get_corner(DL) + DOWN * 0.35, cards.get_corner(DR) + DOWN * 0.35, buff=0, color=ACCENT_COLOR, stroke_width=3, tip_length=0.18)
        ends = VGroup(
            caption("a precise question", 20).next_to(axis.get_start(), DOWN, buff=0.12, aligned_edge=LEFT),
            caption("no question yet", 20).next_to(axis.get_end(), DOWN, buff=0.12, aligned_edge=RIGHT),
        )
        framing = caption("Four ways people work with a collection.", 28).move_to(DOWN * 3.05)
        self.play(FadeIn(h), FadeIn(ask))
        self.play(FadeIn(explore))
        self.play(FadeIn(discover), FadeIn(standing))
        self.play(FadeIn(monitor))
        self.play(GrowFromCenter(axis), FadeIn(ends), FadeIn(framing))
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
        step_modes = [MODE_COLOURS[m] for m in ("Ask", "Explore", "Explore", "Explore", "Discover", "Monitor")]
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
                for n, c in MODE_COLOURS.items()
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
            ["People navigate by signposts.", "Agents need enough detail to decide where to look."], 26, aligned_edge=ORIGIN
        ).move_to(DOWN * 2.4)
        self.play(FadeIn(h), FadeIn(tag), FadeIn(human_frame), FadeIn(human))
        self.play(FadeIn(agent_frame), FadeIn(agent))
        self.play(FadeIn(phrase))
        self.next_beat()

        h = headline("Serving agents is adding annotations.", 44)
        tag = status_tag("Design direction")
        node = Dot(radius=0.2, color=DEFAULT_COLOR).move_to(LEFT * 4.8 + UP * 0.2)
        node_label = caption("a topic", 24).next_to(node, DOWN, buff=0.25)
        ideas = VGroup(
            *[
                box(s, 5.6, 0.65, size=22, color=HIGHLIGHT_COLOR if i == 0 else ACCENT_COLOR)
                for i, s in enumerate(
                    [
                        "a description that decides membership",
                        "contrastive explanations: not the neighbour",
                        "statistics an agent can query",
                        "a card describing the whole collection",
                        "a fidelity score for each description",
                    ]
                )
            ]
        ).arrange(DOWN, buff=0.15).move_to(RIGHT * 2.2 + UP * 0.1)
        links = VGroup(*[Line(node.get_right(), i.get_left(), color=ACCENT_COLOR, stroke_width=2) for i in ideas])
        note = caption("Many of these would fit as new annotators.", 26).move_to(DOWN * 2.55)
        self.play(FadeIn(h), FadeIn(tag), FadeIn(node), FadeIn(node_label))
        self.play(LaggedStart(*[AnimationGroup(Create(l), FadeIn(i)) for l, i in zip(links, ideas)], lag_ratio=0.2))
        self.play(FadeIn(note))
        self.section_out(SECTIONS[self.NEXT_SECTION])


# ===========================================================================
# 8. Future directions
# ===========================================================================
class Future(ReviewSlide):
    def representation_search(self):
        """Vision: once the pipeline can be judged, search the space of representations for ones that tell good stories."""
        h = headline("Next: search for representations that tell good stories.", 38)
        stages = [
            ("Representation", "an embedding\nof the data", DEFAULT_COLOR, None),
            ("UMAP", "robust to its parameters;\nfaster, reproducible\nin 0.6", DEFAULT_COLOR, None),
            ("PLSCAN", "built on HDBSCAN;\nfinds its own\ncluster sizes", DEFAULT_COLOR, None),
            ("Toponymy", "names the\nhierarchy", DEFAULT_COLOR, None),
            ("Judge", "a coherent story?\n(early days)", HIGHLIGHT_COLOR, HIGHLIGHT_COLOR),
        ]
        row = VGroup()
        for name, what, colour, fill in stages:
            card = box(name, 1.85, 0.9, size=22, color=colour, fill=fill)
            text = crisp_lines(what.split("\n"), 16, buff=0.04, aligned_edge=ORIGIN, color=ACCENT_COLOR).next_to(card, DOWN, buff=0.18)
            row.add(VGroup(card, text))
        for x, stage in zip(np.linspace(-5.2, 5.2, len(row)), row):
            stage.shift([x - stage[0].get_x(), 1.25 - stage[0].get_y(), 0])
        links = VGroup(*[flow_arrow(a[0].get_right(), b[0].get_left()) for a, b in zip(row, row[1:])])
        loop = CurvedArrow(row[-1][1].get_bottom() + DOWN * 0.15, row[0][1].get_bottom() + DOWN * 0.15, angle=-PI / 4, color=HIGHLIGHT_COLOR, stroke_width=4)
        loop_label = caption("agents propose new representations and embedding experiments", 22).next_to(loop, DOWN, buff=0.1)
        line = caption("Triaged automatically; people see only the promising ones, late in the pipeline.", 24).move_to(DOWN * 2.6)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(s) for s in row[:4]], lag_ratio=0.2), LaggedStart(*[GrowArrow(a) for a in links[:3]], lag_ratio=0.2))
        self.play(GrowArrow(links[3]), FadeIn(row[4]))
        self.play(Create(loop), FadeIn(loop_label))
        self.play(FadeIn(line))
        self.next_beat()

    def long_documents_aside(self):
        """Not in the SANAR 2026 flow; call from construct and add ASIDES["long documents"] to NOTES to bring it back."""
        h = headline("Some big questions lie beyond Toponymy.", 44)
        tag = status_tag("Outside this project")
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
            ["Long documents matter, and Toponymy only sees chunks.", "Tracking a document across its chunks is a separate problem."],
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

    def construct(self):
        self.section_in(SECTIONS[6])

        if self.keep("projects"):
            h = headline("Next: five concrete projects.", 44)
            projects = [
                ("Finish the refactoring", []),
                ("Build cyber annotation modules", []),
                ("Build an evaluation framework", []),
                ("Use it to find which modules and pipelines help", ["for analysts and agents, on cyber and more traditional data"]),
                (
                    "Incremental topic name updates",
                    ["inject prior names, keep topics consistent over time", "preliminary work: a temporal topic mapper"],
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
            self.next_beat()

        if self.extra("evaluation_teaser"):  # the SANAR talk ends its project list with a taste of item 3
            Evaluation.evaluation_teaser(self)

        if self.extra("representation_search"):
            self.representation_search()

        h = headline("From signposts to infrastructure.", 44)
        stages = VGroup(
            box("Signposts\non a map", 3.4, 1.5, size=28),
            box("Annotations on\na collection", 3.4, 1.5, size=28, color=ACCENT_COLOR),
            box("Infrastructure\nfor discovery", 3.4, 1.5, size=28, color=HIGHLIGHT_COLOR, fill=HIGHLIGHT_COLOR),
        ).arrange(RIGHT, buff=1.0).shift(UP * 0.2)
        links = VGroup(
            flow_arrow(stages[0].get_right(), stages[1].get_left()),
            flow_arrow(stages[1].get_right(), stages[2].get_left()),
        )
        line = crisp_lines(
            ["Most new needs start as a new annotator.", "Updates and temporal data also need new machinery."],
            26,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).move_to(DOWN * 2.2)
        self.play(FadeIn(h), FadeIn(stages[0]))
        self.play(GrowArrow(links[0]), FadeIn(stages[1]))
        self.play(GrowArrow(links[1]), FadeIn(stages[2]))
        self.play(FadeIn(line))
        self.next_beat()

        if self.keep("discussion"):
            h = headline("What would your agents need from a collection?", 44)
            tag = status_tag("For discussion")
            prompts = VGroup(
                *[
                    box(text, 11.6, 0.95, size=24, color=c)
                    for text, c in (
                        ("What should an agent know about a collection before it starts?", COLOR_CYCLE[0]),
                        ("Where does topic structure already show up in your workflows?", COLOR_CYCLE[2]),
                        ("What would you trust an agent to name, and what would you check?", COLOR_CYCLE[4]),
                    )
                ]
            ).arrange(DOWN, buff=0.3).shift(DOWN * 0.2)
            self.play(FadeIn(h), FadeIn(tag), LaggedStart(*[FadeIn(p) for p in prompts], lag_ratio=0.25))
            self.next_beat()

        m = RealMap(width=11.0, height=4.3, center=DOWN * 1.6)
        banner = picture(IMG_TOPONYMY_LOGO, 4.2).to_edge(UP, buff=0.5)
        title = crisp_text("From Collections to Discovery", 52, font=SC_FONT).next_to(banner, DOWN, buff=0.3)
        sub = caption("Understanding a collection shows us what is worth asking.", 30).next_to(title, DOWN, buff=0.4)
        names = m.labels(m.data.top_topics(), size=16, wrap=22, title=True)
        self.add(m.cloud)
        self.play(
            FadeIn(banner),
            FadeIn(title),
            FadeIn(sub),
            m.appear(m.layer_rgb(m.data.n_layers - 1)),
            FadeIn(names),
        )
        self.wait(1)


class Evaluation(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[7])
        self.evaluation_teaser()
        results = json.loads(RESULTS_FILE.read_text())["judge_games"]["haiku"]
        self.harder_decoys(results)
        self.broad_topics(results)
        self.section_out(SECTIONS[4])

    def evaluation_teaser(self):
        """The blind naming test on one real 20NG trial, then first results on three collections."""
        ev = json.loads((DATA / "naming_eval.json").read_text())
        ex = ev["example"]
        good = COLOR_CYCLE[2]
        centre = LEFT * 4.55 + DOWN * 0.45

        def description(title, body):
            head = caption(title, 20)
            content = VGroup(head, body).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            frame = RoundedRectangle(corner_radius=0.15, width=3.9, height=content.height + 0.45, color=HIGHLIGHT_COLOR, stroke_width=3)
            return VGroup(frame, content.move_to(frame)).move_to(centre)

        name = ex["name"][:1].upper() + ex["name"][1:]
        cards = {
            "name": description("The model sees the name", crisp_lines(textwrap.wrap(name, 22), 24, buff=0.08)),
            "name+summary": description(
                "… the name and summary",
                VGroup(
                    crisp_lines(textwrap.wrap(name, 30), 19, buff=0.06),
                    crisp_lines(textwrap.wrap(ex["summary"], 38), 14, buff=0.06, color=DEFAULT_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.15),
            ),
            "exemplars": description(
                "… or the raw evidence instead",
                VGroup(
                    *[crisp_lines(textwrap.wrap("– " + textwrap.shorten(p, 120, placeholder="…"), 38), 14, buff=0.05, color=DEFAULT_COLOR) for p in ex["exemplars"]]
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.15),
            ),
        }

        groups = VGroup()
        for letter, posts in zip("ABCD", ex["groups"]):
            frame = RoundedRectangle(corner_radius=0.12, width=4.2, height=1.5, color=ACCENT_COLOR, stroke_width=2)
            lines = crisp_lines([textwrap.shorten(p, 42, placeholder="…") for p in posts], 15, buff=0.12, color=DEFAULT_COLOR)
            body = VGroup(crisp_text(letter, 26, color=HIGHLIGHT_COLOR), lines).arrange(RIGHT, buff=0.25, aligned_edge=UP)
            if body.width > 3.9:
                body.scale_to_fit_width(3.9)
            groups.add(VGroup(frame, body.move_to(frame)))
        groups.arrange_in_grid(rows=2, cols=2, buff=0.25).move_to(RIGHT * 2.6 + DOWN * 0.45)
        groups_label = caption("Unseen posts: one group from the topic, three from random others", 20).next_to(groups, UP, buff=0.2)

        def pick(mode):
            chosen = groups[ex["choices"][mode]]
            ring = chosen[0].copy().set_stroke(good if ex["choices"][mode] == ex["answer"] else REPEL_COLOR, 6)
            arrow = Arrow(cards[mode].get_right(), chosen.get_left(), buff=0.1, color=good, stroke_width=5)
            return ring, arrow

        def verdict(mode):
            return "right" if ex["choices"][mode] == ex["answer"] else "wrong"

        h = headline("Does a topic's name pick out its own posts?", 42)
        line = caption(f"It picked the {verdict('name')} group. Chance is 1 in 4.", 26).move_to(DOWN * 2.85)
        cred = credit("Real trial: 20 Newsgroups, judged by Cohere command-a; 3 of 5 posts per group shown")
        self.play(FadeIn(h), FadeIn(cards["name"]), FadeIn(groups_label), LaggedStart(*[FadeIn(g) for g in groups], lag_ratio=0.15), FadeIn(cred))
        ring, arrow = pick("name")
        self.play(GrowArrow(arrow), Create(ring), FadeIn(line))
        self.marked_next_slide()

        for mode, text in (
            ("name+summary", f"Name and summary, what Toponymy produces: the {verdict('name+summary')} group again."),
            ("exemplars", "Raw evidence: how well a few real posts pick out their own group."),
        ):
            new_ring, new_arrow = pick(mode)
            new_line = caption(text, 26).move_to(line)
            self.play(FadeOut(arrow), FadeOut(ring), FadeTransform(cards["name" if mode == "name+summary" else "name+summary"], cards[mode]), FadeTransform(line, new_line))
            self.play(GrowArrow(new_arrow), Create(new_ring))
            ring, arrow, line = new_ring, new_arrow, new_line
            self.marked_next_slide()
        self.clear_beat()

        x0, span = -2.3, 7.4
        ys = [1.0, -0.25, -1.5]
        xp = lambda p: x0 + span * p
        first, second = "Cohere command-a", "GPT-5.5"

        def whisker(lo, hi, y, cap, width=2.5):
            return VGroup(
                Line([xp(lo), y, 0], [xp(hi), y, 0]),
                Line([xp(lo), y - cap, 0], [xp(lo), y + cap, 0]),
                Line([xp(hi), y - cap, 0], [xp(hi), y + cap, 0]),
            ).set_stroke(DEFAULT_COLOR, width).set_z_index(2)

        def bars(r, y, height, side=1, evidence_cap=0.1):
            """One judge's results as [mean, low, high]: name bar, summary extension, raw-evidence tick, and intervals."""
            name, both, raw = r["name"], r["name+summary"], r["exemplars"]
            reach = 0.65 * height
            tick_end = y + side * reach
            return {
                "name": Rectangle(width=span * name[0], height=height, stroke_width=0).set_fill(ACCENT_COLOR, 0.85).move_to([x0, y, 0], aligned_edge=LEFT),
                "summary": Rectangle(width=span * (both[0] - name[0]), height=height, stroke_width=0)
                .set_fill(HIGHLIGHT_COLOR, 0.9)
                .move_to([xp(name[0]), y, 0], aligned_edge=LEFT),
                "evidence": Line([xp(raw[0]), y - reach, 0], [xp(raw[0]), y + reach, 0], color=DEFAULT_COLOR, stroke_width=6),
                "name_ci": whisker(name[1], name[2], y, 0.22 * height),
                "both_ci": whisker(both[1], both[2], y, 0.22 * height),
                # the evidence tick's interval sits at its outer end, clear of the bar's
                "evidence_ci": whisker(raw[1], raw[2], tick_end, evidence_cap, width=2),
            }

        h = headline("First results: the finest topics in three collections.", 40)
        axis = Line([x0, -2.15, 0], [xp(1), -2.15, 0], color=ACCENT_COLOR, stroke_width=2)
        ticks = VGroup(*[caption(f"{p}%", 18).move_to([xp(p / 100), -2.4, 0]) for p in (0, 25, 50, 75, 100)])
        chance = DashedLine([xp(ev["chance"]), 1.6, 0], [xp(ev["chance"]), -2.15, 0], color=REPEL_COLOR, stroke_width=3)
        chance_label = caption("chance", 18, REPEL_COLOR).next_to(chance, UP, buff=0.08)
        labels, before, after, both_judges = VGroup(), VGroup(), VGroup(), VGroup()
        full, top, low = [], [], []
        for (title, key), y in zip((("20 Newsgroups", "20ng"), ("CloudTrail sessions", "cloudtrail"), ("SSH honeypots", "honeypot")), ys):
            r = ev["results"][key]
            labels.add(VGroup(crisp_text(title, 24), caption(f"{r['topics']} topics", 18)).arrange(DOWN, aligned_edge=RIGHT, buff=0.05).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT))
            full.append(bars(r[first], y, 0.5))
            top.append(bars(r[first], y + 0.22, 0.34))
            low.append(bars(r[second], y - 0.22, 0.34, side=-1))
            a, b = r[first], r[second]
            before.add(caption(f"{a['name'][0]:.0%}", 22, DEFAULT_COLOR).move_to([xp(1) + 0.3, y, 0], aligned_edge=LEFT))
            after.add(caption(f"{a['name'][0]:.0%} → {a['name+summary'][0]:.0%}", 22, DEFAULT_COLOR).move_to([xp(1) + 0.3, y, 0], aligned_edge=LEFT))
            both_judges.add(
                VGroup(
                    caption(f"{a['name+summary'][0]:.0%}  Cohere", 18, DEFAULT_COLOR).move_to([xp(1) + 0.3, y + 0.22, 0], aligned_edge=LEFT),
                    caption(f"{b['name+summary'][0]:.0%}  GPT-5.5", 18, DEFAULT_COLOR).move_to([xp(1) + 0.3, y - 0.22, 0], aligned_edge=LEFT),
                )
            )

        def part(rows, *keys):
            return VGroup(*[row[k] for row in rows for k in keys])

        def swatch(mob, text):
            return VGroup(mob, caption(text, 18)).arrange(RIGHT, buff=0.12)

        legend = VGroup(
            swatch(Rectangle(width=0.4, height=0.22, stroke_width=0).set_fill(ACCENT_COLOR, 0.85), "name only"),
            swatch(Line(DOWN * 0.16, UP * 0.16, color=DEFAULT_COLOR, stroke_width=6), "raw evidence (5 examples)"),
            swatch(whisker(0, 0.06, 0, 0.08), "95% interval over topics"),
            swatch(Rectangle(width=0.4, height=0.22, stroke_width=0).set_fill(HIGHLIGHT_COLOR, 0.9), "+ summary"),
        ).arrange(RIGHT, buff=0.45).move_to(UP * 2.05 + RIGHT * 0.9)
        line = caption("Names alone: on par with the raw evidence on newsgroups, short of it on logs.", 26).move_to(DOWN * 2.95)
        cred = credit("Judge: Cohere command-a")
        self.play(FadeIn(h), Create(axis), FadeIn(ticks), Create(chance), FadeIn(chance_label), FadeIn(labels), FadeIn(legend[:3]), FadeIn(cred))
        self.play(
            LaggedStart(*[GrowFromEdge(b, LEFT) for b in part(full, "name")], lag_ratio=0.2),
            LaggedStart(*[Create(c) for c in part(full, "evidence")], lag_ratio=0.2),
            FadeIn(before),
            FadeIn(line),
        )
        self.play(FadeIn(part(full, "name_ci", "evidence_ci")))
        self.marked_next_slide()

        new_line = caption("Summaries close most of the CloudTrail gap. Honeypot names: OK, not great.", 26).move_to(line)
        tag = status_tag("Early experiments: better ideas welcome")
        self.play(
            FadeIn(legend[3]),
            LaggedStart(*[GrowFromEdge(b, LEFT) for b in part(full, "summary")], lag_ratio=0.2),
            *[Transform(row["name_ci"], row["both_ci"]) for row in full],
            *[FadeTransform(b, a) for b, a in zip(before, after)],
            FadeTransform(line, new_line),
        )
        self.play(FadeIn(tag))
        self.marked_next_slide()

        keys = ("name", "summary", "evidence", "name_ci", "evidence_ci")
        stronger = caption("Same names, stronger judge: higher scores, same ranking.", 26).move_to(line)
        new_cred = credit("Judges: Cohere, GPT-5.5")
        self.play(
            *[Transform(row[k], small[k if k != "name_ci" else "both_ci"]) for row, small in zip(full, top) for k in keys],
            FadeTransform(after, both_judges),
            FadeTransform(new_line, stronger),
            FadeTransform(cred, new_cred),
        )
        self.play(
            LaggedStart(*[GrowFromEdge(VGroup(row["name"], row["summary"]), LEFT) for row in low], lag_ratio=0.2),
            LaggedStart(*[Create(row["evidence"]) for row in low], lag_ratio=0.2),
        )
        self.play(FadeIn(part(low, "both_ci", "evidence_ci")))
        self.marked_next_slide()

        step, height = 0.34, 0.24
        judges = ((first, "Cohere", step, 1), (second, "GPT-5.5", 0, 1), ("Jev", "Jev", -step, -1))
        rows = [[bars(ev["results"][key][judge], y + off, height, side=side, evidence_cap=0.04) for judge, _, off, side in judges] for key, y in zip(("20ng", "cloudtrail", "honeypot"), ys)]
        three_judges = VGroup(*[
            caption(f"{ev['results'][key][judge]['name+summary'][0]:.0%}  {short}", 16, DEFAULT_COLOR).move_to([xp(1) + 0.3, y + off, 0], aligned_edge=LEFT)
            for key, y in zip(("20ng", "cloudtrail", "honeypot"), ys) for judge, short, off, _ in judges
        ])
        # on screen: Cohere's shapes live in `full` (name_ci now shows the summary interval), GPT-5.5's in `low`
        moves = [(cur[k], new[0]["both_ci" if k == "name_ci" else k]) for cur, new in zip(full, rows) for k in keys]
        moves += [(cur[k], new[1][k]) for cur, new in zip(low, rows) for k in ("name", "summary", "evidence", "both_ci", "evidence_ci")]
        cheaper = caption("Jev as judge: close to GPT-5.5, at about a hundredth of the cost.", 26).move_to(line)
        self.play(
            *[Transform(mob, target) for mob, target in moves],
            FadeTransform(both_judges, three_judges),
            FadeTransform(stronger, cheaper),
            FadeTransform(new_cred, credit("Judges: Cohere, GPT-5.5, Jev")),
        )
        self.play(
            LaggedStart(*[GrowFromEdge(VGroup(r[2]["name"], r[2]["summary"]), LEFT) for r in rows], lag_ratio=0.2),
            LaggedStart(*[Create(r[2]["evidence"]) for r in rows], lag_ratio=0.2),
        )
        self.play(FadeIn(VGroup(*[VGroup(r[2]["both_ci"], r[2]["evidence_ci"]) for r in rows])))
        self.next_beat()

    def harder_decoys(self, results):
        """UN General Debate: one passage, eight candidate topics; decoys drawn at random or from the nearest topics."""
        h = headline("A harder test: decoys from the neighbouring topics.", 40)
        series = [("name", ACCENT_COLOR), ("name + summary", HIGHLIGHT_COLOR)]
        values = [[results["decoys"][f"{kind}|{d}"] for d in ("name", "name+summary")] for kind in ("global", "local")]
        frame, bars, extras = result_bars(["random decoys", "nearest-topic decoys"], series, values, centre=LEFT * 0.4 + UP * 0.05, width=7.0, height=2.7, chance=1 / 8)
        line = chart_caption(f"UN speeches, {results['decoy_topics']} topics, 8 choices. Same names: about 20 points lower.", "Judge: Claude Haiku. Claude Sonnet as judge shows the same pattern.")
        show_bars(self, frame, bars, extras, h)
        self.play(FadeIn(line), FadeIn(preliminary_tag()))
        self.next_beat()

    def broad_topics(self, results):
        """Finest vs broadest layer, nearest-topic decoys: the raw examples collapse on the broad topics."""
        h = headline("Broad topics need words, not examples.", 44)
        kinds = [("keywords", "keyphrases", COLOR_CYCLE[0]), ("name", "name", ACCENT_COLOR), ("name + summary", "name+summary", HIGHLIGHT_COLOR), ("3 raw examples", "exemplars", COLOR_CYCLE[4])]
        top = max(int(k) for k in results["topics_per_layer"])
        groups = [f"finest topics\n{results['topics_per_layer']['0']} topics, ~275 passages each", f"broadest topics\n{results['topics_per_layer'][str(top)]} topics, 5,000-8,000 passages each"]
        values = [[results["by_layer"][f"{layer}|{key}"] for _, key, _ in kinds] for layer in (0, top)]
        # the broadest layer has only seven topics, so its items have seven choices, not eight
        chances = [1 / 8, 1 / min(8, results["topics_per_layer"][str(top)])]
        frame, bars, extras = result_bars(groups, [(n, c) for n, _, c in kinds], values, centre=LEFT * 0.3 + UP * 0.1, width=10.4, height=2.6, chance=chances)
        line = chart_caption("A handful of examples can't describe a pile of thousands.", "Nearest-topic decoys. Judge: Claude Haiku. Sonnet agrees on the examples.")
        show_bars(self, frame, bars, extras, h)
        self.play(FadeIn(line), FadeIn(preliminary_tag()))  # last slide before the divider, which drops over it


# ===========================================================================
# Agents put to the test: preliminary experiments, results to be filled in
# ===========================================================================
class AgentExperiments(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[8])
        results = json.loads(RESULTS_FILE.read_text())["agents"]

        h = headline("How would we know it helps an agent?", 44)
        questions = VGroup(
            *[
                box(text, 3.8, 2.0, size=28, color=c)
                for text, c in (
                    ("Does it find\nwhat matters?", COLOR_CYCLE[0]),
                    ("Does it help it\ncount and compare?", COLOR_CYCLE[2]),
                    ("Do the names\nmatter?", COLOR_CYCLE[4]),
                )
            ]
        ).arrange(RIGHT, buff=0.5).shift(UP * 0.1)
        line = caption("Preliminary experiments on a collection with planted facts.", 26).move_to(DOWN * 2.2)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(q) for q in questions], lag_ratio=0.25), FadeIn(line), FadeIn(status_tag("Early work")))
        self.next_beat()

        h = headline("Toponymy as a toolbox for an agent.", 44)
        tools = [
            ("list_topics(parent)", "names and sizes at one level"),
            ("get_topic(id)", "summary, keyphrases, subtopics"),
            ("sample_documents(id)", "the evidence behind the name"),
            ("search_topics(query)", "the closest topics"),
            ("find_topic(document)", "where one document sits"),
            ("topic_breakdown(id, by)", "counts by year or region"),
        ]
        rows = VGroup()
        for call, what in tools:
            rows.add(VGroup(box(call, 5.4, 0.6, size=22, color=HIGHLIGHT_COLOR, font=MONO_FONT), caption(what, 24)).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(UP * 0.0)
        line = caption("Names and summaries say where to look; evidence checks it.", 26).move_to(DOWN * 2.75)
        self.play(FadeIn(h), FadeIn(status_tag("Built for these experiments; an MCP server is next")), LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.15), FadeIn(line))
        self.next_beat()

        h = headline("The experiment: same questions, different tools.", 40)
        task = box(f"{results['n_tasks']} questions\nwith known answers", 3.6, 1.6, size=26, color=DEFAULT_COLOR).move_to(LEFT * 4.6 + UP * 0.1)
        arms = VGroup(
            box("No tools: what the model already knows", 6.2, 0.75, size=22, color=ACCENT_COLOR, dashed=True),
            box("Keyword search", 6.2, 0.75, size=22, color=COLOR_CYCLE[0]),
            box("Semantic search (plain RAG)", 6.2, 0.75, size=22, color=COLOR_CYCLE[2]),
            box("Semantic search + the Toponymy tree", 6.2, 0.75, size=22, color=HIGHLIGHT_COLOR, fill=HIGHLIGHT_COLOR),
        ).arrange(DOWN, buff=0.22).move_to(RIGHT * 2.6 + UP * 0.1)
        links = VGroup(*[flow_arrow(task.get_right(), a.get_left()) for a in arms])
        line = crisp_lines(
            ["4,500 newsgroup posts with planted years and regions. Find posts, count and compare.", "Three models (Claude Haiku, Claude Sonnet, GPT Luna), repeated runs, scored automatically."],
            22, aligned_edge=ORIGIN, color=ACCENT_COLOR,
        ).move_to(DOWN * 2.65)
        self.play(FadeIn(h), FadeIn(task), LaggedStart(*[AnimationGroup(GrowArrow(l), FadeIn(a)) for l, a in zip(links, arms)], lag_ratio=0.25), FadeIn(line))
        self.next_beat()

        h = headline("So far: the tree matches plain retrieval. It doesn't beat it.", 38)
        arm_keys = [("no tools", "none", ACCENT_COLOR), ("keyword", "keyword", COLOR_CYCLE[0]), ("semantic", "semantic", COLOR_CYCLE[2]), ("semantic + tree", "toponymy", HIGHLIGHT_COLOR)]
        models = ["Haiku", "Sonnet", "Luna"]
        values = [[results["by_model"][m][key] for _, key, _ in arm_keys] for m in models]
        frame, bars, extras = result_bars(models, [(n, c) for n, _, c in arm_keys], values, centre=UP * 0.05, width=10.0, height=2.7, fmt="{:.2f}")
        line = chart_caption(f"Mean score over {results['n_tasks']} questions, with 95% intervals over questions.")
        show_bars(self, frame, bars, extras, h)
        self.play(FadeIn(line), FadeIn(preliminary_tag()))
        self.next_beat()

        h = headline("Do the names matter? Shuffle them and see.", 42)
        series = [("real names", HIGHLIGHT_COLOR), ("names shuffled among topics", REPEL_COLOR)]
        sh = results["shuffled"]
        groups = [f"find posts\n({sh['find|tasks']} questions)", f"count and compare\n({sh['count|tasks']} questions)"]
        values = [[sh[f"{g}|real"], sh[f"{g}|shuffled"]] for g in ("find", "count")]
        frame, bars, extras = result_bars(groups, series, values, centre=LEFT * 0.3 + UP * 0.05, width=7.0, height=2.7, fmt="{:.2f}")
        line = chart_caption("Same tree, same documents. When the agent counts, the names carry the weight.", "Claude Haiku; all four setups that include the tree, pooled.")
        show_bars(self, frame, bars, extras, h)
        self.play(FadeIn(line), FadeIn(preliminary_tag()))
        self.next_beat()

        h = headline("Early days: what these results are, and aren't.", 42)
        said = crisp_lines(
            [
                "– Broad topics need words, not a few examples.",
                "– Nearby decoys make a naming test honest.",
                "– On lookups, plain retrieval is already enough.",
                "– When an agent counts, the names matter.",
            ],
            24,
            buff=0.22,
            color=DEFAULT_COLOR,
        )
        needed = crisp_lines(
            [
                "– Stronger evaluation: humans, more judges.",
                "– Harder questions that need the whole collection.",
                "– Bigger collections, where search can't keep up.",
                "– Ground truth that doesn't rest on one model.",
            ],
            24,
            buff=0.22,
            color=DEFAULT_COLOR,
        )
        left = VGroup(crisp_text("What we can say so far", 28, color=HIGHLIGHT_COLOR), said).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        right = VGroup(crisp_text("What real results will take", 28, color=REPEL_COLOR), needed).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        cols = VGroup(left, right).arrange(RIGHT, buff=0.9, aligned_edge=UP).move_to(DOWN * 0.2)
        if cols.width > 12.6:
            cols.scale_to_fit_width(12.6)
        self.play(FadeIn(h), FadeIn(left))
        self.play(FadeIn(right), FadeIn(preliminary_tag("Preliminary experiments")))
        self.section_out(SECTIONS[6])

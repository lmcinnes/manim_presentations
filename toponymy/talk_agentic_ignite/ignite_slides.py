"""The IGNITE 1 deck (Beyond the Map: Turning Collections into Context for Analysts and Agents).

Same scenes as the SANAR2026 deck, with an agent-focused opening, a four-question roadmap on every section divider,
and some slides cut for an audience of agent builders. Cuts are made in code (see ReviewSlide.CUT), never by hiding
slides, because each clip starts on the previous clip's last frame. Scene order: talk_agentic_ignite/scene_order.txt; build with talk_agentic_ignite/build.sh.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common_resources"))  # the shared scenes

from agent_slides import Agentic, AgentExperiments, Evaluation, Future
from arch_slides import Architecture, Beyond, Cyber
from real_map import RealMap
from review_common import *  # noqa: F401,F403
from review_common import IMG_TOPONYMY_LOGO, SC_FONT, SECTIONS, ReviewSlide, box, caption, crisp_lines, crisp_text, headline, picture, status_tag
from slides import Legible, ThematicSearch
from speaker_notes import EXTRA_NOTES
from variants import make_variant

ROADMAP = [
    ("What's in this collection?", [SECTIONS[0], SECTIONS[1], SECTIONS[2], SECTIONS[3]]),
    ("Can we trust what it says?", [SECTIONS[7]]),
    ("Does it help an agent?", [SECTIONS[4], SECTIONS[5], SECTIONS[8]]),
    ("Your turn: how would you use it?", [SECTIONS[6]]),
]
AGENDA_DETAIL = [
    "what Toponymy does, cyber data, how it's built, what more it can say",
    "testing the names, with language models as judges",
    "searching a topic tree, and our first agent experiments",
    "and how would you know it was helping?",
]


class IgniteOpening(ReviewSlide):
    ROADMAP = ROADMAP

    def construct(self):
        logo = picture(IMG_TOPONYMY_LOGO, 9.0).shift(UP * 1.2)
        title = crisp_text("Beyond the Map", 56, font=SC_FONT).next_to(logo, DOWN, buff=0.7)
        sub = crisp_lines(
            ["Turning collections into context for analysts and agents", "IGNITE 1"], 28, buff=0.12, aligned_edge=ORIGIN, color=ACCENT_COLOR
        ).next_to(title, DOWN, buff=0.35)
        who = VGroup(
            crisp_text("John Healy", 30),
            crisp_text("Tutte Institute for Mathematics and Computing", 24, color=ACCENT_COLOR),
        ).arrange(DOWN, buff=0.1).next_to(sub, DOWN, buff=0.45)
        self.add(logo)
        self.play(FadeIn(title), FadeIn(sub), FadeIn(who))
        self.wait(1)
        self.next_beat()

        h = headline("Open-source tools from the Tutte Institute.", 42)
        tools = [
            ("UMAP", "maps of embeddings", DEFAULT_COLOR, None),
            ("HDBSCAN", "finds the clusters", DEFAULT_COLOR, None),
            ("DataMapPlot", "interactive data maps", DEFAULT_COLOR, None),
            ("Toponymy", "names the clusters,\nwith a language model", HIGHLIGHT_COLOR, HIGHLIGHT_COLOR),
        ]
        cards = VGroup()
        for name, what, colour, fill in tools:
            card = box(name, 2.9, 1.2, size=32, color=colour, fill=fill)
            text = crisp_lines(what.split("\n"), 21, buff=0.05, aligned_edge=ORIGIN, color=ACCENT_COLOR).next_to(card, DOWN, buff=0.25)
            cards.add(VGroup(card, text))
        cards.arrange(RIGHT, buff=0.35, aligned_edge=UP).shift(UP * 0.3)
        line = crisp_lines(["UMAP and HDBSCAN sit underneath BERTopic", "and many tools for exploring embeddings."], 25, aligned_edge=ORIGIN, color=ACCENT_COLOR).move_to(DOWN * 2.4)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(c) for c in cards[:3]], lag_ratio=0.2))
        self.play(FadeIn(cards[3]), FadeIn(line))
        self.next_beat()

        m = RealMap(width=10.0, height=3.9, center=DOWN * 1.75)
        h = headline("Ask your agent: what's in this collection?", 42)
        sub = caption("Search needs a question. A new collection doesn't come with one.", 26).next_to(h, DOWN, buff=0.25)
        search = RoundedRectangle(width=6.4, height=0.75, corner_radius=0.375, color=DEFAULT_COLOR, stroke_width=3).next_to(sub, DOWN, buff=0.3)
        ring = Circle(radius=0.13, stroke_width=3, color=ACCENT_COLOR)
        handle = Line(ring.get_corner(DR), ring.get_corner(DR) + DR * 0.12, stroke_width=3, color=ACCENT_COLOR)
        glass = VGroup(ring, handle).move_to(search.get_left() + RIGHT * 0.45)
        prompt = caption("what would you search for?", 24).next_to(glass, RIGHT, buff=0.25)
        self.play(FadeIn(h), FadeIn(sub), Create(search), FadeIn(glass), FadeIn(prompt))
        self.add(m.cloud)
        self.play(m.appear(m.grey_rgb()), run_time=1.5)
        self.marked_next_slide()

        new_h = headline("We built a table of contents for collections.", 42)
        new_sub = caption("Then we tested whether agents use it. The answer surprised us.", 26).move_to(sub)
        names = m.labels(m.data.top_topics(), size=16, wrap=22, title=True)
        self.play(
            FadeTransform(h, new_h),
            FadeTransform(sub, new_sub),
            FadeOut(search),
            FadeOut(glass),
            FadeOut(prompt),
            m.recolor(m.layer_rgb(m.data.n_layers - 1)),
            run_time=1.5,
        )
        self.play(FadeIn(names))
        self.next_beat()

        h = headline("Four questions.", 46)
        rows = VGroup()
        for number, ((question, _), detail) in enumerate(zip(ROADMAP, AGENDA_DETAIL), 1):
            text = VGroup(crisp_text(question, 32), caption(detail, 22)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            rows.add(text)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(DOWN * 0.25 + RIGHT * 0.4)
        badges = VGroup(
            *[crisp_text(str(n), 34, color=HIGHLIGHT_COLOR).move_to([rows.get_left()[0] - 0.55, r[0].get_y(), 0]) for n, r in enumerate(rows, 1)]
        )
        rows = VGroup(*[VGroup(b, r) for b, r in zip(badges, rows)])
        self.play(FadeIn(h), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.3))
        self.section_out(SECTIONS[0])


def variant(base, **kwargs):
    return make_variant(base, "Ignite", ROADMAP, __name__, **kwargs)


IgniteLegible = variant(Legible, extra={"whole_cluster", "whole_cluster_test"}, insert_notes={9: EXTRA_NOTES["whole_cluster"], 10: EXTRA_NOTES["whole_cluster_test"]})
IgniteCyber = variant(Cyber, cut={"representations"}, drop_notes=range(6, 12))
IgniteArchitecture = variant(
    Architecture,
    cut={"internals", "executor", "why", "where"},
    drop_notes=(1, 2, 3, 5, 6, 8, 9, 10),
    extra_notes={1: "- For this room: an annotator is a small, isolated class with declared inputs and outputs. That's exactly the kind of code an agent writes well, and a bad one can't break anything else. Hold that thought; it comes back at the end of the next section."},
)
IgniteBeyond = variant(Beyond, extra={"annotator_search"}, insert_notes={6: EXTRA_NOTES["annotator_search"]})
IgniteEvaluation = variant(Evaluation)
IgniteThematicSearch = variant(
    ThematicSearch,
    cut={"membership", "schema"},
    drop_notes=(*range(2, 10), 12),
    extra_notes={3: "- For this audience: each way into the tree is a tool an agent could call. That's where we go next: do agents get anything from them?"},
)
IgniteAgentic = variant(Agentic)
IgniteAgentExperiments = variant(AgentExperiments)
IgniteFuture = variant(
    Future,
    cut={"projects"},
    drop_notes=(0,),
    extra_notes={1: "- Backup prompt if the room is quiet: what should a topic tree expose to an agent: names and summaries, vectors such as topic centroids, or both? Our shuffle test hints at both: vectors did the lookups, names did the counting. Toponymy already computes centroids; we just don't hand them to the agent yet."},
)

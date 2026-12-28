"""The Curry Comma Colloquium deck: the SANAR2026 talk for a general mathematics audience.

The full SANAR flow (including the UMAP 0.6, Wasserstein and KL-divergence material); the pipeline (Represent, Map,
Cluster, Name, Judge, Use) as the roadmap, on an overview slide and on every section divider; the UN evaluation and
whole-cluster slides; and a closing slide on searching the space of representations. No agent-experiment results. Scene order: talk_timc_colloquium/scene_order.txt; build with talk_timc_colloquium/build.sh.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common_resources"))  # the shared scenes

from agent_slides import Agentic, Evaluation, Future
from arch_slides import Architecture, Beyond, Cyber
from review_common import *  # noqa: F401,F403
from review_common import SECTIONS, crisp_lines, crisp_text, headline, pipeline_strip
from slides import Legible, Opening, ThematicSearch
from speaker_notes import EXTRA_NOTES, NOTES
from variants import make_variant

STAGES = ["Represent", "Map", "Cluster", "Name", "Judge", "Use"]
LIT = {
    SECTIONS[0]: (1, 2, 3),  # Making Collections Legible: one pass through, on text
    SECTIONS[1]: (0,),  # Taking It to Cyber Data: the representation question
    SECTIONS[2]: (3,),  # An Extensible Architecture: inside the naming step
    SECTIONS[3]: (3,),  # Beyond the Map: more than names
    SECTIONS[7]: (4,),  # Are the Names Any Good?
    SECTIONS[4]: (5,),  # Toponymy for Search
    SECTIONS[5]: (5,),  # Agentic Toponymy
    SECTIONS[6]: ("loop",),  # Future Directions: close the loop
}
DIVIDER_NOTES = {
    "Opening": "Divider: Making Collections Legible. One pass through the pipeline, on text: map, cluster, name.",
    "Legible": "Divider: Taking It to Cyber Data. Back to the start of the pipeline: what's the right representation when the data isn't prose?",
    "Cyber": "Divider: An Extensible Architecture. Inside the naming step: how Toponymy is built so new kinds of evidence are easy to add.",
    "Architecture": "Divider: Beyond the Map. Still the naming step: what more it can say beyond names.",
    "Beyond": "Divider: Are the Names Any Good? The judge step: measuring what the pipeline produces.",
    "Evaluation": "Divider: Toponymy for Search. The use step: what you can do with a named hierarchy.",
    "ThematicSearch": "Divider: Agentic Toponymy. Still the use step: what would an agent need from it?",
    "Agentic": "Divider: Future Directions. Close the loop: once we can judge the output, search over the first step.",
}
# sections listed under their stage on the overview, top to bottom: stage index -> [(number, label)]
OVERVIEW = {
    0: [(2, "Cyber data")],
    3: [(3, "Architecture"), (4, "Beyond\nthe map")],
    4: [(5, "Are the\nnames any\ngood?")],
    5: [(6, "Search"), (7, "Agents")],
}


def numbered(number, text, size=21):
    lines = crisp_lines(text.split("\n"), size, buff=0.04)
    return VGroup(crisp_text(str(number), size + 4, color=HIGHLIGHT_COLOR), lines).arrange(RIGHT, buff=0.14, aligned_edge=UP)


def pipeline_overview(self):
    """The only slide with every section on it: the pipeline, each section under its stage, numbered in talk order."""
    h = headline("The talk, in one pipeline.", 42)
    strip = pipeline_strip(STAGES, colour=DEFAULT_COLOR).move_to(UP * 0.15)
    boxes = strip[0]
    labels = {}
    brace = BraceBetweenPoints(boxes[1].get_corner(DL) + DOWN * 0.08, boxes[3].get_corner(DR) + DOWN * 0.08, direction=DOWN, color=ACCENT_COLOR)
    labels[1] = VGroup(brace, numbered(1, "Making collections legible").next_to(brace, DOWN, buff=0.08))
    top = labels[1][1].get_bottom()[1] - 0.3
    for stage, items in OVERVIEW.items():
        y = top
        for number, text in items:
            item = numbered(number, text, size=20)
            item.move_to([boxes[stage].get_x(), y - item.height / 2, 0])
            labels[number] = item
            y -= item.height + 0.25
    loop = CurvedArrow(boxes[4].get_top() + UP * 0.1, boxes[0].get_top() + UP * 0.1, angle=PI / 6, color=HIGHLIGHT_COLOR, stroke_width=4)
    if loop.get_top()[1] < boxes.get_top()[1] + 0.3:  # curve the other way if the arrow bowed downwards
        loop = CurvedArrow(boxes[4].get_top() + UP * 0.1, boxes[0].get_top() + UP * 0.1, angle=-PI / 6, color=HIGHLIGHT_COLOR, stroke_width=4)
    labels[8] = VGroup(loop, numbered(8, "Future directions: close the loop").next_to(loop, UP, buff=0.06))
    self.play(FadeIn(h), FadeIn(strip))
    for n in sorted(labels):  # one at a time, slowly enough to say each section's name as it appears
        self.play(FadeIn(labels[n], shift=UP * 0.1), run_time=0.7)
        self.wait(1.6)


def variant(base, **kwargs):
    attrs = {"PIPELINE": STAGES, "PIPELINE_LIT": LIT, **kwargs.pop("attrs", {})}
    cls = make_variant(base, "Colloquium", [], __name__, attrs=attrs, **kwargs)
    if base.__name__ in DIVIDER_NOTES:
        NOTES[cls.__name__][-1] = DIVIDER_NOTES[base.__name__]
    return cls


TITLE_NOTE = """- Beyond the Map: where Toponymy is heading. Toponymy is our open-source library that clusters a collection and has a language model name every cluster, at several levels.
- For this audience the interesting parts are the mathematics underneath (UMAP, density-based clustering, submodular selection of evidence, optimal transport between sessions) and a new question: how do you evaluate a pipeline whose output is a story about the data?"""
OVERVIEW_NOTE = """- The talk in one picture, so people new to the field can find their place. Most data-science pipelines like ours run left to right: represent the data (an embedding), map it (UMAP), find clusters (HDBSCAN or PLSCAN), name them (Toponymy), judge the result, use it.
- The numbers are the order we'll go in. 1 is one pass through the middle, on text. 2 goes back to the start: what representation for data that isn't prose? 3 and 4 open up the naming step. 5 is how we judge it. 6 and 7 are what you do with it.
- 8 is the punchline: once we can judge the output, close the loop and search over the representation itself.
- Each section divider shows this strip with the current stage lit."""
REPRESENTATION_NOTE = """- The direction I'm most excited about. The program has built the pieces one at a time: UMAP for dimension reduction, PLSCAN for clustering (built on HDBSCAN; it finds its own minimum cluster size), and Toponymy to name the resulting hierarchy.
- Be precise if asked: these are robust to their parameters, not parameter-free. UMAP 0.6's speed and stable, reproducible results make for faster and more consistent pipelines, and its repulsion strength is a solid, meaningful dial; PLSCAN still has min_samples.
- What's new is that we're at the early stages of evaluating the whole pipeline: does it tell a coherent, useful story about the data? The judge games you saw are the first piece.
- Once that evaluation is solid, the representation becomes something to search over. Which embedding, which features, which distance (the counts versus Wasserstein comparison was one hand-run example) tells the best story?
- And agents are well placed to do that search: propose creative embedding experiments, run the pipeline, and let the judges triage them, so a human only looks at the promising ones, late in the pipeline."""

ColloquiumOpening = variant(
    Opening,
    extra={"agenda"},
    drop_notes=(0,),
    insert_notes={0: TITLE_NOTE, 2: OVERVIEW_NOTE},
    attrs={"SUBTITLE": ["Next-generation Toponymy for cyber and complex data", "Curry Comma Colloquium"], "agenda_slide": pipeline_overview},
)
ColloquiumLegible = variant(
    Legible,
    extra={"whole_cluster", "whole_cluster_test"},
    insert_notes={
        9: EXTRA_NOTES["whole_cluster"].replace("The obvious alternative, and the question an agent builder will ask:", "The obvious alternative:"),
        10: EXTRA_NOTES["whole_cluster_test"].replace(
            "Scored with the passage game I'll show in the evaluation section:", "Scored with a passage-matching game I'll come back to in section 5:"
        ),
    },
)
ColloquiumCyber = variant(Cyber)
ColloquiumArchitecture = variant(Architecture)
ColloquiumBeyond = variant(Beyond)
ColloquiumEvaluation = variant(Evaluation)
ColloquiumThematicSearch = variant(ThematicSearch)
ColloquiumAgentic = variant(Agentic, attrs={"NEXT_SECTION": 6})
ColloquiumFuture = variant(Future, cut={"discussion"}, extra={"representation_search"}, drop_notes=(2,), insert_notes={1: REPRESENTATION_NOTE})

"""The SANAR2026 talk: Beyond the Map, Next-generation Toponymy for cyber and complex data (30 minutes, 81 slides).

The order as given at SANAR2026: no UMAP 0.6 or counts/Wasserstein detour in the cyber section, no separate evaluation
section (the naming evaluation is "a taste of item 3" inside Future Directions), and no discussion slide. The shared
scenes carry fixes made since. Scene order: talk_sanar2026/scene_order.txt; build with talk_sanar2026/build.sh.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common_resources"))  # the shared scenes

from agent_slides import Agentic, Future  # noqa: E402
from arch_slides import Architecture, Beyond, Cyber  # noqa: E402
from slides import Legible, Opening, ThematicSearch  # noqa: E402
from speaker_notes import NOTES  # noqa: E402
from variants import make_variant  # noqa: E402


def variant(base, divider=None, **kwargs):
    """A SANAR copy of a scene; `divider` replaces the note on its closing section divider."""
    cls = make_variant(base, "Sanar", None, __name__, **kwargs)
    if divider:
        NOTES[cls.__name__][-1] = divider
    return cls


TASTE_NOTE = NOTES["Evaluation"][0].replace(
    "- We now have names and summaries on every topic. Are they any good? Evaluating topic names is new,",
    "- A taste of item 3. Evaluating topic names is new,",
)

SanarOpening = variant(Opening)
SanarLegible = variant(Legible)
SanarCyber = variant(Cyber, cut={"representations"}, drop_notes=range(6, 12))
SanarArchitecture = variant(Architecture)
SanarBeyond = variant(Beyond, divider="Section 5: Toponymy for Search.", attrs={"NEXT_SECTION": 4})
SanarThematicSearch = variant(ThematicSearch, divider="Section 6: Agentic Toponymy. Search is one tool; what about agents using these tools?")
SanarAgentic = variant(Agentic, divider="Section 7: Future Directions.", attrs={"NEXT_SECTION": 6})
SanarFuture = variant(
    Future,
    cut={"discussion"},
    extra={"evaluation_teaser"},
    drop_notes=(2,),  # the discussion slide
    insert_notes={1 + i: note for i, note in enumerate([TASTE_NOTE, *NOTES["Evaluation"][1:7]])},
)
# here the naming test follows the list rather than preceding it
NOTES["SanarFuture"][0] = NOTES["SanarFuture"][0].replace("the naming test you saw is", "the naming test on the next slides is")

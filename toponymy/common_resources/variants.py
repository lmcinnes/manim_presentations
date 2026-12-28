"""Talk variants over the shared scenes: each talk is a small file that subclasses the scenes it needs.

A variant can add a roadmap to every section divider (ROADMAP), leave beats out (CUT), add opt-in beats (EXTRA) and
override class attributes (attrs). Its speaker notes are derived from the base scene's, so slides and notes stay
aligned. Cuts are made in code, never by hiding PowerPoint slides: each clip starts on the previous clip's last frame.
"""

import re

from speaker_notes import NOTES


def divider_note(note, roadmap):
    """'Section 7: Agentic Toponymy. ...' becomes 'Question 3: <question> Agentic Toponymy. ...'."""
    for number, (question, sections) in enumerate(roadmap or [], 1):
        for title in sections:
            if title.replace("\n", " ") in note:
                return f"Question {number}: {question} " + re.sub(r"^Section \d+: ", "", note)
    return note


def make_variant(base, prefix, roadmap, module, cut=(), extra=(), drop_notes=(), insert_notes=None, extra_notes=None, attrs=None):
    """A copy of `base` named prefix + base name, with notes for exactly the slides it shows.

    drop_notes: indices of the base scene's notes to remove (slides that are cut).
    insert_notes: {position in the final list: note} for added slides, applied after dropping, in order.
    extra_notes: {position: text} appended to an existing note."""
    name = prefix + base.__name__
    notes = [note for i, note in enumerate(NOTES[base.__name__]) if i not in set(drop_notes)]
    for index, text in sorted((insert_notes or {}).items()):
        notes.insert(index, text)
    notes[-1] = divider_note(notes[-1], roadmap)
    for index, text in (extra_notes or {}).items():
        notes[index] += "\n" + text
    NOTES[name] = notes
    body = {"ROADMAP": roadmap, "CUT": frozenset(cut), "EXTRA": frozenset(extra), "__module__": module, **(attrs or {})}
    return type(name, (base,), body)

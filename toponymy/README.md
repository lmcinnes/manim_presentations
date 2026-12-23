# Toponymy talks

Three talks about [Toponymy](https://github.com/TutteInstitute/toponymy), built with Manim and manim-slides from one
shared set of scenes:

| Talk | Folder | Slides | Audience |
|---|---|---|---|
| Beyond the Map: Next-generation Toponymy for cyber and complex data (SANAR2026, 30 minutes) | `talk_sanar2026/` | 81 | analysts and data scientists |
| Beyond the Map: Turning Collections into Context for Analysts and Agents (IGNITE 1, one hour) | `talk_agentic_ignite/` | 80 | agent builders |
| Beyond the Map (TIMC colloquium) | `talk_timc_colloquium/` | 94 | mathematicians |

## Layout

Each talk has its own folder; everything the talks share is in `common_resources/`.

```
toponymy/
  talk_sanar2026/      the talks, one folder each: <name>_slides.py (the talk's scene variants),
  talk_agentic_ignite/   scene_order.txt (slide order), build.sh, and the built deck
  talk_timc_colloquium/
  common_resources/    shared by all three talks
    slides.py, arch_slides.py, agent_slides.py   the shared scenes (Opening, Legible, Cyber, Architecture, Beyond,
                                                 Evaluation, ThematicSearch, Agentic, AgentExperiments, Future)
    review_common.py   slide helpers, section dividers, and the variant switches below
    real_map.py        real data maps (20 Newsgroups, CloudTrail, honeypot) from data/
    morph_video.py     the CloudTrail map morphs
    speaker_notes.py   speaker notes for every shared scene, one per slide, in order
    variants.py        make_variant(): a talk's copy of a scene, with its slides and notes kept in step
    assets/, data/     images and the data the scenes draw (see prep/README.md for where each file comes from)
  prep/                scripts that rebuild common_resources/data/ from public data (see prep/README.md)
  pyproject.toml, uv.lock, manim.cfg   the environment and render settings for all three talks
```

The repository-root `config.py` supplies the TIMC look (`TIMCSlide`, colours, section slides); `review_common.py`
imports it from two levels up.

## Building a talk

You need [uv](https://docs.astral.sh/uv/), a LaTeX installation with `dvisvgm` (a few slides use `MathTex`), and
whatever system libraries Manim needs on your platform (see the
[Manim installation guide](https://docs.manim.community/en/stable/installation.html)). Then:

```bash
cd toponymy
uv sync                      # Python 3.12; manim, manim-slides, and pymixbox for config.py
./talk_sanar2026/build.sh    # or talk_agentic_ignite/build.sh, talk_timc_colloquium/build.sh; -ql for a quick draft
```

Each build renders the talk's scenes into the shared `media/` and `slides/` folders (both git-ignored) and writes
the deck (`toponymy_<talk>_720p.pptx`) into the talk's folder, with speaker notes on every slide. `python ../shrink_pptx.py <deck>` makes a
smaller copy for sharing. A full render takes roughly ten to twenty minutes per talk.

## How the variants work

A talk file subclasses the shared scenes it needs through `make_variant` (in `variants.py`), and can:

- **cut** beats (`cut={"representations"}`): whole slides left out at render time. Slides are never hidden in
  PowerPoint, because each clip starts on the previous clip's last frame, so a hidden slide leaves a visible jump;
- **add** opt-in beats (`extra={"whole_cluster"}`) that the base scenes leave out;
- **override** class attributes (`attrs={"NEXT_SECTION": 6}` for the divider a scene ends on, `SUBTITLE`, ...);
- set a **roadmap** on the section dividers: a list of questions (IGNITE) or a pipeline strip with the current
  stage lit (colloquium, `PIPELINE`/`PIPELINE_LIT`).

Speaker notes are derived from `speaker_notes.NOTES` with the same cuts and insertions (`drop_notes`,
`insert_notes`, `extra_notes`), so slides and notes stay aligned; a render prints a warning if a scene's slide and
note counts differ. Notes for opt-in slides live in `speaker_notes.EXTRA_NOTES`.

## Results shown in the decks

Some slides show preliminary experiments (the UN naming games, the whole-cluster naming test, the agent
experiments) and are labelled as such. The numbers come from `common_resources/data/*.json`, written by scripts in `prep/` from
saved experiment outputs; `prep/README.md` lists which script produced each file.

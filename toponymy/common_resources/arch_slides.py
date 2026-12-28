"""Cyber, architecture and beyond-the-map scenes for the SANAR2026 talk."""

import json
import textwrap

from real_map import DATA, NOISE_RGB, TOP_PALETTE, RealMap, corpus
from morph_video import FAINT, alpha_to, by_size, label_set, set_alpha

from review_common import *  # noqa: F401,F403
from review_common import (
    BROAD_COLORS,
    BROAD_NAMES,
    IMG_EXECUTOR,
    IMG_NEW_ARCHITECTURE,
    IMG_OLD_ARCHITECTURE,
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
    code_block,
    credit,
    crisp_lines,
    crisp_text,
    flow_arrow,
    headline,
    page_icon,
    picture,
    status_tag,
)

GREEN, RED, EMPTY = COLOR_CYCLE[2], REPEL_COLOR, ManimColor("#c9cdd8")


def mono(text, size=20, color=DEFAULT_COLOR):
    return crisp_text(text, size, font=MONO_FONT, color=color)


def small_tree(center=ORIGIN, width=5.4, gap=1.2, radius=0.17):
    """Two-layer cluster tree, three parents over six leaves; returns (group, parents, leaves)."""
    xs = np.linspace(-width / 2, width / 2, 6)
    leaves = VGroup(*[Dot([x, -gap / 2, 0], radius=radius, color=ACCENT_COLOR) for x in xs])
    parents = VGroup(
        *[Dot([(xs[2 * i] + xs[2 * i + 1]) / 2, gap / 2, 0], radius=radius * 1.3, color=DEFAULT_COLOR) for i in range(3)]
    )
    edges = VGroup(
        *[
            Line(parents[i].get_center(), leaves[2 * i + j].get_center(), color=ACCENT_COLOR, stroke_width=2)
            for i in range(3)
            for j in range(2)
        ]
    )
    return VGroup(edges, leaves, parents).move_to(center), parents, leaves


def annotation_card(title, rows, width=7.0):
    """One node's annotations: name, value and a state dot (computed, empty or failed)."""
    colours = {"computed": GREEN, "empty": EMPTY, "failed": RED}
    head = crisp_text(title, 26, font=MONO_FONT)
    body = VGroup()
    for i, (name, value, state) in enumerate(rows):
        y = -i * 0.52
        dot = Dot([0, y, 0], radius=0.09, color=colours[state])
        label = mono(name, 18).move_to([0, y, 0]).align_to([0.3, 0, 0], LEFT)
        val = caption(value, 20).move_to([0, y, 0]).align_to([3.7, 0, 0], LEFT)
        body.add(VGroup(dot, label, val))
    body.next_to(head, DOWN, buff=0.35, aligned_edge=LEFT)
    frame = SurroundingRectangle(VGroup(head, body), buff=0.3, corner_radius=0.15, color=ACCENT_COLOR)
    return VGroup(frame, head, body)


def cutout(path, width, max_height=None):
    """Transparent PNG trimmed to its visible pixels, keeping the alpha channel."""
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    mob = ImageMobject(np.array(im.crop(im.getbbox())))
    mob.scale_to_fit_width(width)
    if max_height is not None and mob.height > max_height:
        mob.scale_to_fit_height(max_height)
    return mob


def session_card(text, width=5.6, size=17):
    """A real session summary in a light card."""
    lines = crisp_lines(textwrap.wrap(str(text), 50), size, buff=0.06, color=DEFAULT_COLOR)
    if lines.width > width - 0.35:
        lines.scale_to_fit_width(width - 0.35)
    frame = RoundedRectangle(corner_radius=0.12, width=width, height=lines.height + 0.35, color=ACCENT_COLOR, stroke_width=2).set_fill(WHITE, 1)
    return VGroup(frame, lines.move_to(frame))


def requirement(title, sub, width=5.9, height=1.5, color=DEFAULT_COLOR):
    frame = RoundedRectangle(corner_radius=0.15, width=width, height=height, color=color, stroke_width=3)
    head = crisp_text(title, 28).move_to(frame.get_center() + UP * 0.28)
    body = caption(sub, 22).move_to(frame.get_center() + DOWN * 0.32)
    return VGroup(frame, head, body)


def overlay_rgb(m, path):
    """Colours from a per-session overlay file (prep/deck_overlays.py); rare categories are drawn on top."""
    overlay = np.load(path)
    labels = overlay["labels"]
    colours = {n: np.array(color_to_rgb(ManimColor(c))) for n, c in zip(overlay["names"], overlay["colours"])}
    for name in by_count(labels):
        m.front(np.flatnonzero(labels == name))
    return np.array([colours[l] for l in labels[m.idx]]), overlay


def by_count(labels):
    names, counts = np.unique(labels, return_counts=True)
    return names[np.argsort(-counts, kind="stable")]


def swatch_row(colours, text, size=17, dot=0.16):
    dots = VGroup(*[Square(side_length=dot, stroke_width=0).set_fill(c, 1) for c in colours]).arrange(RIGHT, buff=0.02)
    return VGroup(dots, caption(text, size, DEFAULT_COLOR)).arrange(RIGHT, buff=0.15)


def framer(maps, width, height, center, pct=3):
    """Map coordinates to the scene, framed on the dense core of all the aligned maps together."""
    every = np.vstack(maps)
    lo, hi = np.percentile(every, pct, axis=0), np.percentile(every, 100 - pct, axis=0)
    scale = min(width / (hi[0] - lo[0]), height / (hi[1] - lo[1]))
    return lambda p: np.column_stack([(p - (lo + hi) / 2) * scale, np.zeros(len(p))]) + np.asarray(center)


def glide(cloud, start, end, **kwargs):
    return UpdateFromAlphaFunc(cloud, lambda m, a: setattr(m, "points", (1 - a) * start + a * end), **kwargs)


# ===========================================================================
# 3. Taking it to cyber data
# ===========================================================================
class Cyber(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[1])

        h = headline("We wanted this for cyber data.", 44)

        def kind(title, sub, icon):
            frame = RoundedRectangle(corner_radius=0.2, width=3.9, height=3.2, color=DEFAULT_COLOR, stroke_width=3)
            icon.move_to(frame.get_center() + UP * 0.55)
            name = crisp_text(title, 28).move_to(frame.get_center() + DOWN * 0.7)
            more = caption(sub, 22).next_to(name, DOWN, buff=0.15)
            return VGroup(frame, icon, name, more)

        docs = page_icon(color=DEFAULT_COLOR, width=0.9, height=1.2)
        repo = VGroup(
            RoundedRectangle(corner_radius=0.1, width=1.5, height=1.1, color=DEFAULT_COLOR, stroke_width=3),
            crisp_text("README", 20, color=DEFAULT_COLOR),
        )
        records = VGroup(
            *[VGroup(Rectangle(width=1.5, height=0.28, color=DEFAULT_COLOR, stroke_width=3), Dot(radius=0.05, color=ACCENT_COLOR)) for _ in range(3)]
        )
        for row in records:
            row[1].move_to(row[0].get_left() + RIGHT * 0.2)
        records.arrange(DOWN, buff=0.08)
        cards = VGroup(
            kind("Documents", "prose", docs),
            kind("Software projects", "READMEs and metadata", repo),
            kind("Network records", "attributes and counts", records),
        ).arrange(RIGHT, buff=0.4).shift(DOWN * 0.1)
        line = caption("Toponymy began with text. Cyber data is mostly not prose.", 28).move_to(DOWN * 2.5)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(c) for c in cards], lag_ratio=0.25))
        self.play(FadeIn(line))
        self.next_beat()

        h = headline("What a cyber collection looks like.", 44)
        examples = json.loads((DATA / "cyber_examples.json").read_text())
        keys = ("time", "service", "action", "error", "identity", "agent")
        rows_ = [dict(zip(keys, ("time", "service", "action", "result", "identity", "agent")))] + examples["events"]
        cells = [[mono(r[k], 18 if i == 0 else 17, ACCENT_COLOR if i == 0 else REPEL_COLOR if k == "error" and r[k] != "ok" else DEFAULT_COLOR) for k in keys] for i, r in enumerate(rows_)]
        widths = [max(row[j].width for row in cells) for j in range(len(keys))]
        xs = np.cumsum([0] + [w + 0.45 for w in widths[:-1]])
        table = VGroup()
        for i, row in enumerate(cells):
            for j, cell in enumerate(row):
                table.add(cell.move_to([xs[j], -0.55 * i, 0], aligned_edge=LEFT).set_y(-0.55 * i))
        table.scale_to_fit_width(min(table.width, 12.2)).move_to(UP * 0.15)
        frame = SurroundingRectangle(table, buff=0.25, corner_radius=0.15, color=ACCENT_COLOR)
        ask = caption(f"{examples['n_events'] / 1e6:.2f} million calls like these. One row says little.", 26).move_to(DOWN * 2.55)
        cred = credit("Real data: flaws.cloud CloudTrail logs (Summit Route), anonymized")
        self.play(FadeIn(h), FadeIn(table), Create(frame), FadeIn(cred))
        self.play(FadeIn(ask))
        self.next_beat()

        cyber = corpus("cyber")
        s3 = next(k for k in cyber.nodes if k[0] == 1 and cyber.nodes[k]["name"].lower().startswith("s3 enumeration"))
        h = headline("Group calls into sessions, then map them.", 42)
        m = RealMap(data=cyber, width=7.4, height=5.2, center=LEFT * 2.75 + DOWN * 0.45, point_px=5.0, pct=3)
        biggest = sorted((k for k in cyber.nodes if k[0] == 1), key=lambda k: -cyber.nodes[k]["size"])[:6]
        questions = VGroup(*[crisp_text("?", 56, color=HIGHLIGHT_COLOR).set_stroke(WHITE, 3, background=True).move_to(m.centre(*k)) for k in biggest])
        session = session_card(cyber.excerpt[cyber.node(*s3)["exemplar_indices"][0]])
        panel = VGroup(caption("One real session", 24), session).arrange(DOWN, buff=0.25).move_to(RIGHT * 3.75 + DOWN * 0.2)
        cred = credit(f"{cyber.meta['n_docs']:,} sessions: one address and user agent, no gap over 30 minutes")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(m.grey_rgb()), FadeIn(panel), FadeIn(cred))
        self.play(m.recolor(m.layer_rgb(1)), LaggedStart(*[FadeIn(q, scale=0.5) for q in questions], lag_ratio=0.1), run_time=1.5)
        self.next_beat()

        h = headline("Toponymy can name them.", 44)
        m = RealMap(data=cyber, width=10.6, height=5.3, center=DOWN * 0.5, point_px=5.0, pct=3)
        top = cyber.n_layers - 1
        names = m.labels(cyber.top_topics(), size=17, wrap=22)
        cred = credit("Names: Toponymy with Cohere command-a, from sampled sessions")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(m.layer_rgb(1)), FadeIn(cred))
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.15) for n in names], lag_ratio=0.12))
        self.marked_next_slide()

        node = cyber.node(*s3)
        stats = node["stats"]
        members = cyber.members(*s3)
        title = box(cyber.name(*s3), 5.0, 0.8, size=24, color=HIGHLIGHT_COLOR, fill=HIGHLIGHT_COLOR)
        facts = crisp_lines(
            [f"{stats['sessions']:,} sessions, {stats['api_calls']:,} API calls", f"{stats['error_share']:.0%} of calls fail"],
            22,
            buff=0.1,
            color=DEFAULT_COLOR,
        )
        total = sum(stats["top_calls"].values())
        bars = VGroup()
        for call, count in list(stats["top_calls"].items())[:3]:
            label = mono(call.split(":")[1], 16, DEFAULT_COLOR)
            bar = Rectangle(width=2.6 * count / total + 0.05, height=0.26, stroke_width=0).set_fill(ACCENT_COLOR, 0.8)
            bars.add(VGroup(label, bar).arrange(RIGHT, buff=0.15))
        bars.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        junk = VGroup(
            caption("keyphrases from the text", 20, color=REPEL_COLOR),
            *[mono(k, 15, REPEL_COLOR) for k in node["keyphrases"][:3]],
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        lesson = caption("For logs, statistics are the evidence, not phrases.", 22)
        panel = VGroup(title, facts, caption("most common calls", 20), bars, junk, lesson).arrange(DOWN, buff=0.2)
        # Put the panel on the side away from the highlighted cluster.
        panel.to_edge(LEFT if m.centre(*s3)[0] > 0 else RIGHT, buff=0.35).shift(DOWN * 0.35)
        backing = BackgroundRectangle(panel, color=WHITE, fill_opacity=0.92, buff=0.2)
        m.front(members)
        ring = m.hull(*s3, colour=HIGHLIGHT_COLOR, width=5)
        self.play(
            Create(ring),
            m.recolor(m.highlight_rgb(members, m.topic_rgb(*s3), base=m.layer_rgb(1), dim=0.8)),
            FadeOut(names),
            FadeIn(backing),
            FadeIn(panel, shift=LEFT * 0.3),
        )
        self.next_beat()

        h = headline("The map follows the attack's stages.", 42)
        m = RealMap(data=cyber, width=8.0, height=5.2, center=LEFT * 2.35 + DOWN * 0.45, point_px=5.0, pct=3)
        stage_rgb, stage = overlay_rgb(m, DATA / "cyber_stage.npz")
        counts = {n: int((stage["labels"] == n).sum()) for n in stage["names"]}
        rows = VGroup(*[swatch_row([c], f"{n}  ({counts[n]:,})", size=18, dot=0.2) for n, c in zip(stage["names"], stage["colours"])]).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        legend = VGroup(
            caption("flaws.cloud stage, from the raw logs", 21),
            caption("never shown to the map or the names", 17),
            rows,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to(RIGHT * 4.3 + DOWN * 0.4)
        cred = credit("Stages: Summit Route's notes on the flaws.cloud dataset")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(m.grey_rgb()), FadeIn(cred))
        self.play(m.recolor(stage_rgb), LaggedStart(*[FadeIn(r) for r in legend], lag_ratio=0.2), run_time=1.5)
        self.next_beat()

        if self.keep("representations"):
            maps = np.load(DATA / "cloudtrail_umap06.npz")
            narrow = framer((maps["old"], maps["umap06"]), 7.6, 5.3, LEFT * 2.6 + DOWN * 0.4)
            wide = framer((maps["sentence"], maps["counts"], maps["wasserstein"]), 11.6, 5.0, DOWN * 0.35, pct=3)
            h = headline("UMAP 0.6: the same sessions, a better map.", 42)
            m = RealMap(data=cyber, point_px=4.0)
            m.cloud.points = narrow(maps["old"])
            version = crisp_text("UMAP 0.5", 44, color=ACCENT_COLOR)
            new_version = crisp_text("UMAP 0.6", 44, color=HIGHLIGHT_COLOR)
            gains = [
                ("25 s \u2192 2 s", "to lay out these 9,739 sessions"),
                ("52% \u2192 55%", "of each session's 15 nearest neighbours kept in the map"),
                ("Seeded and parallel", "reproducible runs now use every core"),
            ]
            table = VGroup()
            for number, text in gains:
                value = crisp_text(number, 30, color=HIGHLIGHT_COLOR)
                words = crisp_lines(textwrap.wrap(text, 30), 18, buff=0.04, color=DEFAULT_COLOR)
                table.add(VGroup(value, words).arrange(DOWN, aligned_edge=LEFT, buff=0.06))
            table.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            panel = VGroup(version, table).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to(RIGHT * 4.35 + DOWN * 0.3)
            new_version.move_to(version, aligned_edge=LEFT)
            cred = credit("umap-learn 0.6: compatibility_layout=False (recursive init, Adam), repulsion_strength=16")
            self.add(m.cloud)
            self.play(FadeIn(h), m.appear(m.layer_rgb(1)), FadeIn(version), FadeIn(cred))
            self.wait(0.5)
            self.play(glide(m.cloud, narrow(maps["old"]), narrow(maps["umap06"]), rate_func=smooth), FadeTransform(version, new_version), run_time=4)
            self.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in table], lag_ratio=0.3), run_time=1.5)
            self.marked_next_slide()

            s_labels = maps["sentence_labels"]
            sentence_rgb = np.tile(NOISE_RGB, (len(s_labels), 1))
            for rank, c in enumerate(by_size(s_labels)):
                sentence_rgb[s_labels == c] = color_to_rgb(ManimColor(TOP_PALETTE[rank % len(TOP_PALETTE)]))
            s_xyz, c_xyz, w_xyz = wide(maps["sentence"]), wide(maps["counts"]), wide(maps["wasserstein"])
            sentence = label_set(maps["sentence_names"], s_labels, s_xyz, c_xyz)
            counts = label_set(maps["counts_names"], maps["counts_labels"], s_xyz, c_xyz)
            set_alpha(sentence[0], 1.0)
            set_alpha(counts[0], FAINT)
            how = caption("Grouped by the embedding of a one-sentence description", 24).to_edge(DOWN, buff=0.75)
            new_how = caption("Grouped by counts of calls, errors, identities, tool and OS", 24).move_to(how)
            morph_cred = credit("Same UMAP settings for every map; names: Toponymy (command-a); judge: Jev, mean of 3 runs")
            h = self.swap_headline(h, "Two maps of the same 9,739 sessions.", size=44)
            self.play(
                FadeOut(new_version), FadeOut(table), FadeOut(cred),
                glide(m.cloud, narrow(maps["umap06"]), s_xyz, rate_func=smooth), m.recolor(sentence_rgb),
                run_time=1.5,
            )
            self.play(FadeIn(sentence[0]), FadeIn(counts[0]), FadeIn(how), FadeIn(morph_cred))
            self.marked_next_slide()

            def morph(start, end, label_sets, run_time=6):
                """Points and both label sets slide from start to end; returns once they've arrived."""
                t = ValueTracker(0)
                m.cloud.add_updater(lambda mob: setattr(mob, "points", (1 - t.get_value()) * start + t.get_value() * end))
                for group, at_start, at_end in label_sets:
                    for label, p0, p1 in zip(group, at_start, at_end):
                        label.add_updater(lambda mob, p0=p0, p1=p1: mob.move_to((1 - t.get_value()) * p0 + t.get_value() * p1))
                self.play(t.animate(run_time=run_time, rate_func=smooth).set_value(1))
                m.cloud.clear_updaters()
                for group, *_ in label_sets:
                    for label in group:
                        label.clear_updaters()

            def gold(pairs):
                facts = VGroup()
                for number, text in pairs:
                    value = crisp_text(number, 30, color=HIGHLIGHT_COLOR)
                    words = crisp_lines(textwrap.wrap(text, 24), 18, buff=0.04, color=DEFAULT_COLOR)
                    facts.add(VGroup(value, words).arrange(DOWN, aligned_edge=LEFT, buff=0.06))
                return facts.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(RIGHT * 5.15 + DOWN * 0.3)

            def drop(labels):
                # opacity animations on a label's parts leave wrapper groups in the scene, so remove parts and wrappers too
                parts = {id(p) for label in labels for p in label}
                wrappers = [mob for mob in self.mobjects if isinstance(mob, Group) and any(id(s) in parts for s in mob.submobjects)]
                self.remove(*wrappers, labels, *labels, *[p for label in labels for p in label])

            def swap_names(fading, rising, *extra):
                self.play(*extra, *[alpha_to(label, 0.0) for label in fading], *[alpha_to(label, 1.0) for label in rising], run_time=1.2)
                drop(fading)

            self.play(FadeOut(how, run_time=0.6))
            morph(s_xyz, c_xyz, (sentence, counts))
            swap_names(sentence[0], counts[0], FadeIn(new_how))
            facts = gold((
                ("60% vs 60%", "of sessions Jev places in the right broad topic, sentence map vs counts map"),
                ("31%", "of session pairs share no facts at all: exact counts can't tell related calls apart from unrelated ones"),
            ))
            self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in facts], lag_ratio=0.3), run_time=1.2)
            self.marked_next_slide()

            # counts -> Wasserstein: the counts labels are rebuilt for this leg, at the same places
            counts_on = label_set(maps["counts_names"], maps["counts_labels"], c_xyz, w_xyz)
            wasser = label_set(maps["wasserstein_names"], maps["wasserstein_labels"], c_xyz, w_xyz)
            set_alpha(counts_on[0], 1.0)
            set_alpha(wasser[0], FAINT)
            w_how = caption("Facts compared through an embedding of the facts themselves (Wasserstein)", 24).move_to(how)
            drop(counts[0])
            self.add(counts_on[0])
            h = self.swap_headline(h, "Exact counts can't relate similar calls. Wasserstein can.", size=40)
            self.play(FadeOut(facts), FadeOut(sentence[0]), FadeOut(new_how), FadeIn(wasser[0]))
            morph(c_xyz, w_xyz, (counts_on, wasser))
            swap_names(counts_on[0], wasser[0], FadeIn(w_how))
            facts = gold((
                ("0.32 \u2192 0.61", "how well the map keeps the distances between groups"),
                ("31 \u2192 24", "separate islands in the map (10+ sessions each)"),
            ))
            self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in facts], lag_ratio=0.3), run_time=1.2)
            self.marked_next_slide()

            # sentence -> Wasserstein directly
            sentence_on = label_set(maps["sentence_names"], s_labels, s_xyz, w_xyz)
            wasser_on = label_set(maps["wasserstein_names"], maps["wasserstein_labels"], s_xyz, w_xyz)
            set_alpha(sentence_on[0], 1.0)
            set_alpha(wasser_on[0], FAINT)
            h = self.swap_headline(h, "So skip the counts: sentence map against Wasserstein.", size=40)
            self.play(
                FadeOut(facts), FadeOut(w_how), FadeOut(counts_on[0]), FadeOut(wasser[0]),
                glide(m.cloud, w_xyz, s_xyz, rate_func=smooth), run_time=1.5,
            )
            self.play(FadeIn(sentence_on[0]), FadeIn(wasser_on[0]), FadeIn(how))
            self.marked_next_slide()

            self.play(FadeOut(how, run_time=0.6))
            morph(s_xyz, w_xyz, (sentence_on, wasser_on))
            swap_names(sentence_on[0], wasser_on[0], FadeIn(w_how))
            facts = gold((
                ("55% \u2192 72%", "of sessions Jev files under the right broad topic when it must pick one (or none)"),
                ("59 \u2192 24", "separate islands in the map (10+ sessions each)"),
                ("60% vs 59%", "judged topic by topic, placement is a tie"),
            ))
            self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in facts], lag_ratio=0.3), run_time=1.5)
            self.next_beat()

        hp = corpus("honeypot")
        hp_arrays = np.load(DATA / "honeypot_toponymy.npz")
        hp_metrics = json.loads((DATA / "honeypot_metrics.json").read_text())
        hp_top = hp.n_layers - 1
        biggest = hp.top_topics()[0]
        bots = [i for i in hp.members(*biggest) if hp_arrays["kind"][i] == "big bot (100+)" and hp_arrays["raw"][i] != hp_arrays["excerpt"][i]]
        example = next((i for i in hp.node(*biggest)["exemplar_indices"] if i in set(bots)), bots[0])
        q1, q3 = np.percentile(hp.coords, [25, 75], axis=0)
        # a far-off island of unclustered one-offs would shrink the map, so drop points far outside the bulk
        hp_keep = np.flatnonzero(np.all(np.abs(hp.coords - (q1 + q3) / 2) <= 3 * (q3 - q1), axis=1))

        def command_card(text, colour):
            wrapped = textwrap.wrap(str(text), 42, break_on_hyphens=False)[:4]
            lines = VGroup(*[mono(line, 15) for line in wrapped]).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
            frame = RoundedRectangle(corner_radius=0.12, width=5.4, height=lines.height + 0.35, color=colour, stroke_width=2).set_fill(WHITE, 1)
            return VGroup(frame, lines.move_to(frame))

        h = headline("Same recipe, different logs: SSH honeypots.", 42)
        m = RealMap(data=hp, width=7.2, height=5.1, center=LEFT * 3.0 + DOWN * 0.45, point_px=3.0, indices=hp_keep, fit="subset", pct=0)
        raw_card = command_card(hp_arrays["raw"][example], REPEL_COLOR)
        blank_card = command_card(hp_arrays["excerpt"][example], ACCENT_COLOR)
        raw_tag = caption("One bot session, as typed", 22)
        blank_tag = caption("The randomness blanked out", 22)
        right = VGroup(raw_tag, raw_card, blank_tag, blank_card).arrange(DOWN, buff=0.22).move_to(RIGHT * 3.65 + DOWN * 0.35)
        blank_tag.shift(DOWN * 0.25)
        blank_card.shift(DOWN * 0.25)
        step = Arrow(raw_card.get_bottom(), blank_tag.get_top(), buff=0.08, color=ACCENT_COLOR, stroke_width=4)
        cred = credit("CyberLab honeynet (Sedlar et al., CC BY 4.0) via LogPrécis")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(m.grey_rgb()), FadeIn(raw_tag), FadeIn(raw_card), FadeIn(cred))
        self.play(GrowArrow(step), FadeIn(blank_tag), FadeIn(blank_card, shift=DOWN * 0.2))
        hp_names = m.labels(hp.top_topics(), size=15, wrap=20)
        self.play(m.recolor(m.layer_rgb(hp_top)), LaggedStart(*[FadeIn(n, shift=UP * 0.15) for n in hp_names], lag_ratio=0.12), run_time=1.5)
        self.next_beat()

        h = headline("Does it hold up?", 46)
        m = RealMap(data=hp, width=7.2, height=5.1, center=LEFT * 3.0 + DOWN * 0.45, point_px=3.0, indices=hp_keep, fit="subset", pct=0)
        blanking = hp_metrics["blanking"]
        purity = [p["share"] for p in hp_metrics["top_layer_tactic_purity"]]
        rows = [
            (f"{hp_metrics['fingerprint_agreement@10']:.2f}", f"of neighbours share a LogPrécis tactic sequence (chance {hp_metrics['fingerprint_chance']:.2f})"),
            (f"{min(purity):.0%}–{max(purity):.0%}", "of each broad topic is a single tactic set"),
            (f"{blanking['raw']['unclustered']:.0%} → {blanking['blanked']['unclustered']:.0%}", "of sessions left unclustered, before\u00a0→\u00a0after blanking; tactic agreement unchanged"),
        ]
        table = VGroup()
        for number, text in rows:
            value = crisp_text(number, 30, color=HIGHLIGHT_COLOR)
            words = crisp_lines(textwrap.wrap(text, 34), 18, buff=0.04, color=DEFAULT_COLOR)
            table.add(VGroup(value, words).arrange(DOWN, aligned_edge=LEFT, buff=0.06))
        table.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        path_rgb, paths = overlay_rgb(m, DATA / "honeypot_tactic_path.npz")
        branch = lambda prefix: [c for n, c in zip(paths["names"], paths["colours"]) if n.startswith(prefix)]
        legend = VGroup(
            caption("Colour: LogPrécis tactic path", 19),
            swatch_row(branch("Discovery \u2192 Persistence"), "Discovery \u2192 Persistence \u2192 \u2026"),
            swatch_row(branch("Discovery \u2192 Defense Evasion"), "Discovery \u2192 Defense Evasion \u2192 \u2026"),
            caption("darker: shorter path", 15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        VGroup(legend, table).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(RIGHT * 3.75 + DOWN * 0.45)
        cred = credit("Checks: LogPrécis tactic predictions (Boffa et al.)")
        self.add(m.cloud)
        self.play(FadeIn(h), m.appear(path_rgb), FadeIn(legend), FadeIn(cred))
        self.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in table], lag_ratio=0.25), run_time=2)
        self.next_beat()

        h = headline("That turned out to be hard.", 46)
        reasons = [
            ("The objects are not prose.", "There is no text to quote as evidence."),
            ("The evidence is different.", "Statistics and attributes, not exemplar sentences."),
            ("The pipeline was too tangled to extend.", "Every new kind of evidence meant touching everything."),
        ]
        rows_group = VGroup()
        for number, (title, sub) in enumerate(reasons, 1):
            frame = RoundedRectangle(corner_radius=0.15, width=11.6, height=1.25, color=DEFAULT_COLOR, stroke_width=3)
            badge = crisp_text(str(number), 34, color=HIGHLIGHT_COLOR).move_to(frame.get_left() + RIGHT * 0.6)
            text = VGroup(crisp_text(title, 30), caption(sub, 22)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            text.next_to(badge, RIGHT, buff=0.45)
            rows_group.add(VGroup(frame, badge, text))
        rows_group.arrange(DOWN, buff=0.25).shift(DOWN * 0.3)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(r) for r in rows_group], lag_ratio=0.3))
        self.next_beat()

        h = headline("The old design was tangled.", 44)
        diagram = picture(IMG_OLD_ARCHITECTURE, 11.5, max_height=3.9).shift(DOWN * 0.55)
        stamp = crisp_text("STAMP", 40, font=SC_FONT, color=HIGHLIGHT_COLOR).move_to(UP * 1.9)
        why = caption("New kinds of data were too hard to add.", 26).next_to(diagram, DOWN, buff=0.3)
        cred = credit("Diagram: Agust\u00edn Pab\u00f3n")
        self.play(FadeIn(h), FadeIn(stamp), FadeIn(diagram), FadeIn(why), FadeIn(cred))
        self.next_beat()

        h = headline("So we stepped back, and asked what it needs.", 42)
        needs = VGroup(
            requirement("Many kinds of object", "text, repositories, logs, and more"),
            requirement("New analyses without a rewrite", "new evidence should be a small addition"),
            requirement("Every step inspectable", "results you can look at, reuse and trust"),
            requirement("Room for what comes next", "updates, temporal data, partial fits", color=HIGHLIGHT_COLOR),
        ).arrange_in_grid(rows=2, cols=2, buff=0.35).shift(DOWN * 0.3)
        self.play(FadeIn(h), LaggedStart(*[FadeIn(n) for n in needs], lag_ratio=0.25))
        self.section_out(SECTIONS[2])


# ===========================================================================
# 4. The architecture
# ===========================================================================
class Architecture(ReviewSlide):
    def construct(self):
        self.section_in(SECTIONS[2])

        h = headline("The idea: annotate the tree.", 44)
        tree, parents, leaves = small_tree(center=LEFT * 4.0 + DOWN * 0.1, width=5.0)
        card = annotation_card(
            "node (1, 1)",
            [
                ("cluster_objects", "412 objects", "computed"),
                ("cluster_centroid", "a vector", "computed"),
                ("exemplars", "4 objects", "computed"),
                ("keyphrases", "16 phrases", "computed"),
                ("name", "Peacekeeping Missions", "computed"),
                ("summary", "not computed yet", "empty"),
                ("port_entropy", "failed", "failed"),
            ],
        ).move_to(RIGHT * 3.2 + DOWN * 0.2)
        tag_tree = caption("a cluster tree", 22).next_to(tree, DOWN, buff=0.4)
        self.play(FadeIn(h), FadeIn(tree), FadeIn(tag_tree))
        self.play(parents[1].animate.set_color(HIGHLIGHT_COLOR).scale(1.4), FadeIn(card[0]), FadeIn(card[1]))
        self.play(LaggedStart(*[FadeIn(r) for r in card[2]], lag_ratio=0.2))
        self.next_beat()

        if self.keep("internals"):
            h = headline("A store of named annotations.", 44)
            names = ["cluster_objects", "cluster_centroid", "exemplars", "keyphrases", "name", "summary", "port_entropy"]
            colours = {"computed": GREEN, "empty": EMPTY, "failed": RED}
            # nine nodes: three parents, each drawn above its own column, between its two leaf columns
            families = 3
            xs, kinds = [], []
            for f in range(families):
                for k, kind in enumerate(("leaf", "parent", "leaf")):
                    xs.append(-2.3 + f * 1.95 + k * 0.55)
                    kinds.append(kind)
            leaf_y, parent_y, top_row, step = 1.4, 2.0, 0.8, 0.5
            nodes = VGroup()
            for x, kind in zip(xs, kinds):
                nodes.add(Dot([x, parent_y if kind == "parent" else leaf_y, 0], radius=0.15 if kind == "parent" else 0.12, color=DEFAULT_COLOR if kind == "parent" else ACCENT_COLOR))
            edges = VGroup(
                *[Line(nodes[3 * f + 1].get_center(), nodes[3 * f + side].get_center(), color=ACCENT_COLOR, stroke_width=2) for f in range(families) for side in (0, 2)]
            )
            tree = VGroup(edges, nodes)

            def state(row, col):
                if names[row] == "summary":
                    return "empty"  # not requested yet
                if names[row] == "port_entropy" and col == 3:
                    return "failed"
                return "computed"

            labels, cells = VGroup(), {}
            for r, name in enumerate(names):
                y = top_row - r * step
                labels.add(mono(name, 18).move_to([0, y, 0]).align_to([-6.6, 0, 0], LEFT))
                for c, x in enumerate(xs):
                    cell = Square(side_length=0.4, color=EMPTY, stroke_width=2).set_fill(EMPTY, 1).move_to([x, y, 0])
                    cell.target_colour = colours[state(r, c)]
                    cells[(r, c)] = cell
            grid = VGroup(*cells.values())
            guides = VGroup(*[DashedLine(nodes[c].get_bottom(), [x, top_row + 0.25, 0], color=ACCENT_COLOR, stroke_width=1.5, dash_length=0.06) for c, x in enumerate(xs)])
            legend = VGroup(
                *[
                    VGroup(Square(side_length=0.26, stroke_width=0).set_fill(colours[k], 1), caption(text, 18)).arrange(RIGHT, buff=0.15)
                    for k, text in (("computed", "computed"), ("empty", "not computed yet"), ("failed", "failed"))
                ]
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([5.3, -0.2, 0])
            order = caption("runs bottom-up: leaves first, then their parents", 22).move_to(DOWN * 2.85)
            line = caption("Every result is a named annotation: inspectable, reusable, partial.", 24).move_to(DOWN * 2.85)

            def fill(cols):
                return LaggedStart(
                    *[cells[(r, c)].animate.set_fill(cells[(r, c)].target_colour, 1).set_stroke(cells[(r, c)].target_colour) for c in cols for r in range(len(names))],
                    lag_ratio=0.03,
                    run_time=2.0,
                )

            leaves = [c for c, k in enumerate(kinds) if k == "leaf"]
            parents = [c for c, k in enumerate(kinds) if k == "parent"]
            self.play(FadeIn(h), FadeIn(tree), FadeIn(guides), FadeIn(labels), FadeIn(grid), FadeIn(legend))
            self.play(*[nodes[c].animate.set_color(HIGHLIGHT_COLOR).scale(1.3) for c in leaves], FadeIn(order))
            self.play(fill(leaves))
            self.play(*[nodes[c].animate.set_color(ACCENT_COLOR).scale(1 / 1.3) for c in leaves], *[nodes[c].animate.set_color(HIGHLIGHT_COLOR).scale(1.3) for c in parents])
            self.play(fill(parents))
            self.play(*[nodes[c].animate.set_color(DEFAULT_COLOR).scale(1 / 1.3) for c in parents], FadeTransform(order, line))
            self.next_beat()

            h = headline("An annotator declares what it reads and writes.", 40)
            core = box("Annotator", 3.6, 1.8, color=DEFAULT_COLOR, size=34)
            reads = VGroup(*[box(s, 3.6, 0.7, color=ACCENT_COLOR, size=20, font=MONO_FONT) for s in ("cluster_objects", "cluster_object_vectors")]).arrange(DOWN, buff=0.3)
            reads.next_to(core, LEFT, buff=1.4)
            writes = box("exemplars", 3.2, 0.7, color=GREEN, size=20, font=MONO_FONT).next_to(core, RIGHT, buff=1.4)
            arrows_in = VGroup(*[flow_arrow(r.get_right(), core.get_left() + UP * dy) for r, dy in zip(reads, (0.3, -0.3))])
            arrow_out = flow_arrow(core.get_right(), writes.get_left())
            in_label = caption("inputs", 22).next_to(reads, UP, buff=0.25)
            out_label = caption("outputs", 22).next_to(writes, UP, buff=0.25)
            call = mono("annotate(unit, **inputs)", 22, HIGHLIGHT_COLOR).next_to(core, DOWN, buff=0.45)
            line = caption("No base class: any object with these attributes works.", 26).move_to(DOWN * 2.7)
            group = VGroup(core, reads, writes, arrows_in, arrow_out, in_label, out_label, call).shift(UP * 0.4)
            self.play(FadeIn(h), FadeIn(core))
            self.play(FadeIn(reads), FadeIn(in_label), FadeIn(arrows_in))
            self.play(FadeIn(writes), FadeIn(out_label), FadeIn(arrow_out), FadeIn(call))
            self.play(FadeIn(line))
            self.next_beat()

            h = headline("What an annotator can read.", 44)
            panels = VGroup()
            specs = [
                ("node", ["one cluster's", "own values"]),
                ("descendants", ["everything below,", "bottom-up: names", "built up the hierarchy"]),
                ("multinode", ["a group at once:", "telling similar", "siblings apart"]),
            ]
            highlights = []
            for i, (title, lines) in enumerate(specs):
                x = -4.7 + i * 4.7
                tree_i, parents_i, leaves_i = small_tree(center=[x, 0.9, 0], width=3.3, gap=1.1, radius=0.14)
                if title == "node":
                    marked = [leaves_i[1]]
                elif title == "descendants":
                    marked = [parents_i[1], leaves_i[2], leaves_i[3]]
                else:
                    marked = [leaves_i[2], leaves_i[3]]
                name = mono(title, 28, DEFAULT_COLOR).move_to([x, -0.9, 0])
                text = crisp_lines(lines, 22, aligned_edge=ORIGIN, color=ACCENT_COLOR).next_to(name, DOWN, buff=0.25)
                panels.add(VGroup(tree_i, name, text))
                highlights.append(marked)
            self.play(FadeIn(h), LaggedStart(*[FadeIn(p) for p in panels], lag_ratio=0.25))
            self.play(
                *[m.animate.set_color(HIGHLIGHT_COLOR).scale(1.5) for marked in highlights for m in marked],
                run_time=1.2,
            )
            self.next_beat()

        h = headline("New evidence is a new class.", 44)
        code = code_block(
            '''
class PortEntropyAnnotator:
    inputs = ("cluster_objects",)
    outputs = ("port_entropy",)
    algorithm_type = "node-node"

    def annotate(self, node, *, cluster_objects):
        ports = [flow.dst_port for flow in cluster_objects]
        return {"port_entropy": entropy(ports)}


Toponymy(..., annotators=[exemplars, PortEntropyAnnotator()])
''',
            font_size=20,
        ).shift(DOWN * 0.5)
        cred = credit("Illustrative cyber annotator")
        self.play(FadeIn(h), FadeIn(code), FadeIn(cred))
        self.next_beat()

        if self.keep("executor"):
            h = headline("The Executor runs annotators over the tree.", 40)
            gather = box("Gather the inputs\nfor each unit", 3.4, 1.3, size=24)
            annotate = box("annotate(unit)", 3.4, 1.3, size=24, font=MONO_FONT)
            write = box("Write the outputs\nto the store", 3.4, 1.3, size=24, color=GREEN)
            row = VGroup(gather, annotate, write).arrange(RIGHT, buff=0.9).move_to(UP * 0.9)
            links = VGroup(flow_arrow(gather.get_right(), annotate.get_left()), flow_arrow(annotate.get_right(), write.get_left()))
            fail = box("Record the failure\nand carry on", 3.4, 1.3, size=24, color=RED).next_to(annotate, DOWN, buff=0.7)
            to_fail = flow_arrow(annotate.get_bottom(), fail.get_top(), color=RED)
            order_tree, _, _ = small_tree(center=RIGHT * 4.6 + DOWN * 1.5, width=2.0, gap=0.8, radius=0.1)
            up = Arrow(order_tree.get_bottom() + DOWN * 0.05, order_tree.get_top() + UP * 0.1, buff=0, color=HIGHLIGHT_COLOR, stroke_width=4).next_to(order_tree, LEFT, buff=0.3)
            order = caption("runs bottom-up, layer by layer", 22).next_to(order_tree, DOWN, buff=0.3)
            executor = cutout(IMG_EXECUTOR, 1.8, max_height=2.8).move_to(LEFT * 5.9 + DOWN * 1.7)
            cred = credit("Xiaohei by Ian, via InkExplain (github.com/agustinpabon/InkExplain)")
            self.play(FadeIn(h), FadeIn(row), FadeIn(links), FadeIn(executor), FadeIn(cred))
            self.play(FadeIn(fail), GrowArrow(to_fail))
            self.play(FadeIn(order_tree), FadeIn(up), FadeIn(order))
            self.next_beat()

            h = headline("Dependencies form a graph.", 44)
            spec = {
                "cluster_objects": (-5.2, 0.35, ACCENT_COLOR, False),
                "exemplars": (-2.0, 1.7, DEFAULT_COLOR, False),
                "keyphrases": (-2.0, 0.35, DEFAULT_COLOR, False),
                "port_entropy": (-2.0, -1.0, HIGHLIGHT_COLOR, False),
                "name": (3.0, 0.9, DEFAULT_COLOR, False),
                "summary": (3.0, -0.5, DEFAULT_COLOR, False),
            }
            nodes = {
                name: box(name, 2.9 if len(name) > 10 else 2.2, 0.7, color=color, size=18, font=MONO_FONT, dashed=dashed).move_to([x, y, 0])
                for name, (x, y, color, dashed) in spec.items()
            }
            edges = [
                ("cluster_objects", "exemplars"),
                ("cluster_objects", "keyphrases"),
                ("cluster_objects", "port_entropy"),
                ("exemplars", "name"),
                ("keyphrases", "name"),
                ("port_entropy", "name"),
                ("exemplars", "summary"),
                ("keyphrases", "summary"),
                ("port_entropy", "summary"),
            ]
            arrows = VGroup(*[flow_arrow(nodes[a].get_right(), nodes[b].get_left()) for a, b in edges])
            first = caption("Declared inputs and outputs make the dependency graph explicit.", 24).move_to(DOWN * 2.3)
            second = caption("Today they run in list order; the graph allows smarter scheduling.", 22).move_to(DOWN * 2.85)
            legend = caption("gold: example cyber annotator (illustrative)", 18, color=HIGHLIGHT_COLOR).to_corner(DR, buff=0.4).shift(LEFT * 0.7 + UP * 0.1)
            self.play(FadeIn(h), LaggedStart(*[FadeIn(n) for n in nodes.values()], lag_ratio=0.1))
            self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.1), FadeIn(legend))
            self.play(FadeIn(first), FadeIn(second))
            self.next_beat()

        h = headline("Putting it together.", 46)
        diagram = cutout(IMG_NEW_ARCHITECTURE, 9.0, max_height=5.4).shift(DOWN * 0.65)
        cred = credit("Drawn with InkExplain (github.com/agustinpabon/InkExplain), A. Pabón; Xiaohei by Ian")
        self.play(FadeIn(h), FadeIn(diagram), FadeIn(cred))
        self.close_beat("why", "where")

        if self.keep("why"):
            h = headline("Why these choices matter.", 46)
            pairs = [
                ("Plain classes, no base class", "new evidence is one new class"),
                ("Named annotations on the tree", "every step is inspectable and reusable"),
                ("Declared inputs and outputs", "an explicit dependency graph"),
                ("Per-node results and failures", "partial results, selective reruns"),
            ]
            rows_group = VGroup()
            for left, right in pairs:
                a = box(left, 5.2, 0.9, size=24)
                b = box(right, 5.6, 0.9, size=24, color=HIGHLIGHT_COLOR, fill=HIGHLIGHT_COLOR)
                pair = VGroup(a, b).arrange(RIGHT, buff=1.0)
                pair.add(flow_arrow(a.get_right(), b.get_left()))
                rows_group.add(pair)
            rows_group.arrange(DOWN, buff=0.3).shift(DOWN * 0.3)
            self.play(FadeIn(h), LaggedStart(*[FadeIn(r) for r in rows_group], lag_ratio=0.3))
            self.next_beat()

            h = headline("This is what makes the next steps possible.", 42)
            left_tree, lp, ll = small_tree(center=LEFT * 4.8 + UP * 0.6, width=3.4, gap=1.0)
            right_tree, rp, rl = small_tree(center=RIGHT * 4.8 + UP * 0.6, width=3.4, gap=1.0)
            t1 = caption("time 1", 24).next_to(left_tree, DOWN, buff=0.4)
            t2 = caption("time 2", 24).next_to(right_tree, DOWN, buff=0.4)
            between = flow_arrow(left_tree.get_right() + RIGHT * 0.2, right_tree.get_left() + LEFT * 0.2)
            recompute = caption("recompute only what changed", 22).next_to(between, UP, buff=0.1)
            ideas = VGroup(*[box(s, 3.6, 0.8, size=24, color=HIGHLIGHT_COLOR) for s in ("partial fits", "incremental names", "temporal updates")]).arrange(RIGHT, buff=0.4).move_to(DOWN * 2.1)
            tag = status_tag("Design direction")
            self.play(FadeIn(h), FadeIn(left_tree), FadeIn(right_tree), FadeIn(t1), FadeIn(t2), FadeIn(tag))
            self.play(
                *[m.animate.set_color(HIGHLIGHT_COLOR).scale(1.5) for m in (rp[1], rl[2], rl[3])],
                GrowArrow(between),
                FadeIn(recompute),
            )
            self.play(LaggedStart(*[FadeIn(i) for i in ideas], lag_ratio=0.25))
            self.next_beat()

        if self.keep("where"):
            h = headline("Where this stands.", 46)
            columns = []
            for title, items, color in [
                ("In place", ["annotation store", "the Executor", "exemplar annotators"], GREEN),
                ("In progress", ["keyphrase annotators", "subtopic annotators", "naming and summaries"], HIGHLIGHT_COLOR),
                ("Next", ["partial fits", "incremental updates", "temporal data"], ACCENT_COLOR),
            ]:
                frame = RoundedRectangle(corner_radius=0.2, width=3.9, height=3.6, color=color, stroke_width=4)
                head = crisp_text(title, 34, color=color).move_to(frame.get_top() + DOWN * 0.6)
                body = crisp_lines(items, 24, buff=0.25, aligned_edge=LEFT).next_to(head, DOWN, buff=0.45)
                body.set_x(frame.get_x())
                columns.append(VGroup(frame, head, body))
            status = VGroup(*columns).arrange(RIGHT, buff=0.4).shift(DOWN * 0.3)
            self.play(FadeIn(h), LaggedStart(*[FadeIn(c) for c in status], lag_ratio=0.3))
        self.section_out(SECTIONS[3])


# ===========================================================================
# 5. Beyond the map
# ===========================================================================
class Beyond(ReviewSlide):
    NEXT_SECTION = 7  # the divider this scene ends on; the SANAR talk goes straight to search (4)

    def annotator_search(self):
        """Segue to evaluation: annotators are small enough for an agent to write, so the question becomes which ones help."""
        h = headline("Annotators are cheap to write. Even for an agent.", 40)
        candidates = VGroup(
            *[box(name, 3.9, 0.55, size=18, color=ACCENT_COLOR, font=MONO_FONT, dashed=True)
              for name in ("summary_from_subtopics", "attack_stage_counts", "name_from_rare_terms", "port_entropy", "explain_vs_siblings")]
        ).arrange(DOWN, buff=0.14).move_to(LEFT * 4.6 + DOWN * 0.15)
        written = caption("candidate annotators,\nwritten by agents", 20).next_to(candidates, UP, buff=0.25)
        tree, parents, leaves = small_tree(center=DOWN * 0.15, width=2.8, gap=1.0, radius=0.12)
        runs = caption("Toponymy runs each one\non the same tree", 20).next_to(tree, UP, buff=0.4)
        judge = box("Which ones made\nthe names better?", 3.6, 1.5, size=24, color=HIGHLIGHT_COLOR, fill=HIGHLIGHT_COLOR).move_to(RIGHT * 4.6 + DOWN * 0.15)
        links = VGroup(flow_arrow(candidates.get_right(), tree.get_left() + LEFT * 0.15), flow_arrow(tree.get_right() + RIGHT * 0.15, judge.get_left()))
        line = crisp_lines(
            ["Small, isolated pieces make naming searchable, by people or a swarm of agents.", "But only if we can tell which ones help."],
            24,
            aligned_edge=ORIGIN,
            color=ACCENT_COLOR,
        ).move_to(DOWN * 2.7)
        self.play(FadeIn(h), FadeIn(written), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in candidates], lag_ratio=0.15))
        self.play(GrowArrow(links[0]), FadeIn(tree), FadeIn(runs))
        self.play(GrowArrow(links[1]), FadeIn(judge))
        self.play(FadeIn(line), FadeIn(credit("Annotator names are illustrative")))

    def construct(self):
        self.section_in(SECTIONS[3])
        data = corpus()
        key = next(k for k in data.nodes if "billboard" in data.nodes[k]["name"].lower())
        node = data.node(*key)
        note = credit("A real topic: Toponymy on 20 Newsgroups, with Cohere command-a")
        self.persistent = (note,)

        h = headline("Names are only the start.", 44)
        name = crisp_text(data.name(*key), 54)
        if name.width > 12:
            name.scale_to_fit_width(12)
        self.play(FadeIn(h), FadeIn(name), FadeIn(note))
        self.marked_next_slide()

        h = self.swap_headline(h, "A summary adds context.")
        self.play(name.animate.scale(0.6).move_to(UP * 1.75))
        first = node["summary"].split(". ")[0].rstrip(".") + "."
        summary = crisp_lines(textwrap.wrap(first, 62), 26, aligned_edge=ORIGIN).next_to(name, DOWN, buff=0.45)
        self.play(FadeIn(summary))
        self.marked_next_slide()

        h = self.swap_headline(h, "An explanation adds detail.")
        sentences = node["explanation"].split(". ")
        detail = ". ".join(sentences[1:3]).rstrip(".") + "."
        explanation = crisp_lines(textwrap.wrap(detail, 60), 20, aligned_edge=ORIGIN, color=ACCENT_COLOR).next_to(summary, DOWN, buff=0.6)
        rule = SurroundingRectangle(explanation, buff=0.3, corner_radius=0.15, color=ACCENT_COLOR)
        self.play(FadeIn(explanation), Create(rule))
        self.next_beat()

        h = headline("Each one is just another annotation.", 44)

        def clip(text, n=30):
            return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "\u2026"

        card = annotation_card(
            f"node {key}",
            [
                ("name", clip(data.name(*key)), "computed"),
                ("summary", clip(node["summary"]), "computed"),
                ("explanation", clip(node["explanation"]), "computed"),
                ("keyphrases", clip(", ".join(node["keyphrases"][:3])), "computed"),
                ("exemplars", f"{len(node['exemplar_indices'])} posts", "computed"),
                ("size", f"{node['size']} posts", "computed"),
                ("your_statistic", "any annotation you add", "empty"),
            ],
        ).move_to(DOWN * 0.3)
        self.play(FadeIn(h), FadeIn(card[0]), FadeIn(card[1]))
        self.play(LaggedStart(*[FadeIn(r) for r in card[2]], lag_ratio=0.2))
        self.persistent = ()
        self.next_beat()

        h = headline("A tree with text on every node.", 44)
        query_string = "cheap launches to the Moon"
        hit_names = {data.nodes[(r["layer"], r["cluster"])]["name"].lower() for r in data.queries["topic_queries"][query_string][:4]}
        query = RoundedRectangle(width=5.6, height=0.7, corner_radius=0.35, color=DEFAULT_COLOR, stroke_width=3).move_to([-3.2, 1.95, 0])
        query_text = caption(query_string, 24).move_to(query)
        root = Dot([-6.2, -0.4, 0], radius=0.12, color=DEFAULT_COLOR)

        def find(word):
            return next(k for k in data.nodes if k[0] == 2 and word in data.nodes[k]["name"].lower())

        broad_keys = [find("hockey"), find("space"), find("encryption")]
        broad = VGroup()
        for k, y in zip(broad_keys, (0.85, -0.4, -1.65)):
            broad.add(box(textwrap.fill(data.name(*k), 28), 3.9, 1.0, size=17, color=DEFAULT_COLOR).move_to([-3.0, y, 0]))
        space = broad[1]
        for k in (0, 2):
            broad[k].add(crisp_text("\u25b8", 18, color=ACCENT_COLOR).move_to(broad[k].get_right() + LEFT * 0.3))
        space_node = data.node(*broad_keys[1])
        child_keys = [tuple(c) for c in space_node["children"] if data.nodes[tuple(c)]["name"].lower() != space_node["name"].lower()][:5]
        leaves = VGroup(
            *[
                box(textwrap.fill(data.name(*k), 46), 6.2, 0.78, size=16, color=BROAD_COLORS[1]).move_to([3.4, -0.4 + (2 - i) * 0.95, 0])
                for i, k in enumerate(child_keys)
            ]
        )
        edges = VGroup(*[Line(root.get_center(), n.get_left(), color=ACCENT_COLOR, stroke_width=2) for n in broad])
        leaf_edges = [Line(space.get_right(), leaf.get_left(), color=ACCENT_COLOR, stroke_width=2) for leaf in leaves]
        edges.add(*leaf_edges)
        hits = [i for i, k in enumerate(child_keys) if data.nodes[k]["name"].lower() in hit_names]
        say = caption("A query can land on a broad topic and span its subtopics.", 24).move_to(DOWN * 3.2 + RIGHT * 1.3)
        cred = credit("20 Newsgroups topic tree; real topic search")
        self.play(FadeIn(h), FadeIn(query), FadeIn(query_text), FadeIn(root), FadeIn(edges), FadeIn(broad), FadeIn(leaves), FadeIn(cred))
        self.play(
            space[0].animate.set_stroke(HIGHLIGHT_COLOR, 6).set_fill(HIGHLIGHT_COLOR, 0.25),
            *[leaves[i][0].animate.set_stroke(HIGHLIGHT_COLOR, 6).set_fill(HIGHLIGHT_COLOR, 0.25) for i in hits],
            *[leaf_edges[i].animate.set_color(HIGHLIGHT_COLOR).set_stroke(width=5) for i in hits],
        )
        self.play(FadeIn(say))
        self.next_beat()

        h = headline("Sometimes the hierarchy is the product.", 44)
        rows = VGroup()
        depths = []
        for k in data.top_topics()[:3]:
            colour = ManimColor(rgb_to_hex(RealMap(data=data, indices=[0]).topic_rgb(*k)))
            rows.add(VGroup(crisp_text("\u25b8", 24, color=colour), crisp_text(f"{data.name(*k)}  ({data.nodes[k]['size']:,} posts)", 26)).arrange(RIGHT, buff=0.2))
            depths.append(0)
            kids = sorted((tuple(c) for c in data.nodes[k]["children"]), key=lambda c: -data.nodes[c]["size"])[:2]
            for c in kids:
                rows.add(VGroup(crisp_text("\u25b8", 20, color=ACCENT_COLOR), crisp_text(data.name(*c), 22, color=ACCENT_COLOR)).arrange(RIGHT, buff=0.15))
                depths.append(1)
        index = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        for row, depth in zip(index, depths):
            row.shift(RIGHT * 0.55 * depth)
        index.move_to(LEFT * 2.6 + DOWN * 0.2)
        docs = VGroup(*[page_icon(color=ACCENT_COLOR) for _ in range(9)]).arrange_in_grid(rows=3, cols=3, buff=0.3).move_to(RIGHT * 5.0 + DOWN * 0.2)
        arrow = flow_arrow(index.get_right() + RIGHT * 0.3, docs.get_left() + LEFT * 0.3)
        line = caption("A browsable index of the whole collection.", 24).move_to(DOWN * 3.0)
        self.play(FadeIn(h), FadeIn(index))
        self.play(GrowArrow(arrow), LaggedStart(*[FadeIn(d, scale=0.8) for d in docs], lag_ratio=0.08))
        self.play(FadeIn(line), FadeIn(credit("20 Newsgroups topics from Toponymy")))
        if self.extra("annotator_search"):
            self.next_beat()
            self.annotator_search()
        self.section_out(SECTIONS[self.NEXT_SECTION])

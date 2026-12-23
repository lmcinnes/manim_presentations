"""Shareable interactive DataMapPlots of the deck's CloudTrail and honeypot topics.

Each map has the topic tree, search, rich tooltips and a colour-by menu. The colour-by fields are
context for the viewer only; none of them went into the embeddings, clustering or naming:
  CloudTrail  furthest flaws.cloud stage a session shows evidence of (derived from the raw logs),
              start time, client tool, share of calls failing, number of calls
  honeypot    LogPrecis MITRE tactic predictions (set and sequence), bot or one-off, date, sensor, copies

Run from prep/:  .venv/bin/python datamaps.py [cloudtrail|honeypot ...]
Writes out/fits/{name}_topics_map.html (libraries from CDNs) and *_offline.html (all embedded).
No model calls. The offline build needs a DataMapPlot cache that matches the installed version;
refresh it with datamapplot.offline_mode_caching.cache_js_files(), cache_css_files() and cache_fonts().
"""

from paths import FITS
import json
import sys
from pathlib import Path

import datamapplot
import glasbey
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import rgb2hex, to_rgb

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
CACHE = HERE / "cache"
OUT = FITS
UNLABELLED = "Unlabelled"
OTHER = "Other"
GREY = "#c8c8c8"

# flaws.cloud stage evidence; identities per summitroute.com/blog/2020/10/09/public_dataset_of_cloudtrail_logs_from_flaws_cloud/
LEVEL6 = "Level 6 keys (user Level6)"
LEVEL5 = "Level 5 stolen instance role (role flaws)"
LEVEL4 = "Level 4 public snapshot copied out"
LEVEL3 = "Level 3 leaked keys (user backup)"
PROBES = "S3 probes from other AWS accounts"
OWNER = "Account owner and their tools"
SERVICES = "AWS services"
OWNER_TOOLS = ("SecurityMonkey", "SecurityMokey", "SummitRouteAudit", "Cloudsploit", "user piper", "config-role", "AWSServiceRoleFor")
STAGE_COLOURS = {
    LEVEL3: "#4e79a7",
    LEVEL4: "#76b7b2",
    LEVEL5: "#f28e2b",
    LEVEL6: "#e15759",
    PROBES: "#b07aa1",
    OWNER: "#59a14f",
    SERVICES: "#bab0ac",
    OTHER: "#e0e0e0",
}


def layer_names(nodes, labels):
    """Topic names per point, finest layer first (as DataMapPlot expects)."""
    names = {(n["layer"], n["cluster"]): n["name"][:1].upper() + n["name"][1:] for n in nodes}
    return [np.array([names.get((layer, c), UNLABELLED) if c >= 0 else UNLABELLED for c in labels[layer]], dtype=object) for layer in range(len(labels))]


def top(values, n=9):
    """Keep the n commonest categories; the rest become Other."""
    values = pd.Series(values).astype(str)
    keep = values.value_counts().index[:n]
    return values.where(values.isin(keep), OTHER).to_numpy()


def categorical(values, field, description):
    order = [v for v in pd.Series(values).value_counts().index if v != OTHER]
    palette = [rgb2hex(c) for c in colormaps["tab10"].colors]
    mapping = {v: palette[i % len(palette)] for i, v in enumerate(order)} | {OTHER: GREY}
    return values, {"field": field, "description": description, "kind": "categorical", "color_mapping": mapping}


def tactic_tree_colours(sequences, persistence_paths=6):
    """LogPrecis tactic sequences coloured by branch: shades of one hue per branch, darker for shallower paths."""

    def shorten(steps):
        # a repeated Discovery > Execution tail reads better as a count
        head, tail = list(steps), 0
        while len(head) > 3 and head[-2:] == ["Discovery", "Execution"]:
            head, tail = head[:-2], tail + 1
        text = " \u2192 ".join(head)
        return text + f" \u2192 (Discovery \u2192 Execution)\u00d7{tail}" if tail > 1 else text + " \u2192 Discovery \u2192 Execution" * tail

    steps = pd.Series(sequences).str.split(">")
    branch = steps.map(lambda s: " \u2192 ".join(s[:2]))
    full = steps.map(shorten)
    depth = dict(zip(full, steps.map(len)))
    persistence = list(full[branch == "Discovery \u2192 Persistence"].value_counts().index[:persistence_paths])
    evasion = list(full[branch == "Discovery \u2192 Defense Evasion"].value_counts().index)
    other_persistence = "Discovery \u2192 Persistence \u2192 other paths"
    discovery_execution, execution_first = "Discovery \u2192 Execution \u2192 \u2026", "Execution first \u2192 \u2026"

    def label(first, branch, path):
        if path == "Discovery" or path in evasion:
            return path
        if branch == "Discovery \u2192 Persistence":
            return path if path in persistence else other_persistence
        if branch == "Discovery \u2192 Execution":
            return discovery_execution
        return execution_first if first == "Execution" else OTHER

    labels = np.array([label(s[0], b, p) for s, b, p in zip(steps, branch, full)], dtype=object)
    # glasbey picks four distinct branch hues; each branch is then an even lightness ramp in its hue
    persistence_hue, evasion_hue, execution_colour, execution_first_colour = glasbey.create_block_palette(
        [1, 1, 1, 1], lightness_bounds=(35, 60), chroma_bounds=(50, 80)
    )
    by_depth = lambda paths: sorted(paths, key=lambda p: (depth.get(p, 99), p))
    persistence_paths = by_depth(persistence) + [other_persistence]
    mapping = {"Discovery": "#3b3b3b"}
    mapping |= dict(zip(persistence_paths, lightness_ramp(persistence_hue, len(persistence_paths))))
    mapping |= dict(zip(by_depth(evasion), lightness_ramp(evasion_hue, len(evasion))))
    mapping |= {discovery_execution: execution_colour, execution_first: execution_first_colour, OTHER: GREY}
    return labels, mapping


def lightness_ramp(colour, n, lightness=(25, 85), hue_turn=50):
    """n shades around one hue, dark to light: even steps in perceived lightness (CIECAM02 J), turning the hue as it lightens."""
    from colorspacious import cspace_convert

    j, c, h = cspace_convert(to_rgb(colour), "sRGB1", "JCh")
    steps = np.linspace(0, 1, n)
    shades = [cspace_convert([lightness[0] + t * (lightness[1] - lightness[0]), min(c, 60), h - hue_turn / 2 + t * hue_turn], "JCh", "sRGB1") for t in steps]
    return [rgb2hex(np.clip(s, 0, 1)) for s in shades]


def session_events():
    """CloudTrail events with the deck's session ids (same grouping and filter as cyber_sessions.py)."""
    path = CACHE / "flaws" / "events_sessioned.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from cyber_sessions import MIN_EVENTS, sessionize

    events = pd.read_parquet(CACHE / "flaws" / "events_v2.parquet")
    extra = pd.read_parquet(CACHE / "flaws" / "events_extra.parquet")
    events["bucket"], events["role"] = extra["bucket"].to_numpy(), extra["role"].to_numpy()
    events = sessionize(events)
    sizes = events.groupby("session").size()
    events = events[events["session"].isin(sizes.index[sizes >= MIN_EVENTS])]
    events.to_parquet(path)
    return events


def flaws_stage(identities, actions):
    """The furthest flaws.cloud stage a session shows evidence of, or who else it was."""
    if "IAMUser user Level6" in identities:
        return LEVEL6
    if "AssumedRole role flaws" in identities:
        return LEVEL5
    # logged in the flaws account when another account makes a volume from its public snapshot
    if "SharedSnapshotVolumeCreated" in actions:
        return LEVEL4
    if "IAMUser user backup" in identities:
        return LEVEL3
    if "Root root" in identities or any(t in i for i in identities for t in OWNER_TOOLS):
        return OWNER
    if any(i.startswith("AWSAccount") for i in identities):
        return PROBES
    if all(i.startswith("AWSService") for i in identities):
        return SERVICES
    return OTHER


def cloudtrail():
    arrays = np.load(DATA / "cyber_toponymy.npz")
    nodes = json.loads((DATA / "cyber_topics.json").read_text())["nodes"]
    sessions = pd.read_parquet(CACHE / "flaws" / "sessions.parquet")
    assert (sessions["text"].to_numpy() == arrays["excerpt"]).all(), "sessions.parquet is not in the deck's order"
    events = session_events()
    identities = (events["identity_type"] + " " + events["identity"]).str.strip().groupby(events["session"], sort=True).agg(lambda v: sorted(set(v)))
    actions = events.groupby("session", sort=True)["action"].agg(set)
    assert len(identities) == len(sessions)
    stage = np.array([flaws_stage(set(i), a) for i, a in zip(identities, actions)])
    start = pd.to_datetime(sessions["start"], utc=True).dt.tz_localize(None).to_numpy()

    extra = pd.DataFrame(
        {
            "who": arrays["who"],
            "agent": arrays["agent"],
            "top_call": arrays["top_call"],
            "calls": arrays["n_events"],
            "errors": [f"{e:.0%}" for e in arrays["error_share"]],
            "identities": [", ".join(i) for i in identities],
            "stage": stage,
            "start": sessions["start"].str[:16],
            "description": arrays["excerpt"],
        }
    )
    template = (
        "<div style='max-width:440px'><b>{who}</b> &middot; {agent} &middot; {start}<br>"
        "<span style='font-size:90%'>{calls} calls, {errors} errors; most common: {top_call}<br>"
        "identities: {identities}<br>flaws.cloud stage: {stage}</span>"
        "<hr style='margin:4px 0'>{hover_text}</div>"
    )
    overlays = [
        (stage, {"field": "stage", "description": "flaws.cloud stage (derived; not used in the analysis)", "kind": "categorical", "color_mapping": STAGE_COLOURS}),
        (start, {"field": "start", "description": "Session start", "kind": "datetime", "cmap": "viridis"}),
        categorical(top(arrays["agent"]), "tool", "Client tool"),
        (arrays["error_share"], {"field": "failing", "description": "Share of calls failing", "kind": "continuous", "cmap": "magma"}),
        (np.log10(arrays["n_events"]), {"field": "calls", "description": "API calls (log10)", "kind": "continuous", "cmap": "cividis"}),
    ]
    build(
        "cloudtrail",
        arrays["coords"],
        layer_names(nodes, arrays["labels"]),
        arrays["excerpt"],
        template,
        extra,
        overlays,
        "flaws.cloud CloudTrail sessions",
        f"{len(arrays['coords']):,} sessions, named by Toponymy (Cohere command-a) at {len(arrays['labels'])} levels",
    )


def honeypot():
    arrays = np.load(DATA / "honeypot_toponymy.npz")
    nodes = json.loads((DATA / "honeypot_topics.json").read_text())["nodes"]
    sessions = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    assert (sessions["tactics"].to_numpy() == arrays["tactics"]).all(), "honeypot_sessions.parquet is not in the deck's order"
    date = pd.to_datetime(sessions["first_timestamp"], utc=True).dt.tz_localize(None).to_numpy()
    extra = pd.DataFrame(
        {
            "kind": arrays["kind"],
            "copies": arrays["copies"],
            "tactics": arrays["tactics"],
            "sequence": sessions["fingerprint"].str.replace(">", " \u2192 "),
            "date": sessions["date"].astype(str),
            "sensor": sessions["sensor"],
            "commands": arrays["excerpt"],
        }
    )
    template = (
        "<div style='max-width:460px'><b>{kind}</b> &middot; seen {copies} times &middot; {date} &middot; {sensor}<br>"
        "<span style='font-size:90%'>LogPr\u00e9cis tactics: {sequence}</span>"
        "<hr style='margin:4px 0'><span style='font-family:monospace;font-size:85%'>{hover_text}</span></div>"
    )
    kind_colours = {"big bot (100+)": "#e15759", "small bot (2-99)": "#f28e2b", "one-off": "#4e79a7"}
    paths, path_colours = tactic_tree_colours(sessions["fingerprint"])
    overlays = [
        (paths, {"field": "path", "description": "MITRE tactic path (LogPr\u00e9cis; not used in the analysis)", "kind": "categorical", "color_mapping": path_colours}),
        categorical(top(arrays["tactics"]), "tactics", "MITRE tactic set (LogPr\u00e9cis)"),
        (arrays["kind"], {"field": "kind", "description": "Bot or one-off (script recurrence)", "kind": "categorical", "color_mapping": kind_colours}),
        (date, {"field": "date", "description": "Session date", "kind": "datetime", "cmap": "viridis"}),
        categorical(top(sessions["sensor"]), "sensor", "Honeypot sensor"),
        (np.log10(arrays["copies"]), {"field": "copies", "description": "Copies of the script (log10)", "kind": "continuous", "cmap": "cividis"}),
    ]
    build(
        "honeypot",
        arrays["coords"],
        layer_names(nodes, arrays["labels"]),
        arrays["excerpt"],
        template,
        extra,
        overlays,
        "SSH honeypot sessions (CyberLab honeynet)",
        f"{len(arrays['coords']):,} sessions, random names, addresses and numbers blanked; named by Toponymy (Cohere command-a)",
    )


def build(name, coords, layers, hover, template, extra, overlays, title, sub_title):
    for offline in (False, True):
        plot = datamapplot.create_interactive_plot(
            coords,
            *layers,
            hover_text=[str(h) for h in hover],
            hover_text_html_template=template,
            extra_point_data=extra.copy(),  # DataMapPlot adds columns to the table it is given
            enable_search=True,
            search_field=extra.columns[-1],
            enable_topic_tree=True,
            colormap_rawdata=[values for values, _ in overlays],
            colormap_metadata=[meta for _, meta in overlays],
            cluster_layer_colormaps=True,
            noise_label=UNLABELLED,
            title=title,
            sub_title=sub_title,
            font_family="Roboto",
            inline_data=True,
            offline_mode=offline,
        )
        out = OUT / f"{name}_topics_map{'_offline' if offline else ''}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        plot.save(str(out))
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["cloudtrail", "honeypot"]:
        {"cloudtrail": cloudtrail, "honeypot": honeypot}[name]()

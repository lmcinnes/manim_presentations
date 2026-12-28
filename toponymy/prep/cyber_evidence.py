"""Evidence about flaws.cloud sessions that the session sentences (and so the embedding) never saw.

From the raw CloudTrail records: credential type, cross-account and service-invoked calls, the
buckets, roles and snapshots touched, how snapshots were searched, instance launches, error
messages, exact user agents, pacing, start hour, and which topics the same address visited
before and after. Used by stats_prompt_test.py.
"""

import glob
import gzip
import json
import re

import numpy as np
import pandas as pd

from cyber_sessions import CACHE, RAW


def _snapshot_scope(p):
    if (p.get("snapshotSet") or {}).get("items"):
        return "named snapshot ids"
    filters = [i.get("name") for i in (p.get("filterSet") or {}).get("items", [])]
    if "volume-id" in filters:
        return "by volume id"
    if "owner-id" in filters:
        return "owner-id filter"
    owners = [i.get("owner") for i in (p.get("ownersSet") or {}).get("items", [])]
    if owners:
        o = str(owners[0])
        return "own snapshots (owner self)" if o == "self" else "one account's snapshots" if o.isdigit() else "a user id as owner"
    if (p.get("restorableBySet") or {}).get("items"):
        return "restorable-by filter"
    return "unfiltered (every public snapshot)"


def _message(text):
    text = re.sub(r"Encoded authorization failure message:.*", "Encoded authorization failure message", text)
    text = re.sub(r"\b[a-z]+-[0-9a-f]{6,}\b", "<id>", text)
    text = re.sub(r"\d+", "#", text)
    return text[:80]


def _arn_name(arn, recipient):
    parts = str(arn).split(":")
    if len(parts) < 6:
        return ""
    where = "own account" if parts[4] == recipient else "other account"
    return f"{parts[-1]} ({where})"


def load_extras():
    """One row per raw record, in the same order as cyber_sessions.load_events."""
    path = CACHE / "events_extra.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for f in sorted(glob.glob(str(RAW / "*.json.gz"))):
        for rec in json.load(gzip.open(f))["Records"]:
            ui = rec.get("userIdentity") or {}
            p = rec.get("requestParameters")
            p = p if isinstance(p, dict) else {}
            key = ui.get("accessKeyId") or ""
            recipient = rec.get("recipientAccountId") or ""
            name = rec.get("eventName", "")
            rows.append(
                (
                    rec.get("eventTime", ""),
                    name,
                    "long-term access key" if key.startswith("AKIA") else "temporary credentials" if key.startswith("ASIA") else "no access key",
                    key,
                    bool(ui.get("accountId")) and ui.get("accountId") != recipient,
                    ui.get("invokedBy") or "",
                    _message(rec.get("errorMessage") or ""),
                    str(p.get("bucketName") or ""),
                    _arn_name(p["roleArn"], recipient) if p.get("roleArn") else "",
                    _arn_name(p["policyArn"], recipient) if p.get("policyArn") else "",
                    _snapshot_scope(p) if name == "DescribeSnapshots" else "",
                    str(p.get("instanceType") or ""),
                    name == "RunInstances" and "userData" in p,
                )
            )
    cols = ["time", "action", "key_type", "key_id", "cross_account", "invoked_by", "message", "bucket", "role", "policy", "snapshot_scope", "instance_type", "user_data"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_parquet(path)
    return df


def attach_extras(events_raw):
    """Add the extra columns to the events frame, before it is sessionised (same row order)."""
    extra = load_extras()
    assert len(extra) == len(events_raw)
    assert (extra["action"].to_numpy() == events_raw["action"].to_numpy()).all(), "raw record order differs"
    return pd.concat([events_raw, extra.drop(columns=["time", "action"])], axis=1)


def _mode(series):
    s = series[series != ""]
    return s.value_counts().index[0] if len(s) else ""


def _agent_version(ua):
    """Tool and platform at minor-version level, e.g. 'aws-cli/1.16 Python/3.6 Linux kali'."""
    products = [f"{name}/{major}.{minor}" for name, major, minor in re.findall(r"([A-Za-z][\w\-\.]*)/(\d+)\.(\d+)", str(ua))[:2]]
    platform = next((p for p in ("Linux", "Darwin", "Windows") if p in str(ua)), "")
    extra = " kali" if "kali" in str(ua).lower() else ""
    return " ".join(products + [platform]).strip() + extra or str(ua)[:40]


def session_features(events, n_sessions):
    """One row per fitted session (index = row)."""
    ev = events.sort_values(["row", "time"])
    g = ev.groupby("row", sort=True)
    gaps = g["time"].diff().dt.total_seconds()
    gap = pd.DataFrame({"row": ev["row"], "gap": gaps}).dropna().groupby("row")["gap"]
    distinct = lambda col: g[col].agg(lambda s: sorted(set(s) - {""}))
    launches = ev[ev["action"] == "RunInstances"].groupby("row")["user_data"].mean()
    first = g.head(1).set_index("row")
    feats = pd.DataFrame(
        {
            "first_call": first["action"] + " (" + first["service"] + ")",
            "ip": first["ip"],
            "ua": first["ua"],
            "start": first["time"],
            "key_type": g["key_type"].agg(_mode),
            "key_id": g["key_id"].agg(_mode),
            "cross_account": g["cross_account"].any(),
            "invoked_by": g["invoked_by"].agg(_mode),
            "message": g["message"].agg(_mode),
            "buckets": distinct("bucket"),
            "roles": distinct("role"),
            "policies": distinct("policy"),
            "instance_types": distinct("instance_type"),
            "snapshot_scope": g["snapshot_scope"].agg(_mode),
            "gap_median": gap.median(),
            "gap_cv": gap.std() / gap.mean().replace(0, np.nan),
        }
    )
    feats["user_data"] = launches
    feats["launches"] = feats.index.isin(launches.index)
    feats["hour"] = feats["start"].dt.hour
    feats["day"] = feats["start"].dt.date
    feats["agent_version"] = feats["ua"].map(_agent_version)
    assert len(feats) == n_sessions
    return feats


def neighbours_in_time(feats, labels):
    """For each layer, the topic of the same address's previous and next session (-2 if none)."""
    order = feats.sort_values(["ip", "start"]).index.to_numpy()
    ip = feats.loc[order, "ip"].to_numpy()
    same_prev = np.r_[False, ip[1:] == ip[:-1]]
    same_next = np.r_[ip[1:] == ip[:-1], False]
    out = {}
    for layer in range(labels.shape[0]):
        lab = labels[layer][order]
        prev = np.where(same_prev, np.r_[-2, lab[:-1]], -2)
        nxt = np.where(same_next, np.r_[lab[1:], -2], -2)
        p, n = np.full(len(feats), -2), np.full(len(feats), -2)
        p[order], n[order] = prev, nxt
        out[layer] = (p, n)
    return out


def _pct(x):
    return f"{100 * x:.0f}%" if x >= 0.01 else "<1%" if x > 0 else "0%"


def _shares(values, n):
    return {k: v / n for k, v in pd.Series(values).value_counts().items()}


def _top(own, parent, k, min_share=0.03, width=60):
    keys = [key for key, v in sorted(own.items(), key=lambda kv: -kv[1]) if v >= min_share][:k]
    return "; ".join(f"{str(key)[:width]} {_pct(own[key])} (parent {_pct(parent.get(key, 0))})" for key in keys) or "none"


def evidence_profile(feats, rows, layer, timeline, names):
    f = feats.loc[rows]
    n = len(f)
    prev, nxt = timeline[layer]
    topic_name = lambda c, none: none if c == -2 else "unclustered" if c == -1 else names.get((layer, int(c)), str(c))
    per_ip_days = f.groupby("ip")["day"].nunique()
    per_key_ips = f[f["key_id"] != ""].groupby("key_id")["ip"].nunique()
    searches = f[f["snapshot_scope"] != ""]
    launches = f[f["launches"]]
    return {
        "n": n,
        "opening": _shares(f["first_call"], n),
        "long_term": float((f["key_type"] == "long-term access key").mean()),
        "temporary": float((f["key_type"] == "temporary credentials").mean()),
        "cross": float(f["cross_account"].mean()),
        "invoked": float((f["invoked_by"] != "").mean()),
        "buckets": _shares(f["buckets"].explode().dropna(), n),
        "roles": _shares(f["roles"].explode().dropna(), n),
        "policies": _shares(f["policies"].explode().dropna(), n),
        "search_share": len(searches) / n,
        "scope": _shares(searches["snapshot_scope"], max(len(searches), 1)),
        "launch_share": len(launches) / n,
        "user_data": float(launches["user_data"].mean()) if len(launches) else 0.0,
        "itypes": _shares(launches["instance_types"].explode().dropna(), max(len(launches), 1)),
        "messages": _shares(f.loc[f["message"] != "", "message"], n),
        "ips": int(f["ip"].nunique()),
        "top_ip": float(f["ip"].value_counts(normalize=True).iloc[0]),
        "returning": float((per_ip_days > 1).mean()),
        "keys": int(f.loc[f["key_id"] != "", "key_id"].nunique()),
        "ips_per_key": float(per_key_ips.median()) if len(per_key_ips) else 0.0,
        "agents": _shares(f["agent_version"], n),
        "gap": float(f["gap_median"].median()),
        "regular": float((f["gap_cv"] < 0.5).mean()),
        "hours": _shares(f["hour"].map(lambda h: f"{h:02d}h UTC"), n),
        "before": _shares([topic_name(c, "no earlier session from that address") for c in prev[rows]], n),
        "after": _shares([topic_name(c, "no later session from that address") for c in nxt[rows]], n),
    }


def evidence_block(own, parent):
    lines = [
        "Further evidence from the raw logs, not shown in the session descriptions:",
        f"- opening call of the session, share of sessions: {_top(own['opening'], parent['opening'], 3)}",
        f"- credentials: long-term access keys {_pct(own['long_term'])} of sessions (parent {_pct(parent['long_term'])}); temporary {_pct(own['temporary'])} (parent {_pct(parent['temporary'])}); cross-account {_pct(own['cross'])} (parent {_pct(parent['cross'])}); invoked by an AWS service {_pct(own['invoked'])} (parent {_pct(parent['invoked'])})",
        f"- buckets named, share of sessions: {_top(own['buckets'], parent['buckets'], 3)}",
        f"- roles assumed or read, share of sessions: {_top(own['roles'], parent['roles'], 3)}",
        f"- IAM policies read, share of sessions: {_top(own['policies'], parent['policies'], 3)}",
        f"- snapshot searches: {_pct(own['search_share'])} of sessions (parent {_pct(parent['search_share'])}); how they searched: {_top(own['scope'], parent['scope'], 3)}",
        f"- instance launches: {_pct(own['launch_share'])} of sessions (parent {_pct(parent['launch_share'])}); with user-data scripts {_pct(own['user_data'])}; instance types: {_top(own['itypes'], parent['itypes'], 3)}",
        f"- most common error messages, share of sessions: {_top(own['messages'], parent['messages'], 2, width=80)}",
        f"- actors: {own['ips']:,} source addresses; the busiest has {_pct(own['top_ip'])} of sessions (parent {_pct(parent['top_ip'])}); {_pct(own['returning'])} of addresses return on another day (parent {_pct(parent['returning'])}); {own['keys']:,} access keys, each used from a median of {own['ips_per_key']:.0f} addresses (parent {parent['ips_per_key']:.0f})",
        f"- user agents by tool version, share of sessions: {_top(own['agents'], parent['agents'], 3)}",
        f"- pacing: median {own['gap']:.0f} s between calls (parent {parent['gap']:.0f} s); regular, script-like pacing in {_pct(own['regular'])} of sessions (parent {_pct(parent['regular'])})",
        f"- start hour, share of sessions: {_top(own['hours'], parent['hours'], 3)}",
        f"- same address's previous session was in: {_top(own['before'], parent['before'], 3)}",
        f"- same address's next session was in: {_top(own['after'], parent['after'], 3)}",
    ]
    return "\n".join(lines)


def render_session(row, sentence):
    """The session sentence plus the extra evidence, as an analyst with the raw logs would see it."""
    bits = [f"first call {row['first_call']}", row["key_type"]]
    if row["cross_account"]:
        bits.append("cross-account")
    if row["invoked_by"]:
        bits.append(f"invoked by {row['invoked_by']}")
    if row["buckets"]:
        bits.append("buckets " + ", ".join(row["buckets"][:3]))
    if row["roles"]:
        bits.append("roles " + ", ".join(row["roles"][:2]))
    if row["policies"]:
        bits.append("policies " + ", ".join(row["policies"][:2]))
    if row["snapshot_scope"]:
        bits.append(f"snapshot search: {row['snapshot_scope']}")
    if row["launches"]:
        types = ", ".join(row["instance_types"][:3]) or "unknown"
        bits.append(f"launches {types}, user data {'yes' if row['user_data'] > 0 else 'no'}")
    if row["message"]:
        bits.append(f'error message "{row["message"]}"')
    if pd.notna(row["gap_median"]):
        pace = "regular" if row["gap_cv"] < 0.5 else "irregular"
        bits.append(f"median {row['gap_median']:.0f} s between calls ({pace})")
    bits.append(f"started {row['hour']:02d}h UTC")
    bits.append(f'user agent "{str(row["ua"])[:60]}"')
    return f"{sentence} Raw-log detail: " + "; ".join(bits) + "."

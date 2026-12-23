"""Pick a few real CloudTrail events for the slides (anonymized public data; no IPs or keys shown)."""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
events = pd.read_parquet(HERE / "cache" / "flaws" / "events_v2.parquet", columns=["time", "service", "action", "error", "identity", "agent", "region"])
wanted = [
    ("s3", "GetBucketAcl", "AccessDenied"),
    ("ec2", "DescribeSnapshots", ""),
    ("iam", "GetPolicyVersion", ""),
    ("ec2", "RunInstances", "Client.RequestLimitExceeded"),
    ("sts", "GetCallerIdentity", ""),
    ("iam", "ListUsers", "AccessDenied"),
]
rows = []
for service, action, error in wanted:
    hit = events[(events["service"] == service) & (events["action"] == action) & (events["error"] == error)]
    if len(hit):
        r = hit.sample(1, random_state=0).iloc[0]
        rows.append({"time": r["time"].strftime("%Y-%m-%d %H:%M"), "service": service, "action": action, "error": error or "ok", "identity": r["identity"] or "", "agent": r["agent"]})
rows.sort(key=lambda r: r["time"])
out = {"events": rows, "n_events": int(len(events)), "first": str(events["time"].min().date()), "last": str(events["time"].max().date())}
(HERE.parent / "common_resources" / "data" / "cyber_examples.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

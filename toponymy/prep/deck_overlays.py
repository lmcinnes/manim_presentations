"""Export the colour-by overlays for the deck: flaws.cloud stage per CloudTrail session, LogPrecis tactic path per honeypot session.

Run from prep/:  .venv/bin/python deck_overlays.py
Writes ../common_resources/data/cyber_stage.npz and ../common_resources/data/honeypot_tactic_path.npz (labels per session in the deck's order,
plus legend names and colours in legend order). Uses the same rules and colours as datamaps.py.
"""

from paths import FITS
import numpy as np
import pandas as pd

from datamaps import CACHE, DATA, OTHER, STAGE_COLOURS, flaws_stage, session_events, tactic_tree_colours

SHORT = {  # slide legend wording
    "Level 3 leaked keys (user backup)": "Level 3 leaked keys",
    "Level 4 public snapshot copied out": "Level 4 snapshot copied out",
    "Level 5 stolen instance role (role flaws)": "Level 5 stolen instance role",
    "Level 6 keys (user Level6)": "Level 6 keys",
    "S3 probes from other AWS accounts": "S3 probes from other accounts",
    "Account owner and their tools": "Account owner and their tools",
    "AWS services": "AWS services",
    OTHER: OTHER,
}


def main():
    arrays = np.load(DATA / "cyber_toponymy.npz")
    sessions = pd.read_parquet(CACHE / "flaws" / "sessions.parquet")
    assert (sessions["text"].to_numpy() == arrays["excerpt"]).all()
    events = session_events()
    identities = (events["identity_type"] + " " + events["identity"]).str.strip().groupby(events["session"], sort=True).agg(set)
    actions = events.groupby("session", sort=True)["action"].agg(set)
    stage = np.array([SHORT[flaws_stage(i, a)] for i, a in zip(identities, actions)])
    names = [SHORT[k] for k in STAGE_COLOURS]
    np.savez_compressed(DATA / "cyber_stage.npz", labels=stage, names=names, colours=list(STAGE_COLOURS.values()))
    print(pd.Series(stage).value_counts().to_string(), "\n")

    hp = np.load(DATA / "honeypot_toponymy.npz")
    hp_sessions = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    assert (hp_sessions["tactics"].to_numpy() == hp["tactics"]).all()
    paths, colours = tactic_tree_colours(hp_sessions["fingerprint"])
    np.savez_compressed(DATA / "honeypot_tactic_path.npz", labels=paths.astype(str), names=list(colours), colours=list(colours.values()))
    print(pd.Series(paths).value_counts().to_string())


if __name__ == "__main__":
    main()

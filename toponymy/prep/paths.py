"""Where the prep scripts keep their intermediate files (none of these are committed).

FITS      the CloudTrail and honeypot fits (session tables, vectors, maps, topics) from cloudtrail_fit.py,
          honeypot_fit.py and the later map experiments; many scripts read them
CACHE     downloads and other intermediate files
CYBERLAB  the CyberLab honeypot download (cyberlab_data.csv, LogPrécis predictions) and the SentencePiece model
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
FITS = HERE / "out" / "fits"
CYBERLAB = CACHE / "cyberlab"

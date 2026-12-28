"""Readable river names from USGS station names such as 'SANTA CRUZ C NR SANTA YNEZ CA'."""

from __future__ import annotations

import re

WORDS = {
    "R": "River", "RV": "River", "RIV": "River", "C": "Creek", "CR": "Creek", "CK": "Creek", "CRK": "Creek",
    "BR": "Branch", "BK": "Brook", "FK": "Fork", "NR": "near", "N": "North", "S": "South", "E": "East",
    "W": "West", "NF": "North Fork", "SF": "South Fork", "MF": "Middle Fork", "EF": "East Fork",
    "WF": "West Fork", "M": "Middle", "LTL": "Little", "L": "Little", "BYU": "Bayou", "AB": "above", "ABV": "above",
    "BL": "below", "BLW": "below", "ST": "St.", "MT": "Mount", "FT": "Fort", "SPGS": "Springs",
    "CTY": "City", "HWY": "Highway", "RD": "Road", "MTN": "Mountain", "JCT": "Junction", "CN": "Canyon",
    "CYN": "Canyon", "DIV": "Diversion", "RES": "Reservoir", "LK": "Lake", "PK": "Park", "NO": "No.",
}
JOINERS = ("near", "at", "above", "below", "in")
FIXES = ((r"\bN F\b", "NF"), (r"\bS F\b", "SF"), (r"\bDMF\b", "Double Mountain Fork"), (r"(?<= [RC]) A (?=[A-Z])", " AT "),
         (r"\bBRIDGE NR\b", "Bridge, near"), (r"\bD ALENE\b", "d'Alene"), (r"\bUND\b", "und"))
STATES = {
    "Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO", "Connecticut": "CT",
    "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}


def split_name(raw: str, state: str) -> tuple[str, str]:
    """('Santa Cruz Creek', 'near Santa Ynez, California')."""
    text = re.sub(r"\s+", " ", raw.replace(",", " , ").strip().rstrip(".")).strip()
    for wrong, right in FIXES:
        text = re.sub(wrong, right, text)
    endings = [re.escape(state), STATES.get(state, "??"), r"[A-Z][a-z]{2,3}\.?", r"FLA\.?", r"[A-Z]\.[A-Z]\."]
    text = re.sub(rf"\s*,\s*({'|'.join(endings)})\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(rf"\s+{STATES.get(state, '??')}$", "", text)
    text = text.replace(" , ", ", ").rstrip(" ,.")
    words = []
    for word in text.split(" "):
        bare = word.strip(".,").upper()
        tail = "," if word.endswith(",") else ""
        if bare in WORDS and (word.isupper() or word.rstrip(".,") != word or len(bare) <= 3):
            words.append(WORDS[bare] + tail)
        elif bare.lower() in (*JOINERS, "of", "the", "and"):
            words.append(bare.lower() + tail)
        elif word.isupper() and len(bare) > 1 and bare != "SH":
            words.append(re.sub(r"\bMc([a-z])", lambda m: "Mc" + m[1].upper(), word.capitalize()))
        else:
            words.append(word)
    for i, word in enumerate(words):
        if i and word in JOINERS:
            return " ".join(words[:i]).rstrip(","), " ".join(words[i:]) + f", {state}"
    return " ".join(words), state

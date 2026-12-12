"""Data loading and joining for the UFC fight predictor.

This module is deliberately plain: read the two CSVs, normalize a few of the
string-encoded biometric columns into numbers, and join each fighter's bio
onto both sides of every fight. It does NOT engineer matchup features or do
anything model-specific yet — that happens in the feature pipeline.

Filenames reflect what's actually in data/ (not the names in the build plan):
    - ufc_gold_dataset_final.csv  : one row per fight
    - ufc_fighters_final.csv      : one row per fighter profile
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve data/ relative to the repo root, regardless of the caller's cwd.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

# Environment overrides exist so a CANDIDATE dataset can be put through the full
# gate -- leakage, history, parity, evaluate -- before anything is adopted. Until
# these existed, validating a refreshed CSV meant editing this file first, which
# is exactly backwards: the edit is the adoption. Unset, behaviour is unchanged.
#
#   FIGHT_PREDICTOR_FIGHTS_CSV=data/ufc_gold_dataset_refreshed.csv \
#   FIGHT_PREDICTOR_FIGHTERS_CSV=data/ufc_fighters_refreshed.csv \
#       python scripts/test_leakage.py
FIGHTS_CSV = Path(os.environ.get("FIGHT_PREDICTOR_FIGHTS_CSV",
                                 DATA_DIR / "ufc_gold_dataset_final.csv"))
FIGHTERS_CSV = Path(os.environ.get("FIGHT_PREDICTOR_FIGHTERS_CSV",
                                   DATA_DIR / "ufc_fighters_final.csv"))


# ---------------------------------------------------------------------------
# String -> number parsers for the fighter bio columns
# ---------------------------------------------------------------------------
def parse_height_to_inches(value: object) -> float:
    """Convert a height like `5' 11"` to inches (71.0). Blank -> NaN."""
    if not isinstance(value, str) or not value.strip():
        return np.nan
    m = re.match(r"""\s*(\d+)'\s*(\d+(?:\.\d+)?)"?""", value)
    if not m:
        return np.nan
    feet, inches = int(m.group(1)), float(m.group(2))
    return feet * 12 + inches


def parse_reach_to_inches(value: object) -> float:
    """Convert a reach like `66.0"` to inches (66.0). Blank -> NaN."""
    if not isinstance(value, str) or not value.strip():
        return np.nan
    m = re.match(r"\s*(\d+(?:\.\d+)?)", value)
    return float(m.group(1)) if m else np.nan


def parse_weight_to_lbs(value: object) -> float:
    """Convert a weight like `155 lbs.` to pounds (155.0). Blank -> NaN."""
    if not isinstance(value, str) or not value.strip():
        return np.nan
    m = re.match(r"\s*(\d+(?:\.\d+)?)", value)
    return float(m.group(1)) if m else np.nan


def parse_percent(value: object) -> float:
    """Convert a percentage string like `38%` to a fraction (0.38). Blank -> NaN."""
    if not isinstance(value, str) or not value.strip():
        return np.nan
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*%", value)
    return float(m.group(1)) / 100.0 if m else np.nan


# Hand-verified aliases: scraped spelling -> the canonical spelling (the row
# that carries the fighter's bios). Each entry was checked by division, fight
# dates and, where available, DOB before being added.
#
# Applied when the CSVs are LOADED, not by rewriting them: data/ is gitignored,
# so a fix to the files would not survive a re-download, and every reader of
# the fight table goes through load_fights.
#
# WHY NOT A RULE. The obvious rule -- strip Jr./Sr./III -- is unsafe: 13 base
# names in the bios are shared by two rows, and some of those are RELATIVES, not
# spellings. "Jessie Rosas" and "Jesse Rosas Jr." are brothers who have both
# fought in the UFC, so a suffix-stripping rule would merge two people into one
# record. That is a worse error than the split it fixes, and it would be
# invisible afterwards. So this stays an explicit, auditable list.
#
# The 2026-12 entries were found after the Wikipedia and ESPN refreshes wrote
# blank-bio stub rows for fighters already in the data under another spelling.
# Each stub took a slice of a career with it: rolling features and Elo for
# those bouts started from nothing.
NAME_ALIASES = {
    "Michael Aswell": "Michael Aswell Jr.",
    "Abdul-Rakhman Yakhyaev": "Abdul Rakhman Yakhyaev",
    "Aori Qileng": "Aoriqileng",
    # Two "Bruno Silva" rows; the flyweight one is picked by division weight.
    "Bruno Gustavo da Silva": "Bruno Silva",
    "Carlos Diego Ferreira": "Diego Ferreira",
    "Choi Doo-ho": "Dooho Choi",
    # Same fighter, same division, consecutive bouts -- not a relative.
    "Eric McConico Jr.": "Eric McConico",
    "Jan Błachowicz": "Jan Blachowicz",
    "Jingnan Xiong": "Xiong Jingnan",
    "Jose Miguel Delgado": "Jose Delgado",
    "José Henrique Souza": "Jose Henrique",
    "José Souza": "Jose Henrique",
    "José Mauro Delano": "Jose Delano",
    # Same fighter returning after a layoff -- not a relative.
    "Kai Kamaka III": "Kai Kamaka",
    "Ko Seok-hyeon": "Seokhyeon Ko",
    "Matthieu Letho Duclos": "Matthieu Duclos",
    "Michał Oleksiejczuk": "Michal Oleksiejczuk",
    "Nina Milošević": "Nina Nikolija Milošević",
    "Robert Ruchała": "Robert Ruchala",
    "Waldo Cortes-Acosta": "Waldo Cortes Acosta",
    "You Su-young": "SuYoung You",
}

# Name pairs checked by hand and found to be DIFFERENT fighters. The split
# detector (refresh_data.likely_splits) skips them, so a false alarm can be
# cleared without the wrong fix of aliasing two people together.
KNOWN_DIFFERENT: set[frozenset] = set()


# Career-average percentage columns stored as "38%" strings.
PERCENT_COLS = ["Str_Acc", "Str_Def", "TD_Acc", "TD_Def"]


def load_fighters(path: Path = FIGHTERS_CSV) -> pd.DataFrame:
    """Load the fighter-profile CSV and normalize biometric columns to numbers."""
    df = pd.read_csv(path)
    # An aliased name's stub row is the duplicate; its fights now carry the
    # canonical name, so keeping it would leave an empty twin to resolve to.
    df = df[~df["Fighter_Name"].isin(NAME_ALIASES)].reset_index(drop=True)
    df["Height_in"] = df["Height"].apply(parse_height_to_inches)
    df["Reach_in"] = df["Reach"].apply(parse_reach_to_inches)
    df["Weight_lbs"] = df["Weight"].apply(parse_weight_to_lbs)
    for col in PERCENT_COLS:
        df[col] = df[col].apply(parse_percent)
    df["DOB"] = pd.to_datetime(df["DOB"], errors="coerce")
    return df


def load_fights(path: Path = FIGHTS_CSV) -> pd.DataFrame:
    """Load the fight CSV, canonicalise aliased names, and parse the event date."""
    df = pd.read_csv(path)
    for col in ("Fighter_1", "Fighter_2", "Winner"):
        df[col] = df[col].replace(NAME_ALIASES)
    df["Event_Date"] = pd.to_datetime(df["Event_Date"], errors="coerce")
    return df


def join_fighter_bios(fights: pd.DataFrame, fighters: pd.DataFrame) -> pd.DataFrame:
    """Attach each fighter's bio to both sides of every fight.

    Fighter_1's bio columns get an ``F1_bio_`` prefix, Fighter_2's an ``F2_bio_``
    prefix, so they never collide with each other or with the existing F1_/F2_
    per-fight stat columns already in the fight table.
    """
    # Columns we want to carry over from the fighter profile.
    bio_cols = [
        "Fighter_Name", "Height_in", "Reach_in", "Weight_lbs", "Stance", "DOB",
        "Wins", "Losses", "Draws",
        "SLpM", "Str_Acc", "SApM", "Str_Def", "TD_Avg", "TD_Acc", "TD_Def", "Sub_Avg",
    ]
    bios = fighters[bio_cols].copy()

    merged = fights.merge(
        bios.add_prefix("F1_bio_"),
        left_on="Fighter_1", right_on="F1_bio_Fighter_Name", how="left",
    ).merge(
        bios.add_prefix("F2_bio_"),
        left_on="Fighter_2", right_on="F2_bio_Fighter_Name", how="left",
    )
    return merged


def load_joined(
    fights_path: Path = FIGHTS_CSV, fighters_path: Path = FIGHTERS_CSV
) -> pd.DataFrame:
    """Convenience: load both CSVs and return the joined fight+bios table."""
    fights = load_fights(fights_path)
    fighters = load_fighters(fighters_path)
    return join_fighter_bios(fights, fighters)

"""Injury spell detection from daily NBA injury reports.

Groups consecutive "Out" entries for the same player into discrete
injury spells with onset/end dates, body part, and injury type.
"""

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

# Maximum gap (in calendar days) between consecutive "Out" reports
# to still consider them the same injury spell
MAX_SPELL_GAP_DAYS = 5


BODY_MAP = {
    "ankle": "ankle", "knee": "knee", "hip": "hip", "foot": "foot",
    "shoulder": "shoulder", "hamstring": "hamstring", "calf": "calf",
    "wrist": "wrist", "thumb": "thumb", "groin": "groin", "quad": "quad",
    "quadriceps": "quad", "quadricep": "quad", "back": "back",
    "lowback": "back", "achilles": "achilles", "elbow": "elbow",
    "finger": "finger", "toe": "toe", "neck": "neck", "thigh": "thigh",
    "shin": "shin", "rib": "rib", "adductor": "adductor",
    "abdominal": "abdominal", "hand": "hand", "forearm": "forearm",
    "bicep": "bicep", "tricep": "tricep", "pectoral": "chest",
    "tibia": "tibia", "fibula": "fibula",
    "posteriortibialistendon": "ankle", "head": "head", "eye": "eye",
    "nose": "nose", "jaw": "jaw", "concussion": "head",
    "illness": "illness", "collarbone": "shoulder", "meniscus": "knee",
    "acl": "knee", "mcl": "knee", "plantar": "foot",
}


def extract_body_part(reason: str) -> str:
    """Extract body part from injury reason string.

    Handles three formats:
      - Post-COVID: "Injury/Illness - Left Knee; ACL Repair"
      - 2018-19 official: "Injury/Illness Left Ankle Sprain"
      - Prosportstransactions: "placed on IL with sore left knee"

    Args:
        reason: Raw reason string from injury report.

    Returns:
        Normalized body part string, or "unspecified".
    """
    if not reason or pd.isna(reason):
        return "unspecified"

    # Format 1: Post-COVID CamelCase "Injury/Illness-{Side}{BodyPart};{Condition}"
    m = re.search(r"Injury/Illness[-–](\w+?)(?:;|$)", reason)
    if m:
        raw = m.group(1)
        raw = re.sub(r"^(Left|Right|Both|Bilateral)", "", raw, flags=re.IGNORECASE)
        raw_lower = raw.lower()
        for key, val in BODY_MAP.items():
            if key in raw_lower:
                return val
        return raw_lower if raw_lower else "unspecified"

    # Format 2 & 3: keyword search in full reason text
    # Strip known prefixes to reduce false matches
    text = reason.lower()
    text = re.sub(r"^injury/illness\s*[-–]?\s*", "", text)
    text = re.sub(r"^placed on il\s*(with\s*)?", "", text)

    # Strip side prefixes from the text for matching
    text_stripped = re.sub(r"\b(left|right|both|bilateral)\b", "", text)

    for key, val in BODY_MAP.items():
        if key in text_stripped:
            return val

    return "unspecified"


def classify_injury_type(reason: str) -> str:
    """Classify injury as acute, overuse, illness, or unspecified.

    Handles post-COVID, 2018-19 official, and prosportstransactions formats.

    Args:
        reason: Raw reason string.

    Returns:
        One of: "acute", "overuse", "illness", "unspecified".
    """
    if not reason or pd.isna(reason):
        return "unspecified"

    reason_lower = reason.lower()

    # Strip known prefixes to avoid false positives
    after_prefix = re.sub(r"^injury/illness\s*[-–]?\s*", "", reason_lower).strip()
    after_prefix = re.sub(r"^placed on il\s*(with\s*)?", "", after_prefix).strip()

    # Acute injury indicators (check first — most specific)
    acute_kw = [
        "sprain", "strain", "fracture", "contusion", "laceration",
        "dislocation", "concussion", "torn", "rupture", "break",
        "broken",
    ]
    if any(w in after_prefix for w in acute_kw):
        return "acute"

    # True illness
    illness_kw = ["flu", "cold", "virus", "stomach", "migraine", "respiratory", "fever"]
    if any(w in after_prefix for w in illness_kw):
        return "illness"
    if "illness" in after_prefix and not any(
        w in after_prefix for w in ["knee", "ankle", "hip", "shoulder", "foot", "back"]
    ):
        return "illness"

    # Overuse / chronic indicators
    overuse_kw = [
        "soreness", "sore", "tendinitis", "tendinopathy", "inflammation",
        "stress", "bursitis", "impingement", "plantar", "fasciitis",
        "bone bruise", "surgery", "rehabilitation", "recovery",
        "management", "load", "rehab",
    ]
    if any(w in after_prefix for w in overuse_kw):
        return "overuse"

    return "unspecified"


def build_injury_spells(
    injury_df: pd.DataFrame,
    max_gap_days: int = MAX_SPELL_GAP_DAYS,
) -> pd.DataFrame:
    """Group consecutive injury reports into discrete spells.

    Filters to status="Out" with reason_category in ("injury", "illness"),
    then groups consecutive report dates into spells per player.

    A new spell starts when:
    - Gap between consecutive "Out" dates exceeds max_gap_days, OR
    - Body part changes between consecutive reports

    Args:
        injury_df: Injury DataFrame with player_id, game_date, status,
            reason_category, reason columns.
        max_gap_days: Maximum gap to merge into same spell.

    Returns:
        DataFrame with columns: player_id, spell_id, onset_date, last_out_date,
        duration_days, body_part, injury_type, reason, n_reports.
    """
    # Filter to relevant records
    mask = (
        (injury_df["status"] == "Out")
        & (injury_df["reason_category"].isin(["injury", "illness"]))
        & (injury_df["player_id"].notna())
    )
    df = injury_df[mask].copy()

    if df.empty:
        logger.warning("No qualifying injury records found")
        return pd.DataFrame()

    # Ensure date type
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Extract body part for grouping
    df["body_part"] = df["reason"].apply(extract_body_part)
    df["injury_type"] = df["reason"].apply(classify_injury_type)

    # Sort by player and date
    df = df.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    spells = []
    spell_counter = 0

    for player_id, group in df.groupby("player_id"):
        group = group.sort_values("game_date").reset_index(drop=True)

        # Initialize first spell
        current_onset = group.iloc[0]["game_date"]
        current_last = current_onset
        current_body = group.iloc[0]["body_part"]
        current_type = group.iloc[0]["injury_type"]
        current_reason = group.iloc[0]["reason"]
        n_reports = 1

        for i in range(1, len(group)):
            row = group.iloc[i]
            gap = (row["game_date"] - current_last).days
            body = row["body_part"]

            # New spell if gap too large or body part changed
            if gap > max_gap_days or (body != current_body and body != "unspecified" and current_body != "unspecified"):
                spell_counter += 1
                spells.append({
                    "player_id": player_id,
                    "spell_id": spell_counter,
                    "onset_date": current_onset,
                    "last_out_date": current_last,
                    "duration_days": (current_last - current_onset).days + 1,
                    "body_part": current_body,
                    "injury_type": current_type,
                    "reason": current_reason,
                    "n_reports": n_reports,
                })
                # Start new spell
                current_onset = row["game_date"]
                current_last = current_onset
                current_body = body
                current_type = row["injury_type"]
                current_reason = row["reason"]
                n_reports = 1
            else:
                current_last = row["game_date"]
                n_reports += 1

        # Close final spell for this player
        spell_counter += 1
        spells.append({
            "player_id": player_id,
            "spell_id": spell_counter,
            "onset_date": current_onset,
            "last_out_date": current_last,
            "duration_days": (current_last - current_onset).days + 1,
            "body_part": current_body,
            "injury_type": current_type,
            "reason": current_reason,
            "n_reports": n_reports,
        })

    result = pd.DataFrame(spells)
    result["player_id"] = result["player_id"].astype("Int64")

    logger.info(
        f"Built {len(result)} injury spells for {result['player_id'].nunique()} players "
        f"(body parts: {result['body_part'].value_counts().head(5).to_dict()})"
    )

    return result

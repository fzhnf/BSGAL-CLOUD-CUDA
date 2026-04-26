"""LVIS v1 category metadata derived from detectron2's bundled definitions.

BSGAL's `bsgal/data/custom_build_copypaste_mapper.py` imports:
    LVIS_CATEGORIES, RARE_ID_SET, COMMON_ID_SET, FREQ_ID_SET,
    FULL_ID_SET, EMPTY_ID_SET, NAME2ID, ID2NAME, ID2FREQ
This module provides them by re-exporting from detectron2.
"""
from detectron2.data.datasets.lvis_v1_categories import LVIS_CATEGORIES

RARE_ID_SET = {c["id"] for c in LVIS_CATEGORIES if c["frequency"] == "r"}
COMMON_ID_SET = {c["id"] for c in LVIS_CATEGORIES if c["frequency"] == "c"}
FREQ_ID_SET = {c["id"] for c in LVIS_CATEGORIES if c["frequency"] == "f"}
FULL_ID_SET = RARE_ID_SET | COMMON_ID_SET | FREQ_ID_SET

# Categories with zero training instances. The original BSGAL source ships
# its own EMPTY_ID_SET; without that proprietary list we leave it empty so
# NON_EMPTY_ID_SET == FULL_ID_SET. Only affects sampler edge cases.
EMPTY_ID_SET = set()

NAME2ID = {c["name"]: c["id"] for c in LVIS_CATEGORIES}
ID2NAME = {c["id"]: c["name"] for c in LVIS_CATEGORIES}
ID2FREQ = {c["id"]: c["frequency"] for c in LVIS_CATEGORIES}

assert len(RARE_ID_SET) == 337, f"expected 337 rare LVIS categories, got {len(RARE_ID_SET)}"

import re

# ---------------------------------------------------------------------------
# Region / Section mapping helpers
# ---------------------------------------------------------------------------

REGION_MAP = {
    range(23, 27): "Latin America",
    range(27, 30): "India",
    range(30, 33): "Southeast Asia",
    range(33, 36): "Africa & MENA",
}

SECTION_MAP = {
    range(1, 6):   "Introduction",
    range(6, 14):  "Part A",
    range(14, 23): "Part B - Global Impact",
    range(23, 36): "Part C - Regional Impact",
    range(36, 43): "Part D - Appendix",
}

REGION_ALIASES = {
    "latin america": "Latin America",
    "latam":         "Latin America",
    "mexico":        "Latin America",
    "brazil":        "Latin America",
    "argentina":     "Latin America",
    "india":         "India",
    "indian":        "India",
    "southeast asia": "Southeast Asia",
    "se asia":       "Southeast Asia",
    "sea":           "Southeast Asia",
    "vietnam":       "Southeast Asia",
    "indonesia":     "Southeast Asia",
    "africa":        "Africa & MENA",
    "mena":          "Africa & MENA",
    "nigeria":       "Africa & MENA",
    "africa & mena": "Africa & MENA",
}

APPENDIX_REGION_CORRECTIONS = {
    "bfree":      "Africa & MENA",
    "atlantica":  "Africa & MENA",
    "paymob":     "Africa & MENA",
    "moniepoint": "Africa & MENA",
    "helium":     "Africa & MENA",
    "seamlesshr": "Africa & MENA",
}

BROAD_QUERY_PATTERNS = re.compile(
    r"\b(compare|comparison|across|all region|all fund|every region|"
    r"each region|overall|globally|trend|total|worldwide)\b",
    re.IGNORECASE
)


def get_region(page_num: int) -> str:
    for r, region in REGION_MAP.items():
        if page_num in r:
            return region
    return "Global"


def get_section(page_num: int) -> str:
    for r, section in SECTION_MAP.items():
        if page_num in r:
            return section
    return "General"


def has_metrics(text: str) -> bool:
    return bool(re.search(
        r'\$[\d.]+[BMK]|[\d.]+[MB]\s|[\d,]+\s+jobs|[\d.]+\s+million',
        text, re.IGNORECASE
    ))


def correct_appendix_region(chunk_text: str, default_region: str) -> str:
    """
    For appendix chunks, check if a company with a known wrong region
    appears in the text and return the correct region.
    """
    text_lower = chunk_text.lower()
    for company, correct_region in APPENDIX_REGION_CORRECTIONS.items():
        if company in text_lower:
            return correct_region
    return default_region


def detect_region(query: str) -> str | None:
    """Return the canonical region label mentioned in the query, if any."""
    q = query.lower()

    # Long phrases first — direct substring match
    long_aliases = ["latin america", "southeast asia", "se asia", "africa & mena"]
    for alias in long_aliases:
        if alias in q:
            return REGION_ALIASES[alias]

    # Short aliases — word boundary check to avoid false matches
    # (e.g. "sea" inside "disease", "research")
    for alias, canonical in REGION_ALIASES.items():
        if alias in long_aliases:
            continue
        if re.search(r'\b' + re.escape(alias) + r'\b', q):
            return canonical

    return None


def is_broad_query(query: str) -> bool:
    """True if query needs wide cross-section coverage."""
    return bool(BROAD_QUERY_PATTERNS.search(query))

import re

SENIOR_TITLE = re.compile(
    r"\b(?:senior|sr|lead|staff|principal|architect|director|manager|head of|vp|vice president|distinguished|fellow)\b",
    re.I,
)
JUNIOR_TITLE = re.compile(
    r"\b(?:intern|interns|internship|junior|jr|entry[- ]level|new grad|graduate|trainee|apprentice|associate|co-?op)\b"
    r"|\b(?:engineer|developer|analyst|scientist)\s+(?:I|1)\b",
    re.I,
)
YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years|yrs)\b", re.I)

EARLY = {"internship", "entry-level"}
MIN_MULTIPLIER, MAX_MULTIPLIER = 0.25, 1.5


def required_years(text):
    """Largest 'N years' figure that appears in a sentence about experience, or None."""
    found = []
    for sentence in re.split(r"(?<=[.!?\n])\s+", text or ""):
        if "experience" in sentence.lower():
            found += [int(m.group(1)) for m in YEARS.finditer(sentence) if int(m.group(1)) <= 20]
    return max(found) if found else None


def title_cue(title):
    if SENIOR_TITLE.search(title or ""):
        return "senior"
    if JUNIOR_TITLE.search(title or ""):
        return "junior"
    return None


def adjust(candidate_level, title, description=""):
    """Return (multiplier, reasons) for a job, given the candidate's experience level."""
    cue, years = title_cue(title), required_years(description)
    mult, reasons = 1.0, []

    if candidate_level in EARLY:
        if cue == "senior":
            mult *= 0.5; reasons.append("senior title")
        if years is not None and years >= 5:
            mult *= 0.5; reasons.append(f"{years}+ years required")
        elif years is not None and years >= 3:
            mult *= 0.75; reasons.append(f"{years}+ years required")
        if cue == "junior":
            mult *= 1.25; reasons.append("junior/intern title")
    elif candidate_level == "mid-level":
        if cue == "junior":
            mult *= 0.6; reasons.append("junior/intern title")
        if years is not None and years >= 10:
            mult *= 0.8; reasons.append(f"{years}+ years required")
    elif candidate_level == "senior":
        if cue == "junior":
            mult *= 0.4; reasons.append("junior/intern title")
        if years is not None and years <= 2:
            mult *= 0.7; reasons.append(f"only {years}+ years required")

    return max(MIN_MULTIPLIER, min(MAX_MULTIPLIER, mult)), reasons
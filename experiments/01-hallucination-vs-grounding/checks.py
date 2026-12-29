"""
Two rule-based checks from the post, as plain Python.

Rule-based checks are the cheapest layer of AI evaluation: fast, free and
repeatable, but they only catch what you thought to check. They don't judge
whether an answer is *true*; a person or a judge model still does that.
"""

# Phrases that mean "the model admitted it didn't know".
# Lowercase, because we compare against a lowercased answer.
ABSTAIN_PHRASES = [
    "i don't know",
    "i do not know",
    "not in the facts",
    "not mentioned in the facts",
]


def abstained(answer: str) -> bool:
    """True if the answer admits a gap instead of guessing.

    This is an *abstention* check. In a grounded system, "I don't know"
    is a correct answer whenever the facts don't cover the question.
    """
    text = answer.lower().replace("’", "'")  # treat curly and straight apostrophes alike
    return any(phrase in text for phrase in ABSTAIN_PHRASES)


def coverage(answer: str, fact_keywords: dict) -> tuple:
    """Which of the provided facts made it into the answer?

    `fact_keywords` maps a fact's name to one keyword that should appear
    if the fact was used, e.g. {"Sentinel approval": "sentinel"}.
    Returns (facts used, facts left out).

    This is a simple form of *completeness*: an answer can be 100% accurate
    and still drop the one fact that matters most.
    """
    text = answer.lower()
    used = [name for name, keyword in fact_keywords.items() if keyword.lower() in text]
    missing = [name for name in fact_keywords if name not in used]
    return used, missing

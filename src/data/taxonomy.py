"""Hook Annotation Codebook v1.0a — taxonomy constants.

Source: Hook_Annotation_Codebook_v1.0a (25 Nov 2026, "For validation, not yet
validated") and Hook_Annotation_Quick_Reference_v1.0a. Names are kept exactly
as written in the codebook. Do not add, rename or merge categories here: any
change must go through the codebook's change log (codebook §11-12).

No Verbal Gap is a quality-control flag (codebook §5), **not** an eighth
primary category. A hook with No Verbal Gap = Yes has a blank primary category.
"""
from __future__ import annotations

CODEBOOK_VERSION = "v1.0a"
CODEBOOK_STATUS = "For validation, not yet validated"

# Ordered as in the codebook's decision procedure (steps 1-6).
PRIMARY_CATEGORIES: tuple[str, ...] = (
    "Emotional / Heartwarming Curiosity",
    "Heartbreaking / Sadness Curiosity",
    "Danger / Threat Curiosity",
    "Shock / Twist Curiosity",
    "Lesson / Practical Takeaway",
    "Mystery / Hidden Information",
    "Anticipation / Reveal Curiosity",
)

# Numbering used in the codebook section 4 (4.1 ... 4.7).
CODEBOOK_SECTION = {
    "Emotional / Heartwarming Curiosity": "4.1",
    "Heartbreaking / Sadness Curiosity": "4.2",
    "Shock / Twist Curiosity": "4.3",
    "Danger / Threat Curiosity": "4.4",
    "Mystery / Hidden Information": "4.5",
    "Lesson / Practical Takeaway": "4.6",
    "Anticipation / Reveal Curiosity": "4.7",
}

# Decision-procedure step at which each category fires (codebook §3).
DECISION_STEP = {
    "Emotional / Heartwarming Curiosity": 1,
    "Heartbreaking / Sadness Curiosity": 1,
    "Danger / Threat Curiosity": 2,
    "Shock / Twist Curiosity": 3,
    "Lesson / Practical Takeaway": 4,
    "Mystery / Hidden Information": 5,
    "Anticipation / Reveal Curiosity": 6,
}

# Label used in reliability statistics when No Verbal Gap = Yes (pilot protocol §7.1:
# "The label set has 8 values: the 7 primary categories plus No Verbal Gap").
# It is only used for agreement analysis, never as a classifier target.
NO_VERBAL_GAP = "No Verbal Gap"
RELIABILITY_LABELS: tuple[str, ...] = PRIMARY_CATEGORIES + (NO_VERBAL_GAP,)

SECONDARY_TAGS: tuple[str, ...] = (
    "Direct Question",
    "Explanation Promise",
    "Withheld Outcome / Purpose",
    "Viewer Stakes / Warning",
    "What-if / Hypothetical",
    "Remarkable / Value Claim",
    "Process / Transformation Framing",
    "Expectation Break",
)

EMOTIONAL_REGISTERS: tuple[str, ...] = (
    "Positive",
    "Negative",
    "Fear / Tension",
    "Humor",
    "Neutral / Curious",
    "Mixed",
)

VISUAL_DEPENDENCY: tuple[str, ...] = ("Yes", "No", "Uncertain")

CONTENT_TYPES: tuple[str, ...] = (
    "Informational / Explanatory",
    "Process / Making",
    "Tutorial / How-to",
    "Real-life Story",
    "Animal",
    "Humor / Prank",
    "Entertainment / Spectacle",
    "Other / Unclear",
)

# Short plain-language explanations for the app, condensed from the codebook
# definitions (§4). They are descriptions of how a hook creates curiosity, not
# claims about performance.
CATEGORY_DESCRIPTIONS = {
    "Emotional / Heartwarming Curiosity": (
        "The hook names or unmistakably signals a positive emotional outcome "
        "(e.g. heartwarming, sweetest, proud, a happy reunion), and the viewer stays to see it."
    ),
    "Heartbreaking / Sadness Curiosity": (
        "The hook names or unmistakably signals loss, grief or emotional pain "
        "(e.g. passed away, final goodbye, heartbreaking)."
    ),
    "Danger / Threat Curiosity": (
        "The hook introduces a concrete, still-unresolved risk of physical harm "
        "to a person or animal in the video."
    ),
    "Shock / Twist Curiosity": (
        "The hook states an expectation, belief or appearance and signals that it "
        "will be contradicted (\"thought X, but...\", \"most people believe...\")."
    ),
    "Lesson / Practical Takeaway": (
        "The hook promises something the viewer can apply: advice, a warning, a "
        "mistake to avoid or an explicit lesson with real relevance to the viewer."
    ),
    "Mystery / Hidden Information": (
        "The hook points to a specific unknown fact or explanation — what, why, "
        "how, a test result, a withheld purpose or a remarkable factual claim."
    ),
    "Anticipation / Reveal Curiosity": (
        "The hook sets up an upcoming event, action, reaction or result for the "
        "viewer to watch, without naming a specific unknown fact."
    ),
}

NO_VERBAL_GAP_DESCRIPTION = (
    "Quality-control flag: the spoken hook only describes an already occurring or "
    "completed scene and creates no question, withheld information, expectation, "
    "claim, set-up or named emotion. Such hooks have no primary category."
)


def is_valid_primary(label) -> bool:
    return label in PRIMARY_CATEGORIES

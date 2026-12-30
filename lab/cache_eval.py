"""Is the semantic cache safe? Measure useful hits against WRONG hits per threshold."""
import numpy as np

from lab.corpus import FIRST, SECOND
from rag import models
from rag.semantic_cache import identifiers

SAME = [  # two wordings of one question: a hit is useful
    ("How long are database backups retained for {}?",
     "What is the database backup retention period for {}?"),
    ("What request timeout should clients of {} use?",
     "Which request timeout should callers of {} set?"),
    ("Who owns {}?", "Which team is the owner of {}?"),
    ("How much data could we lose if {} has a disaster?",
     "If {} has a disaster, how much data could be lost?"),
]
DIFFERENT_FACT = [  # same service, different answer: a hit is WRONG
    ("What request timeout should clients of {} use?",
     "How many request retries should clients of {} use?"),
    ("Who is the primary contact for {}?", "Who is the secondary contact for {}?"),
    ("How do I enable {}?", "How do I disable {}?"),
]


def main() -> None:
    names = [f"{a}-{b}" for a, b in zip(FIRST, SECOND, strict=False)]
    # Hard case: only half of the name differs, as in amber-billing and amber-catalog.
    others = [f"{a}-{b}" for a, b in zip(FIRST, SECOND[1:], strict=False)]
    groups = {
        "same meaning (want hits)": [(a.format(n), b.format(n)) for a, b in SAME for n in names],
        "other service (want 0)": [
            (a.format(n), a.format(o))
            for a, _ in SAME for n, o in zip(names, others, strict=True)],
        "other fact (want 0)": [
            (a.format(n), b.format(n)) for a, b in DIFFERENT_FACT for n in names],
    }
    print("| similarity threshold | identifier guard | " + " | ".join(groups) + " |")
    print("|---" * (2 + len(groups)) + "|")
    scored = {}
    for group, pairs in groups.items():
        left, right = (
            np.array([models.embed_query(p[side])[0] for p in pairs]) for side in (0, 1))
        lengths = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        cosine = (left * right).sum(1) / lengths
        scored[group] = (cosine, np.array([identifiers(a) == identifiers(b) for a, b in pairs]))
    for threshold in (0.85, 0.90, 0.93, 0.95, 0.97, 0.98):
        for guard in (False, True):
            cells = [f"{((cosine >= threshold) & (same | (not guard))).mean():.0%}"
                     for cosine, same in scored.values()]
            print(f"| {threshold:.2f} | {'on' if guard else 'off'} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

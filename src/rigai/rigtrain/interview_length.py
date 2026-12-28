"""Scale a diagnostic sequence independently of the size of the access tree."""

from .procedure import Interview


def resize(policy, length):
    """Repeat the learned sign pattern, truncating only the last repetition."""
    if type(length) is not int or not 1 <= length <= 29:
        raise ValueError("Invalid signed diagnostic length")
    repeats = (length + len(policy.first) - 1) // len(policy.first)
    return Interview(
        *((s * repeats)[:length] for s in (policy.first, policy.steady, policy.changed)), policy.orient
    )

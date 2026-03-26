from __future__ import annotations


def evaluate(predicted: str, expected: str) -> bool:
    """
    Minimal evaluation function for strict category correctness.
    """
    return predicted == expected


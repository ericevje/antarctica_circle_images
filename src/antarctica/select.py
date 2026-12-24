"""Chooses new frames: even tones from black to white, the most interesting of each."""

from collections import Counter

BINS = 12
PER_ROLL = 6  # neighbors on a film roll look alike


def pick_even(candidates, existing, count, rolls=()):
    """Pick `count` of `candidates`, always topping up the emptiest tone.

    candidates: [(brightness, interest, Frame)]; existing: brightness of frames
    already in. Each frame taken from a roll makes the rest of that roll less
    attractive, since neighbors overlap, and no roll goes over PER_ROLL. `rolls` lists the
    rolls of the frames already in.
    """
    tone = lambda b: min(BINS - 1, int(b * BINS / 256))
    fill, rolls = Counter(tone(b) for b in existing), Counter(rolls)
    left, chosen = [c for c in candidates if rolls[c[2].roll] < PER_ROLL], []
    while left and len(chosen) < count:
        best = min(left, key=lambda c: (fill[tone(c[0])], 0.25 * rolls[c[2].roll] - c[1]))
        left.remove(best)
        chosen.append(best)
        fill[tone(best[0])] += 1
        rolls[best[2].roll] += 1
        if rolls[best[2].roll] >= PER_ROLL:
            left = [c for c in left if c[2].roll != best[2].roll]
    return chosen

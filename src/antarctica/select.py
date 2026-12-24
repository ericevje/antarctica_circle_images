"""Chooses new frames: even tones from black to white, the most interesting of each."""

from collections import Counter

BINS = 12
PER_ROLL = 6  # neighbors on a film roll look alike


def tone(brightness):
    return min(BINS - 1, int(brightness * BINS / 256))


def pick_even(candidates, existing, count, rolls=(), goals=None):
    """Pick `count` of `candidates`, always topping up the emptiest tone.

    candidates: [(brightness, interest, Frame)]; existing: brightness of frames
    already in. Each frame taken from a roll makes the rest of that roll less
    attractive, since neighbors overlap, and no roll goes over PER_ROLL. `rolls` lists the
    rolls of the frames already in. `goals` says how many photos each tone should end up
    with, and none goes over it.
    """
    fill, rolls = Counter(tone(b) for b in existing), Counter(rolls)
    short = lambda t: goals is None or fill[t] < goals.get(t, 0)
    level = lambda t: fill[t] / goals[t] if goals else fill[t]
    left, chosen = [c for c in candidates if rolls[c[2].roll] < PER_ROLL and short(tone(c[0]))], []
    while left and len(chosen) < count:
        best = min(left, key=lambda c: (level(tone(c[0])), 0.25 * rolls[c[2].roll] - c[1]))
        left.remove(best)
        chosen.append(best)
        fill[tone(best[0])] += 1
        rolls[best[2].roll] += 1
        if rolls[best[2].roll] >= PER_ROLL:
            left = [c for c in left if c[2].roll != best[2].roll]
        if not short(tone(best[0])):
            left = [c for c in left if tone(c[0]) != tone(best[0])]
    return chosen

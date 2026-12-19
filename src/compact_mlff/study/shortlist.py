"""Rank generated structures under mode priorities and diversity penalties."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


def shortlist(candidates, known, keep, radius, modes, balance, scorer=None):
    """Greedy local novelty and relevance, with balanced mode slots and marginal updates."""
    chosen = []
    operations = Counter()
    sizes = Counter()
    if not candidates:
        return []
    # Query all atom environments in a single batch. Reduce the ragged arrays
    # by structure so larger systems do not win simply by having more atoms.
    matrix = np.vstack([frame.x for frame, _ in candidates])
    counts = np.array([len(frame.x) for frame, _ in candidates])
    starts = np.cumsum(counts) - counts
    distance = cKDTree(known).query(matrix)[0]
    available = set(range(len(candidates)))
    for step in range(min(keep, len(candidates))):
        preferred = modes[step % len(modes)]
        novelty = np.add.reduceat((distance > radius).astype(float), starts) / counts
        scaled = distance / radius
        diversity = np.add.reduceat(np.minimum(scaled / 2, 1.0), starts) / counts
        relevance = np.add.reduceat(1 / (1 + scaled), starts) / counts
        ranks = []
        for j in available:
            frame, row = candidates[j]
            if row["mode"] == "exploit":
                gain = diversity[j] * relevance[j]
            elif row["mode"] == "stress":
                gain = 0.35 * novelty[j] + 0.65 * diversity[j]
            else:
                gain = 0.65 * novelty[j] + 0.35 * diversity[j]
            penalty = (
                (1 + operations[row["operation"]]) * (1 + sizes[row["molecules"]]) ** 0.5
                if balance
                else 1.0
            )
            score = float(gain * row["weight"] / row["estimated_cost"] / penalty)
            if scorer:
                score = scorer(
                    frame.id,
                    dict(
                        row,
                        default_score=score,
                        novel_fraction=float(novelty[j]),
                        diversity=float(diversity[j]),
                        relevance=float(relevance[j]),
                        diversity_penalty=penalty,
                    ),
                )
            ranks.append((row["mode"] != preferred, -score, frame.id, j, penalty))
        _, negative, _, j, penalty = min(ranks)
        available.remove(j)
        frame, row = candidates[j]
        row.update(
            diversity_penalty=penalty,
            score=-negative,
            novel_fraction=float(novelty[j]),
            diversity=float(diversity[j]),
            relevance=float(relevance[j]),
        )
        chosen.append((frame, row))
        operations[row["operation"]] += 1
        sizes[row["molecules"]] += 1
        if step + 1 < keep and available:
            distance = np.minimum(distance, cKDTree(frame.x).query(matrix)[0])
    return chosen

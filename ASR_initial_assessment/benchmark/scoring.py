"""Character-level Levenshtein alignment of a single normalized utterance."""


def score(reference_norm, hypothesis_norm):
    """Count edits, preferring diagonal, deletion, then insertion for ties."""
    if not isinstance(reference_norm, str) or not isinstance(hypothesis_norm, str):
        raise TypeError("normalized reference and hypothesis must be strings")
    if not reference_norm:
        raise ValueError("normalized reference is empty")

    # Store the optimal path's (cost, substitutions, deletions, insertions)
    # in each cell. Only the previous and current rows are needed.
    previous = [(j, 0, 0, j) for j in range(len(hypothesis_norm) + 1)]
    for i, ref_char in enumerate(reference_norm, start=1):
        current = [(i, 0, i, 0)]
        for j, hyp_char in enumerate(hypothesis_norm, start=1):
            diagonal, above, left = previous[j - 1], previous[j], current[-1]
            mismatch = int(ref_char != hyp_char)
            diagonal_cost = diagonal[0] + mismatch
            if diagonal_cost <= min(above[0], left[0]) + 1:
                cell = (diagonal_cost, diagonal[1] + mismatch, diagonal[2], diagonal[3])
            elif above[0] <= left[0]:
                cell = (above[0] + 1, above[1], above[2] + 1, above[3])
            else:
                cell = (left[0] + 1, left[1], left[2], left[3] + 1)
            current.append(cell)
        previous = current
    _, substitutions, deletions, insertions = previous[-1]
    return dict(substitutions=substitutions, deletions=deletions,
                insertions=insertions, ref_chars=len(reference_norm))

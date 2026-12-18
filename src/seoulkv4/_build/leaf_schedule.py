"""Bounded Leaf schedule. Preserve seed and label offsets across regrouping."""

WORKERS = 110
BATCHES = 5
SLOTS = 32
CENTERS = 2 * WORKERS
KEYS = 1024
ROUTES = 32768
MAX_ROWS = 8192
MAX_CENTERS = 64


def groups(n):
    return (n + 31) // 32


def batches(slices):
    """Return five single-wave batches, or None for the general eager builder."""
    ordered = sorted(slices, key=lambda s: (-groups(s[3]), -s[2], s[0]))
    if any(s[2] > MAX_ROWS or groups(s[3]) > MAX_CENTERS for s in ordered):
        return None
    for concentrate in (True, False):
        result = [[] for _ in range(BATCHES)]
        used = [[0, 0, 0] for _ in result]
        for item in ordered:
            r, g = groups(item[2]), groups(item[3])
            best = None
            for i, (c, k, p) in enumerate(used):
                if (
                    len(result[i]) == SLOTS
                    or c + g > CENTERS
                    or k + r > KEYS
                    or p + r * g > ROUTES
                ):
                    continue
                if concentrate and i < 2:
                    best = (c, len(result[i]), i)
                    break
                candidate = c, len(result[i]), i
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                break
            c, _, i = best
            result[i].append(item)
            used[i] = [c + g, used[i][1] + r, used[i][2] + r * g]
        else:
            if all(result):
                return result
    return None

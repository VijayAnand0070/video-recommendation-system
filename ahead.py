"""Two finders that learn what comes NEXT: near (the next few movies) and far (further ahead).

They are ridge regression, like the simple model, but they know the order. Every moment in every person's list is one example:
  question   what the person rated so far, kept in two fading memories: a rating counts half after 2 more ratings, or after 20
  answer     the favourites that came next. For `near` they count half every 4 steps further on, for `far` every 30 steps.
The memories fade evenly, so all the examples can be added up from pairs of movies and how many steps apart they are.
"""
import numpy as np
import scipy.linalg

MEMORY = (2, 20)
BLOCK = 12                                                                  # steps handled at a time, to keep the memory low
TARGETS = {"near": (0.5 ** (np.arange(16) / 4), 4.0), "far": (0.5 ** (np.arange(80) / 30), 10.0)}      # weight of each next step, brake


def pairs(user, movie, n, first, last):
    """All (earlier i, later j) of one person that are first..last-1 steps apart: j, the steps, and i, and the pair of movies as one number."""
    i = [np.flatnonzero(user[:-steps] == user[steps:]) for steps in range(first, last)]
    steps = np.repeat(np.arange(first, last), [len(x) for x in i])
    i = np.concatenate(i)
    return i, i + steps, steps, movie[i] * n + movie[i + steps]


def learn(known):
    """The weights of both finders: one row for each movie in each memory, one column for each movie to suggest."""
    n, user, movie, liked = known.movies, known.user, known.movie, known.liked.astype(np.float32)
    count = np.bincount(user, minlength=known.people)
    left = count[user] - (np.arange(len(user)) - (np.cumsum(count) - count)[user])      # how many moments come from here on
    weight = count[user] ** -0.5                                                        # so that people with long lists don't rule
    fade, k = [0.5 ** (1 / half) for half in MEMORY], len(MEMORY)
    block = [slice(x * n, x * n + n) for x in range(k)]

    # 1. How often do two memories light up together? (X'X of the regression)
    together = np.zeros((k * n, k * n), np.float32)
    both = [[weight * (1 - (p * q) ** left) / (1 - p * q) for q in fade] for p in fade]
    for x in range(k):
        for y in range(x, k):
            together[block[x], block[y]][np.diag_indices(n)] += np.bincount(movie, both[x][y], minlength=n).astype(np.float32)
    reach = 5 * max(MEMORY)
    for first in range(1, reach + 1, BLOCK):
        i, j, steps, key = pairs(user, movie, n, first, min(reach + 1, first + BLOCK))
        for x in range(k):
            if fade[x] ** first < 2e-3:
                continue
            for y in range(k):
                t = np.bincount(key, fade[x] ** steps * both[x][y][j], minlength=n * n).reshape(n, n).astype(np.float32)
                if x <= y:
                    together[block[x], block[y]] += t
                if y <= x:
                    together[block[y], block[x]] += t.T

    # 2. How often does a favourite follow a memory? (X'y), then solve the regression.
    size = np.concatenate([np.full(n, np.diag(together)[b].mean()) for b in block])
    weights = {}
    for name, (target, brake) in TARGETS.items():
        follows = np.zeros((k * n, n), np.float32)
        reach = 4 * max(MEMORY) + len(target)
        value = [np.array([0.0] + [sum(p ** q * target[s - q - 1] for q in range(max(0, s - len(target)), s)) for s in range(1, reach + 1)])
                 for p in fade]
        for first in range(1, reach + 1, BLOCK):
            i, j, steps, key = pairs(user, movie, n, first, min(reach + 1, first + BLOCK))
            for x in range(k):
                follows[block[x]] += np.bincount(key, weight[i] * liked[j] * value[x][steps], minlength=n * n).reshape(n, n).astype(np.float32)
        a = np.array(together.T, order="F")
        a[np.diag_indices(k * n)] += (brake * size + 1e-3).astype(np.float32)
        half = scipy.linalg.cholesky(a, lower=True, overwrite_a=True, check_finite=False)
        weights[name] = scipy.linalg.cho_solve((half, True), follows, overwrite_b=True, check_finite=False).astype(np.float32, order="C")   # row by row: quick to look up
        del a, half, follows
    return weights


def memories(known):
    """Both fading memories at the end of what is known. Movies rated in the same second count the same."""
    user, seconds, rows = known.user, known.seconds, np.arange(len(known.user))
    back = (np.cumsum(np.bincount(user, minlength=known.people))[user] - 1 - rows).astype(float)
    same_second = np.cumsum(np.r_[True, (user[1:] != user[:-1]) | (seconds[1:] != seconds[:-1])]) - 1
    back = (np.bincount(same_second, back) / np.bincount(same_second))[same_second]
    return np.hstack([known.table(0.5 ** (back / half)) for half in MEMORY])


def score(weights, memory, mine, times):
    """The weights of the person's own movies, added up. Famous movies get a small brake."""
    return {f: memory[:, mine] @ weights[f][mine] / ((times + 19) ** 0.15).astype(np.float32) for f in TARGETS}

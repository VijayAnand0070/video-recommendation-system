"""The `sequence` finder at work: a small Transformer reads a person's last 150 movies and scores every movie.

This is only the reading part, written in plain NumPy, so the web page doesn't need PyTorch. transformer.py does the learning.
The model sees three things for each movie: which one it was, the rating, and the pause before it.
"""
import math

import numpy as np

LAST = 150                                                    # how many of the newest movies it reads
HEADS = 2


def pauses(user, seconds):
    """How long after the previous rating: 0 first movie, 1 same second, 2 under a minute, 3 under an hour, 4 under a day, 5 longer."""
    answer = np.zeros(len(user), np.int64)
    same = user[1:] == user[:-1]
    answer[1:] = np.where(same, 1 + np.digitize(np.diff(seconds), (1, 60, 3600, 86400)), 0)
    return answer


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def normal(x, scale, shift):
    middle = x.mean(axis=-1, keepdims=True)
    return (x - middle) / np.sqrt(((x - middle) ** 2).mean(axis=-1, keepdims=True) + 1e-5) * scale + shift


def read(w, movies, ratings, pause):
    """w: the learned weights. Returns one log-chance for every movie. Movies already rated get the lowest one, -30."""
    seen, (movies, ratings, pause) = movies, (x[-LAST:] for x in (movies, ratings, pause))
    n, size = len(movies), w["item.weight"].shape[1]
    x = w["item.weight"][movies] * np.float32(math.sqrt(size)) + w["rate.weight"][ratings] + w["gap.weight"][pause] + w["pos.weight"][:n]
    future = np.triu(np.ones((n, n), bool), 1)
    layers = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
    for layer in range(layers):
        part = {k.split(".", 2)[2]: v for k, v in w.items() if k.startswith(f"blocks.{layer}.")}
        q, k, v = (z.reshape(n, HEADS, -1).transpose(1, 0, 2)
                   for z in np.split(normal(x, part["n1.weight"], part["n1.bias"]) @ part["qkv.weight"].T + part["qkv.bias"], 3, axis=-1))
        if layer == layers - 1:                                # only the newest position is needed at the end
            q, x = q[:, -1:], x[-1:]
        care = q @ k.transpose(0, 2, 1) / np.float32(math.sqrt(size // HEADS))       # how much each movie looks at each earlier one
        if layer < layers - 1:
            care[:, future] = -np.inf                          # a movie may not look at later movies
        care = np.exp(care - care.max(axis=-1, keepdims=True))
        care /= care.sum(axis=-1, keepdims=True)
        x = x + (care @ v).transpose(1, 0, 2).reshape(len(x), size) @ part["out.weight"].T + part["out.bias"]
        x = x + gelu(normal(x, part["n2.weight"], part["n2.bias"]) @ part["f1.weight"].T + part["f1.bias"]) @ part["f2.weight"].T + part["f2.bias"]
    score = w["item.weight"] @ normal(x[-1], w["norm.weight"], w["norm.bias"]) + w["bias"]
    score[seen] = -1e9
    score -= score.max()
    return np.maximum(score - np.log(np.exp(score).sum()), -30)


def score(w, known):
    """Every movie's score for every person in `known`."""
    pause, answer = pauses(known.user, known.seconds), np.zeros((known.people, known.movies), np.float32)
    edges = np.searchsorted(known.user, np.arange(known.people + 1))
    for p, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if b > a:
            answer[p] = read(w, known.movie[a:b], known.rating[a:b], pause[a:b])
    return answer

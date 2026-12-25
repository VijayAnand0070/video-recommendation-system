"""The recommender: movies are linked to other movies that the same people liked.

It is ridge regression (linear regression with a brake, `strength`): "did this person like movie A?" is
predicted from every OTHER movie they liked. The answer is one table of weights, movie by movie.
Method: EASE, by H. Steck, "Embarrassingly Shallow Autoencoders for Sparse Data", 2019.
"""
import numpy as np


def learn_weights(liked, strength):
    """liked: one row per user, one column per movie, 1 = liked."""
    together = (liked.T @ liked).astype(np.float64)            # how many people liked both movies
    p = np.linalg.inv(together + strength * np.eye(len(together)))
    weights = -p / np.diag(p)
    np.fill_diagonal(weights, 0)                               # a movie may not recommend itself
    return weights.astype(np.float32)


def similar_movie_weights(liked, keep=200):
    """A simpler rival: cosine similarity, keeping each movie's 200 closest movies."""
    together = (liked.T @ liked).astype(np.float64)
    size = np.sqrt(np.diag(together)) + 1e-9
    s = together / np.outer(size, size)
    np.fill_diagonal(s, 0)
    s[s < np.partition(s, -keep, axis=0)[-keep]] = 0
    return s.astype(np.float32)


def top_movies(scores, hide, k=10):
    """The k best columns of each row, best first. Movies in `hide` are never shown."""
    scores = np.where(hide > 0, -np.inf, scores)
    best = np.argpartition(-scores, k, axis=1)[:, :k]
    rows = np.arange(len(scores))[:, None]
    return best[rows, np.argsort(-scores[rows, best], axis=1)]


def score(top, hidden):
    """found: people with at least one hidden favourite in their 10. share: part of the favourites found (at most 10 fit)."""
    has = hidden.sum(axis=1) > 0
    hits = hidden[np.arange(len(top))[:, None], top].sum(axis=1)
    return (hits > 0)[has], (hits / np.minimum(np.maximum(hidden.sum(axis=1), 1), top.shape[1]))[has]

"""The recommender for "what next in this visit?", in two stages, the design used by large video sites.

Stage 1, FIND: four finders each pick their best 120 movies. Together that is about 240 of 3,706 movies.
  liked      people who liked the same movies also liked this one                  (EASE on movies rated 4 or 5)
  near       what people usually like in their next few movies                     (ahead.py)
  far        the same, but looking further ahead                                   (ahead.py)
  sequence   a small Transformer that reads the last 150 movies in order           (transformer.py)
Three more scores help to rank, but don't pick movies:
  watched    people who watched the same movies also watched this one              (EASE on all rated movies)
  next       movies people often rate 1 to 3 steps after your last few movies
  soon       the same, but 1 to 10 steps after
Stage 2, RANK: a LightGBM model orders those movies. It sees the 7 scores and places, and 16 facts about the movie and the person.
"""
import numpy as np

import ahead
import reader
from model import learn_weights

FINDERS = ("liked", "watched", "next", "soon", "near", "far", "sequence")
PICK = ("liked", "near", "far", "sequence")
PER_FINDER = 120
FACTS = ["times_rated", "liked_share", "average_rating", "year", "genre_count", "person_average", "person_count", "person_liked_share",
         "genre_match", "genre_match_recent", "year_gap_recent", "year_gap", "group_likes_it", "is_female", "age", "job"]
SIGNALS = [n for f in FINDERS for n in (f, f + "_place")] + FACTS


class Known:
    """The ratings a model is allowed to see, in time order for each person, and the facts about people and movies."""

    def __init__(self, user, movie, rating, seconds, facts, genres, years):
        self.user, self.movie, self.rating, self.seconds = user, movie, rating, seconds
        self.facts = facts                                  # one row a person: is_female, age, job, age-and-gender group
        self.genres, self.years = genres, years             # one row a movie
        self.liked = rating >= 4
        self.people, self.movies = len(facts), len(years)

    def only(self, first, last):
        """The same ratings for the people first..last-1. They are numbered from 0 again."""
        a, b = np.searchsorted(self.user, (first, last))
        return Known(self.user[a:b] - first, self.movie[a:b], self.rating[a:b], self.seconds[a:b], self.facts[first:last], self.genres, self.years)

    def groups_of_people(self, size=1000):
        """Small groups keep the memory low."""
        for first in range(0, self.people, size):
            yield first, self.only(first, min(first + size, self.people))

    def table(self, value=1, rows=slice(None)):
        """One row for each person, one column for each movie."""
        x = np.zeros((self.people, self.movies), np.float32)
        x[self.user[rows], self.movie[rows]] = value
        return x

    def fading(self, half):
        """1 for a person's newest movie, and half as much every `half` movies further back."""
        last = np.cumsum(np.bincount(self.user, minlength=self.people))[self.user] - 1
        return self.table(0.5 ** ((last - np.arange(len(self.user))) / half))


def followed_by(known, steps):
    """table[a, b]: how often b was rated and liked within `steps` movies of a. After a counts fully, before a counts half."""
    user, movie, liked, n = known.user, known.movie, known.liked, known.movies
    count = np.zeros(n * n, np.float32)
    for d in range(1, steps + 1):
        same = user[d:] == user[:-d]
        a, b, a_liked, b_liked = movie[:-d][same], movie[d:][same], liked[:-d][same], liked[d:][same]
        count += np.bincount(a[b_liked] * n + b[b_liked], minlength=n * n).astype(np.float32) / d
        count += (0.5 * np.bincount(b[a_liked] * n + a[a_liked], minlength=n * n) / d).astype(np.float32)
    return count.reshape(n, n)


def not_too_famous(count, times):
    """So that famous movies don't win every time."""
    return count / times[:, None] ** 0.5 / times[None, :] ** 0.3


def places(scores, seen):
    """0 for a person's best movie, 1 for the second, and so on. Movies already seen come last."""
    order = np.argsort(np.where(seen > 0, np.inf, -scores), axis=1).astype(np.int32)
    place = np.empty(order.shape, np.int32)
    np.put_along_axis(place, order, np.arange(order.shape[1], dtype=np.int32)[None, :], axis=1)
    return place


class MovieFacts:
    """What the known ratings say about each movie."""

    def __init__(self, known):
        seen, liked = known.table(), known.table(rows=known.liked)
        group = known.facts[:, 3].astype(int)
        self.genres, self.years = known.genres, known.years
        self.times, self.liked_times = seen.sum(axis=0) + 1, liked.sum(axis=0)
        self.average = (np.bincount(known.movie, known.rating, minlength=known.movies) + 70) / (self.times + 19)
        self.group = np.stack([liked[group == g].sum(axis=0) / max(seen[group == g].sum(), 1) for g in range(group.max() + 1)])

    def signals(self, known, seen, liked, lately, p, m):
        """The 16 facts for each pair of person p and movie m."""
        count, likes = seen.sum(axis=1), liked.sum(axis=1)
        late, size = np.maximum(lately.sum(axis=1), 1e-9), self.genres.sum(axis=1)
        taste, taste_now = liked @ self.genres / (likes[:, None] + 1), lately @ self.genres / late[:, None]
        ratings, group = np.bincount(known.user, known.rating, minlength=known.people), known.facts[p, 3]
        overall = self.liked_times / (self.times - 1).sum() * 1e4 + 0.1
        return [self.times[m], self.liked_times[m] / self.times[m], self.average[m], self.years[m], size[m],
                (ratings / np.maximum(count, 1))[p], count[p], (likes / np.maximum(count, 1))[p],
                (taste[p] * self.genres[m]).sum(axis=1) / size[m], (taste_now[p] * self.genres[m]).sum(axis=1) / size[m],
                self.years[m] - (lately @ self.years / late)[p], self.years[m] - (liked @ self.years / np.maximum(likes, 1))[p],
                np.where(group >= 0, self.group[group.astype(int), m] * 1e4 / overall[m], np.nan),
                known.facts[p, 0], known.facts[p, 1], known.facts[p, 2]]


class Finders:
    """Everything stage 1 learns. It only ever sees the ratings in `known`."""

    def __init__(self, known, transformer):
        self.facts, self.transformer = MovieFacts(known), transformer
        times = self.facts.times
        self.weights = {"liked": learn_weights(known.table(rows=known.liked), 500), "watched": learn_weights(known.table(), 1000),
                        "next": not_too_famous(followed_by(known, 3), times), "soon": not_too_famous(followed_by(known, 10), times),
                        **ahead.learn(known)}

    def score_all(self, known, seen, liked, lately):
        """Each finder's score for every movie: the weights of the person's own movies, added up."""
        given = {"liked": liked, "watched": seen, "next": known.fading(1), "soon": lately}
        mine = seen.any(axis=0)
        scores = {f: x[:, mine] @ self.weights[f][mine] for f, x in given.items()}
        scores.update(ahead.score(self.weights, ahead.memories(known), np.tile(mine, len(ahead.MEMORY)), self.facts.times))
        scores["sequence"] = reader.score(self.transformer, known)
        return scores

    def find(self, known):
        """Returns the person, the movie and the 30 signals of every movie found for the people in `known`."""
        person, movie, signals = [], [], []
        for first, part in known.groups_of_people():
            seen, liked, lately = part.table(), part.table(rows=part.liked), part.fading(3)
            scores = self.score_all(part, seen, liked, lately)
            place = {f: places(scores[f], seen) for f in FINDERS}
            p, m = np.nonzero(np.any([place[f] < PER_FINDER for f in PICK], axis=0) & (seen == 0))
            columns = [c for f in FINDERS for c in (scores[f][p, m], place[f][p, m])] + self.facts.signals(part, seen, liked, lately, p, m)
            person.append(p + first)
            movie.append(m)
            signals.append(np.stack([np.asarray(c, np.float32) for c in columns], axis=1))
        return np.concatenate(person), np.concatenate(movie), np.concatenate(signals)


def ten_best(person, movie, score, people, k=10):
    """The k movies with the highest score for each person, best first."""
    order = np.lexsort((-score, person))
    person, movie = person[order], movie[order]
    start = np.r_[0, np.cumsum(np.bincount(person, minlength=people))[:-1]]
    place = np.arange(len(person)) - start[person]
    answer = np.zeros((people, k), int)
    answer[person[place < k], place[place < k]] = movie[place < k]
    return answer

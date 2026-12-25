"""The recommender for "what when they come back another day?".

People who come back behave differently: they are not in the middle of a list any more, and what is popular has changed.
So this part looks at each person's own returns, and at the calendar.

Stage 1, FIND: five finders pick 120 movies each, and the 60 most liked movies of the last 30 days are added.
  liked      people who liked the same movies also liked this one (EASE)
  rising     the same, but movies that are liked more than usual this month go up
  soon       movies people often rate 1 to 10 steps after your last few movies
  soon_long  the same, starting from more of your movies
  return     what people liked on a later day after liking your movies
Stage 2, RANK: three LightGBM models see 48 signals, and their scores are averaged. They learn from five replays of the past:
each person's last, second last and third last return, and the last 7 and the last 30 days.
"""
import lightgbm as lgb
import numpy as np
import scipy.sparse as sp

from finders import FACTS, MovieFacts, followed_by, not_too_famous, places, ten_best
from model import learn_weights

DAY = 86400.0
SCORES = ("liked", "liked_lately", "watched", "soon", "soon_long", "soon_longest", "similar", "return", "return_long", "rising")
PICK = ("liked", "rising", "soon", "soon_long", "return")
CALENDAR = ["watched_7_days", "watched_30_days", "liked_30_days", "trend", "days_on_site", "returners_watch", "returners_watch_30_days",
            "returners_like", "returners_prefer", "watched_since_you_left", "trend_since_you_left", "days_away"]
SIGNALS = [n for f in SCORES for n in (f, f + "_place")] + FACTS + CALENDAR
SETTINGS = dict(objective="lambdarank", lambdarank_truncation_level=20, learning_rate=0.06, num_leaves=15, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, num_threads=5, verbose=-1)


def visits(known, hours=24):
    """The visit number of every rating. A break of a day or more starts a new visit."""
    first = np.r_[True, known.user[1:] != known.user[:-1]]
    returned = np.cumsum(~first & np.r_[False, np.diff(known.seconds) >= hours * 3600])
    return returned - returned[np.flatnonzero(first)][np.cumsum(first) - 1]


class Calendar:
    """How often each movie was rated up to the start of each day: by all, liked, by returning people, and liked by returning people."""

    def __init__(self, known):
        self.start, visit = known.seconds.min(), visits(known)
        day = ((known.seconds - self.start) // DAY).astype(int)
        days, n = day.max() + 3, known.movies
        self.all, self.liked, self.returners, self.returners_liked = (
            np.cumsum(np.bincount((day[q] + 1) * n + known.movie[q], minlength=days * n).reshape(days, n), axis=0).astype(np.float32)
            for q in (np.ones(len(day), bool), known.liked, visit > 0, (visit > 0) & known.liked))

    def day(self, seconds):
        return np.clip(((seconds - self.start) // DAY).astype(int), 0, len(self.all) - 1)


def share(count):
    """Out of 1,000 ratings, how many were for each movie."""
    return count / np.maximum(count.sum(axis=1, keepdims=True), 1) * 1e3


def liked_on_a_return(known, times):
    """table[a, b]: how often people liked a, left for a day or more, and liked b when they came back."""
    visit, liked = visits(known), known.liked
    most = visit.max() + 2
    returns, line = np.unique((known.user * most + visit)[visit > 0], return_inverse=True)       # one line for each return
    now = liked[visit > 0]
    after = sp.csr_matrix((np.ones(now.sum(), np.float32), (line[now], known.movie[visit > 0][now])), (len(returns), known.movies))
    before = sp.csr_matrix((visit[liked] + 1.0, (known.user[liked], known.movie[liked])), (known.people, known.movies))[returns // most]
    row = np.repeat(np.arange(len(returns)), np.diff(before.indptr))
    before.data = (before.data - 1 < (returns % most)[row]).astype(np.float32)
    before.eliminate_zeros()
    before = before.astype(np.float32)
    weight = 1 / np.sqrt(np.asarray(before.sum(axis=1)).ravel() * np.asarray(after.sum(axis=1)).ravel() + 1)
    return not_too_famous(np.asarray((sp.diags(weight) @ before).T.dot(after).todense(), np.float32), times)


def similar_movies(liked):
    """Cosine: movies liked by the same people."""
    together = liked.T @ liked
    size = np.sqrt(np.diag(together)) + 1e-6
    together /= size
    together /= size[:, None]
    np.fill_diagonal(together, 0)
    return together


class Tables:
    """Everything stage 1 learns from the ratings in `known`."""

    def __init__(self, known, ready=None):
        """ready: the liked, watched and soon tables, if they were already learned from the same ratings."""
        self.facts = MovieFacts(known)
        times, liked = self.facts.times, known.table(rows=known.liked)
        self.weights = {f: ready[f] for f in ("liked", "watched", "soon")} if ready else {
            "liked": learn_weights(liked, 500), "watched": learn_weights(known.table(), 1000), "soon": not_too_famous(followed_by(known, 10), times)}
        self.weights["similar"], self.weights["return"] = similar_movies(liked), liked_on_a_return(known, times)

    def score_all(self, seen, liked, known):
        w, likes = self.weights, liked.sum(axis=1, keepdims=True)
        lately, longer, longest = known.fading(3), known.fading(10), known.fading(40)
        mine = seen.any(axis=0)
        add = lambda x, f: x[:, mine] @ w[f][mine]                                       # the weights of the person's own movies, added up
        return {"liked": add(liked, "liked"), "liked_lately": add(longer * liked, "liked"), "watched": add(seen, "watched"),
                "soon": add(lately, "soon"), "soon_long": add(longer, "soon"), "soon_longest": add(longest, "soon"),
                "similar": add(liked, "similar") / (likes + 1), "return": add(liked, "return") / np.sqrt(likes + 1),
                "return_long": add(longest * liked, "return")}


def find(tables, calendar, known, today):
    """The person, the movie and the 48 signals of every movie found. today: when each person comes back, in seconds."""
    person, movie, signals = [], [], []
    for first, part in known.groups_of_people():
        now, facts = today[first:first + part.people], tables.facts
        last = np.zeros(part.people)
        np.maximum.at(last, part.user, part.seconds)
        day, left = calendar.day(now), np.minimum(calendar.day(last), calendar.day(now))
        window = lambda c, days: share(c[day] - c[np.maximum(day - days, 0)])
        seen, liked = part.table(), part.table(rows=part.liked)
        scores = tables.score_all(seen, liked, part)
        liked_month, liked_ever, usual = window(calendar.liked, 30), window(calendar.liked, 999), scores["liked"]
        scores["rising"] = ((usual - usual.min(axis=1, keepdims=True)) * np.sqrt((liked_month + 0.05) / (liked_ever + 0.05))).astype(np.float32)
        place = {f: places(scores[f], seen) for f in SCORES}
        p, m = np.nonzero((np.any([place[f] < 120 for f in PICK], axis=0) | (places(liked_month, seen) < 60)) & (seen == 0))
        week, month, ever = window(calendar.all, 7)[p, m], window(calendar.all, 30)[p, m], window(calendar.all, 999)[p, m]
        returners, since = window(calendar.returners, 999)[p, m], share(calendar.all[day] - calendar.all[left])[p, m]
        arrived = np.argmax(calendar.all > 0, axis=0) - 1
        arrived[calendar.all[-1] == 0] = len(calendar.all)
        columns = [c for f in SCORES for c in (scores[f][p, m], place[f][p, m])] + facts.signals(part, seen, liked, part.fading(3), p, m) + [
            week, month, liked_month[p, m], (month + 0.05) / (ever + 0.05), day[p] - arrived[m], returners,
            window(calendar.returners, 30)[p, m], window(calendar.returners_liked, 999)[p, m], (returners + 0.05) / (ever + 0.05),
            since, (since + 0.05) / (ever + 0.05), ((now - last) / DAY)[p]]
        person.append(p + first)
        movie.append(m)
        signals.append(np.stack([np.asarray(c, np.float32) for c in columns], axis=1))
    return np.concatenate(person), np.concatenate(movie), np.concatenate(signals)


def replay_return(known, number):
    """Goes back to just before each person's last (1), second last (2) or third last (3) return."""
    visit = visits(known)
    last = np.zeros(known.people, int)
    np.maximum.at(last, known.user, visit)
    after = (last[known.user] >= number) & (visit >= last[known.user] - number + 1)
    today = np.full(known.people, np.inf)
    np.minimum.at(today, known.user[after], known.seconds[after])
    return after, today


def replay_days(known, days):
    """Goes back this many days for everybody."""
    when = float(known.seconds.max()) - days * DAY
    return known.seconds >= when, np.full(known.people, when)


def learn_rankers(known, cut):
    """cut(known, rows) returns the known ratings of those rows only."""
    calendar, parts, used = Calendar(known), [], np.zeros(known.people)
    for after, today in [replay_return(known, n) for n in (1, 2, 3)] + [replay_days(known, n) for n in (7, 30)]:
        before = cut(known, ~after)
        favourites = np.zeros((known.people, known.movies), bool)
        favourites[known.user[after & known.liked], known.movie[after & known.liked]] = True
        has_liked = np.bincount(before.user, before.liked, minlength=known.people) > 0
        who = np.flatnonzero(has_liked & favourites.any(axis=1))
        some = select(before, who)
        p, m, x = find(Tables(before), calendar, some, today[who])
        y = favourites[who[p], m]
        keep = (y | (np.random.default_rng(0).random(len(y)) < 0.35)) & (np.bincount(p, y, minlength=len(who)) > 0)[p]
        p = who[p[keep]]
        used[np.unique(p)] += 1
        parts.append((p, x[keep], y[keep].astype(np.int8)))
    person, x, y = (np.concatenate(z) for z in zip(*parts))
    sizes = np.concatenate([np.unique(p, return_counts=True)[1] for p, _, _ in parts])
    data = lgb.Dataset(x, y, group=sizes, weight=1 / used[person], feature_name=SIGNALS, params={"max_bin": 63, "verbose": -1})
    return [lgb.train({**SETTINGS, "seed": seed}, data, 200) for seed in (1, 2, 3)], calendar


def select(known, who):
    """The ratings of these people only, numbered from 0 in the order of `who`."""
    new = np.full(known.people, -1)
    new[who] = np.arange(len(who))
    q = new[known.user] >= 0
    return type(known)(new[known.user[q]], known.movie[q], known.rating[q], known.seconds[q], known.facts[who], known.genres, known.years)


def rank(rankers, found, people, threads=4):
    person, movie, x = found
    return ten_best(person, movie, np.mean([r.predict(x, num_threads=threads) for r in rankers], axis=0), people)


def popular_now(calendar, days=30):
    """For somebody nobody knows yet: the movies liked most in the last 30 days."""
    return np.argsort(-(calendar.liked[-1] - calendar.liked[max(len(calendar.liked) - 1 - days, 0)]), kind="stable")

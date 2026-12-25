"""Step 2, the simple model: learn from the older ratings, then test on each person's newest ratings.

Each person's ratings are put in time order: the first 80% to learn, the next 10% to choose settings,
and the last 10% are hidden until the end. A "favourite" is a movie rated 4 or 5.

Run:  python 2_train_and_test.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import read_ratings
from model import learn_weights, score, similar_movie_weights, top_movies

HERE = Path(__file__).parent
STRENGTHS = (100, 300, 500, 1000)


def main():
    start = time.perf_counter()
    r = read_ratings()
    user, users = pd.factorize(r.user_id, sort=True)
    movie, movies = pd.factorize(r.movie_id, sort=True)
    shape = (len(users), len(movies))
    # Many ratings share the same second, so ties are broken at random (fixed seed).
    order = np.lexsort((np.random.default_rng(2027).random(len(r)), r.seconds, user))
    user, movie, rating, seconds = user[order], movie[order], r.rating.to_numpy()[order], r.seconds.to_numpy()[order]
    count = np.bincount(user)
    place = np.arange(len(user)) - np.r_[0, np.cumsum(count)[:-1]][user]
    tenth = np.maximum(1, np.round(count * 0.1).astype(int))
    test = place >= (count - tenth)[user]
    choose = ~test & (place >= (count - 2 * tenth)[user])
    learn = ~test & ~choose

    def table(rows):
        x = np.zeros(shape, np.float32)
        x[user[rows], movie[rows]] = 1
        return x

    def methods(liked, strength):
        return {"Most popular list": np.tile(liked.sum(axis=0), (shape[0], 1)),
                "Similar movies (cosine)": liked @ similar_movie_weights(liked),
                "Our model (EASE)": liked @ learn_weights(liked, strength)}

    good = rating >= 4
    print(f"{len(r):,} ratings, {shape[0]:,} people, {shape[1]:,} rated movies")
    print(f"learn {learn.sum():,} | choose settings {choose.sum():,} | final test {test.sum():,}\n")

    # 1. Choose the strength on the middle part only.
    liked, seen, hidden = table(learn & good), table(learn), table(choose & good)
    tries = {s: score(top_movies(liked @ learn_weights(liked, s), seen), hidden)[1].mean() for s in STRENGTHS}
    strength = max(tries, key=tries.get)
    print("Strength tried -> favourites found:", {s: f"{100 * v:.1f}%" for s, v in tries.items()}, "| chosen:", strength)

    # 2. The final test, once, on the newest 10%.
    liked, seen, hidden = table(~test & good), table(~test), table(test & good)
    results, found = {}, {}
    print(f"\nFINAL TEST on {int((hidden.sum(axis=1) > 0).sum()):,} people who have a hidden favourite")
    print(f"{'':<26}{'people with a hit':>18}{'favourites found':>18}{'movies ever shown':>19}")
    for name, s in methods(liked, strength).items():
        top = top_movies(s, seen)
        found[name], share = score(top, hidden)
        results[name] = {"hit_rate": float(found[name].mean()), "share_found": float(share.mean()), "movies_shown": len(np.unique(top))}
        print(f"{name:<26}{100 * found[name].mean():>17.1f}%{100 * share.mean():>17.1f}%{results[name]['movies_shown']:>19,}")
    gap = found["Our model (EASE)"].astype(float) - found["Most popular list"]
    rng = np.random.default_rng(1)
    low, high = np.percentile([gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"Our model beats the popular list by {100 * gap.mean():.1f} points (95% range {100 * low:.1f} to {100 * high:.1f})")

    # 3. A harder check: learn only from ratings before one date, and test on everything after it.
    cut = np.quantile(seconds, 0.9)
    before = seconds < cut
    liked, seen, hidden = table(before & good), table(before), table(~before & good)
    known = liked.sum(axis=1) > 0
    print(f"\nONE-DATE CHECK (learn before {pd.Timestamp(cut, unit='s'):%d %b %Y}, test after), {int((hidden[known].sum(axis=1) > 0).sum()):,} people")
    one_date = {}
    for name, s in methods(liked, strength).items():
        hit, share = score(top_movies(s[known], seen[known]), hidden[known])
        one_date[name] = {"hit_rate": float(hit.mean()), "share_found": float(share.mean())}
        print(f"{name:<26}{100 * hit.mean():>17.1f}%{100 * share.mean():>17.1f}%")

    (HERE / "results.json").write_text(json.dumps(
        {"strength": strength, "final_test": results, "one_date_check": one_date, "gain_points": [100 * gap.mean(), 100 * low, 100 * high]},
        indent=1), "utf-8")
    print(f"\nSaved results.json in {time.perf_counter() - start:.0f} seconds")


if __name__ == "__main__":
    main()

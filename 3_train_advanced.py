"""Step 3, the advanced model: find about 240 movies for each person, then rank them.

There are two questions, and each one has its own model and its own test.

TEST 1, "what next in THIS VISIT?" (finders.py). Each person's ratings are cut into tenths, in time order:
  first 60%       | 7th tenth | 8th tenth | 9th tenth | newest tenth
  finders learn   | the ranker learns to put favourites first | hidden until the final test
The finders are built again for every tenth from the ratings before it, so they never see the answers.
TEST 2, "what in a LATER VISIT?" (later_visit.py). Everything is learned before one date and tested on what came after it.

Run:  python 3_train_advanced.py
The first run takes about an hour, because a Transformer has to be learned for every tenth. They are kept in the folder
`work`, so the next run takes about 11 minutes.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import later_visit
import transformer
from common import connect, read_ratings
from finders import SIGNALS, Finders, Known, ten_best
from model import learn_weights, score, top_movies

HERE = Path(__file__).parent
SETTINGS = dict(objective="lambdarank", lambdarank_truncation_level=20, learning_rate=0.06, num_leaves=31, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, seed=1, num_threads=5, verbose=-1)
ROUNDS = 300
ADVANCED = "ADVANCED: find, then rank"
HEADER = f"{'':<34}{'people with a hit':>18}{'favourites found':>18}"


def read_everything():
    """All ratings in time order for each person, the facts about people and movies, and the movie numbers."""
    r = read_ratings()
    user, users = pd.factorize(r.user_id, sort=True)
    movie, movies = pd.factorize(r.movie_id, sort=True)
    order = np.lexsort((np.random.default_rng(2027).random(len(r)), r.seconds, user))                # the same order as step 2
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT mg.movie_id, g.genre_name FROM movie_genres mg JOIN genres g ON g.genre_id = mg.genre_id")
    g = pd.DataFrame(cur.fetchall(), columns=["movie_id", "genre"])
    genres = pd.crosstab(g.movie_id, g.genre).loc[movies].to_numpy(np.float32)
    cur.execute("SELECT movie_id, release_year FROM movies")
    years = pd.DataFrame(cur.fetchall()).set_index(0)[1].loc[movies].to_numpy(np.float32)
    cur.execute("SELECT gender = 'F', age_band, job_code FROM users ORDER BY user_id")
    f = np.array(cur.fetchall(), dtype=float)
    ages = np.unique(f[:, 1])
    facts = np.column_stack([f, 2 * np.searchsorted(ages, f[:, 1]) + f[:, 0]])
    return Known(user[order], movie[order], r.rating.to_numpy()[order], r.seconds.to_numpy()[order], facts, genres, years), movies


def cut(known, rows):
    """A copy with these ratings only. The other ratings are not in it, so nothing that learns from it can see them."""
    return Known(known.user[rows], known.movie[rows], known.rating[rows], known.seconds[rows], known.facts, known.genres, known.years)


def newest_tenths(known):
    """For each rating: 1 = in the person's newest tenth, 2 = the tenth before, and so on."""
    count = np.bincount(known.user, minlength=known.people)
    from_end = np.cumsum(count)[known.user] - 1 - np.arange(len(known.user))
    return from_end // np.maximum(1, np.round(count * 0.1).astype(int))[known.user] + 1


def learn_and_find(known, name):
    finders = Finders(known, transformer.learn(known, name))
    return finders, finders.find(known)


def training_rows(found, answers, seed=0, keep=0.35):
    """Every favourite and 35% of the other movies, for people who have a favourite to find."""
    person, movie, x = found
    y = answers[person, movie]
    has = np.bincount(person, y, minlength=len(answers)) > 0
    q = has[person] & ((y > 0) | (np.random.default_rng(seed).random(len(y)) < keep))
    return x[q], y[q].astype(np.int8), np.unique(person[q], return_counts=True)[1]


def train(parts):
    x, y, sizes = (np.concatenate(z) for z in zip(*parts))
    return lgb.train(SETTINGS, lgb.Dataset(x, y, group=sizes, feature_name=SIGNALS), ROUNDS)


def simple_models(known):
    seen, liked = known.table(), known.table(rows=known.liked)
    return {"Most popular list": top_movies(np.tile(liked.sum(axis=0), (known.people, 1)), seen),
            "Simple model (EASE)": top_movies(liked @ learn_weights(liked, 500), seen)}


def test(title, tops, hidden, who=slice(None)):
    """Prints the table and the gain over both simple ways, with a 95% range."""
    print(f"\n{title}\n{HEADER}")
    results, hits, random = {}, {}, np.random.default_rng(1)
    for name, top in tops.items():
        hit, share = score(top[who], hidden[who])
        hits[name] = hit.astype(float)
        results[name] = {"hit_rate": float(hit.mean()), "share_found": float(share.mean()), "people": len(hit)}
        print(f"{name:<34}{100 * hit.mean():>17.1f}%{100 * share.mean():>17.1f}%", flush=True)
    for other in ("Most popular list", "Simple model (EASE)"):
        gap = hits[ADVANCED] - hits[other]
        low, high = np.percentile([gap[random.integers(0, len(gap), len(gap))].mean() for _ in range(2000)], [2.5, 97.5])
        results[f"gain over {other}"] = [100 * gap.mean(), 100 * low, 100 * high]
        print(f"  gain over {other}: {100 * gap.mean():.1f} points (95% range {100 * low:.1f} to {100 * high:.1f})")
    return results


def same_when_hidden_change(known, hidden_rows):
    """Leak check: swap every hidden movie for a random one. What the models learn from must stay exactly the same."""
    fake = np.where(hidden_rows, np.random.default_rng(1).integers(0, known.movies, len(known.movie)), known.movie)
    a, b = cut(known, ~hidden_rows), cut(Known(known.user, fake, known.rating, known.seconds, known.facts, known.genres, known.years), ~hidden_rows)
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("user", "movie", "rating", "seconds"))


def main():
    start = time.perf_counter()
    everything, movies = read_everything()
    people, results = everything.people, {"rounds": ROUNDS}

    # 1. The ranker learns on the 7th, 8th and 9th tenth.
    tenth, parts = newest_tenths(everything), []
    for t in (4, 3, 2):
        found = learn_and_find(cut(everything, tenth > t), f"before_tenth_{t}")[1]
        answers = cut(everything, tenth == t)
        answers = answers.table(rows=answers.liked)
        parts.append(training_rows(found, answers))
        print(f"Tenth {t}: {len(found[0]) / people:.0f} movies per person, {100 * answers[found[0], found[1]].sum() / answers.sum():.0f}% of the hidden favourites are in them", flush=True)
    ranker = train(parts)

    # 2. The final test, on the newest tenth.
    past, hidden = cut(everything, tenth > 1), cut(everything, tenth == 1)
    hidden = hidden.table(rows=hidden.liked)
    found = learn_and_find(past, "before_tenth_1")[1]
    best = ten_best(found[0], found[1], ranker.predict(found[2]), people)
    results["this visit"] = test("TEST 1, THIS VISIT: the newest tenth of each person", {**simple_models(past), ADVANCED: best}, hidden)
    np.save(transformer.FOLDER / "top10_this_visit.npy", best)

    # 3. The test for later visits: learn before one date, test on what came after it.
    date = np.quantile(everything.seconds, 0.9)
    past, future = cut(everything, everything.seconds < date), cut(everything, everything.seconds >= date)
    rankers, calendar = later_visit.learn_rankers(past, cut)
    today = np.full(people, float(past.seconds.max()))
    best = later_visit.rank(rankers, later_visit.find(later_visit.Tables(past), calendar, past, today), people)
    unknown = np.bincount(past.user, minlength=people) == 0
    best[unknown] = later_visit.popular_now(calendar)[:10]
    known = np.bincount(past.user, past.liked, minlength=people) > 0
    results["later visit"] = test(f"TEST 2, A LATER VISIT (learn before {pd.Timestamp(date, unit='s'):%d %b %Y})",
                                  {**simple_models(past), ADVANCED: best}, future.table(rows=future.liked), known)
    np.save(transformer.FOLDER / "top10_later_visit.npy", best)

    # 4. Leak check for both tests.
    ok = same_when_hidden_change(everything, tenth == 1) and same_when_hidden_change(everything, everything.seconds >= date)
    results["leak_check_passed"] = bool(ok)
    print("\nLeak check (hidden movies swapped for random ones):", "PASS, the models learn from exactly the same ratings" if ok else "FAIL")

    # 5. The models for the web page also learn from the newest ratings.
    train(parts[1:] + [training_rows(found, hidden)]).save_model(HERE / "ranker_this_visit.txt")
    del parts, found, rankers, calendar
    finders = Finders(everything, transformer.learn(everything, "everything"))
    rankers, calendar = later_visit.learn_rankers(everything, cut)
    for n, r in enumerate(rankers, 1):
        r.save_model(HERE / f"ranker_later_visit_{n}.txt")
    tables, facts = later_visit.Tables(everything, finders.weights), finders.facts
    np.savez(HERE / "model.npz", movies=movies, normal_day=date, **{"fact_" + k: v for k, v in vars(facts).items()},
             **{"t_" + k: v for k, v in finders.transformer.items()}, **{"calendar_" + k: v for k, v in vars(calendar).items()},
             **{"w_" + k: v.astype(np.float32) for k, v in {**finders.weights, **tables.weights}.items()})
    (HERE / "results_advanced.json").write_text(json.dumps(results, indent=1), "utf-8")
    print(f"\nSaved the rankers, model.npz and results_advanced.json in {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    sys.exit(main())

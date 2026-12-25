"""Step 4: the web page and the REST API. It uses the advanced models from step 3. PyTorch is not needed here.

Run:  python 4_app.py     then open http://127.0.0.1:5050
"""
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one processor for each request, so that requests don't slow each other down

import lightgbm as lgb
import numpy as np
from flask import Flask, abort, jsonify, make_response, render_template, request

import later_visit
from common import connection_pool
from finders import Finders, Known, MovieFacts, ten_best

HERE = Path(__file__).parent


def restored(kind, **values):
    """An object of this class with the values that step 3 saved, without learning them again."""
    thing = kind.__new__(kind)
    vars(thing).update(values)
    return thing


with np.load(HERE / "model.npz") as saved:
    part = lambda name: {k[len(name):]: saved[k] for k in saved.files if k.startswith(name)}
    MOVIE_IDS, NORMAL_DAY, WEIGHTS = saved["movies"], float(saved["normal_day"]), part("w_")
    FACTS_OF_MOVIES, CALENDAR = restored(MovieFacts, **part("fact_")), restored(later_visit.Calendar, **part("calendar_"))
    FINDERS = restored(Finders, facts=FACTS_OF_MOVIES, transformer=part("t_"), weights=WEIGHTS)     # what next in this visit?
    TABLES = restored(later_visit.Tables, facts=FACTS_OF_MOVIES, weights=WEIGHTS)                   # what when they come back?
load = lambda name: lgb.Booster(model_file=str(HERE / name))
RANKERS = {"this": [load("ranker_this_visit.txt")], "later": [load(f"ranker_later_visit_{n}.txt") for n in (1, 2, 3)]}
POPULAR = FACTS_OF_MOVIES.liked_times                                  # how many people liked each movie
COLUMN = {int(m): i for i, m in enumerate(MOVIE_IDS)}


CONNECTIONS = 16
POOL = connection_pool(CONNECTIONS)
FREE = threading.BoundedSemaphore(CONNECTIONS)         # when all are busy, the next request waits its turn


def query(sql, values=()):
    with FREE:
        db = POOL.get_connection()
        try:
            cur = db.cursor(dictionary=True)
            cur.execute(sql, values)
            return cur.fetchall()
        finally:
            db.close()                                 # gives the connection back to the pool


MOVIES = {m["movie_id"]: m for m in query(
    """SELECT m.movie_id, m.title, m.release_year AS year, GROUP_CONCAT(g.genre_name ORDER BY g.genre_name SEPARATOR ', ') AS genres
       FROM movies m JOIN movie_genres mg ON mg.movie_id = m.movie_id JOIN genres g ON g.genre_id = mg.genre_id
       GROUP BY m.movie_id, m.title, m.release_year""")}
app = Flask(__name__)


def person_facts():
    """is_female, age, job and age-and-gender group of every person, prepared once, the same way as in step 3."""
    rows = query("SELECT user_id, gender = 'F' AS f, age_band AS a, job_code AS j FROM users")
    ages = sorted({r["a"] for r in rows})
    return {r["user_id"]: (r["f"], r["a"], r["j"], 2 * ages.index(r["a"]) + r["f"]) for r in rows}


FACTS = person_facts()
NEW_PERSON = (np.nan, np.nan, np.nan, -1)


def recommend(movies, ratings, visit, seconds=None, facts=NEW_PERSON):
    """Ten movies for someone who rated these movies, oldest first. With no movies, the most popular ones are shown.

    A later visit is one day after the person's last rating. A new person has no dates, so their movies are placed 10 seconds
    apart on a normal busy day of the site."""
    if not movies:
        return [{**MOVIES[int(MOVIE_IDS[c])], "because_you_liked": None} for c in np.argsort(-POPULAR)[:10]], len(MOVIE_IDS)
    columns, ratings = np.array([COLUMN[m] for m in movies]), np.array(ratings)
    seconds = NORMAL_DAY + 10 * np.arange(len(movies)) if seconds is None else np.array(seconds)
    known = Known(np.zeros(len(columns), int), columns, ratings, seconds, np.array([facts], dtype=float), FACTS_OF_MOVIES.genres, FACTS_OF_MOVIES.years)
    person, found, signals = (FINDERS.find(known) if visit == "this" else                                   # stage 1
                              later_visit.find(TABLES, CALENDAR, known, seconds[-1:] + later_visit.DAY))
    score = np.mean([r.predict(signals, num_threads=1) for r in RANKERS[visit]], axis=0)                    # stage 2
    top = ten_best(person, found, score, 1)[0]
    liked, answer = columns[ratings >= 4], []
    for c in top:
        # The reason shown is the liked movie that added the most to this movie's score.
        why = MOVIES[int(MOVIE_IDS[liked[np.argmax(FINDERS.weights["liked"][liked, c])]])]["title"] if len(liked) else None
        answer.append({**MOVIES[int(MOVIE_IDS[c])], "because_you_liked": why})
    return answer, len(found)


def asked_visit():
    visit = request.args.get("visit", "this")
    if visit not in RANKERS:
        abort(make_response(jsonify(error="visit must be this or later"), 400))
    return visit


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/movies")
def find_movies():
    """Every word must be in the title, in any order: "the matrix" has to find "Matrix, The". Exact phrases come first."""
    words = request.args.get("search", "").lower().split()
    found = [m for m in MOVIES.values() if words and all(w in m["title"].lower() for w in words) and m["movie_id"] in COLUMN]
    return jsonify(sorted(found, key=lambda m: (" ".join(words) not in m["title"].lower(), -POPULAR[COLUMN[m["movie_id"]]]))[:8])


@app.get("/api/users/<int:user_id>/recommendations")
def for_user(user_id):
    """For example /api/users/25/recommendations?visit=later"""
    start, visit = time.perf_counter(), asked_visit()
    rows = query("""SELECT movie_id, rating, TIMESTAMPDIFF(SECOND, '1970-01-01', rated_at) AS seconds
                    FROM ratings WHERE user_id = %s ORDER BY rated_at, movie_id""", (user_id,))
    if not rows:
        return jsonify(error="There is no user with this number. Use 1 to 6040."), 404
    answer, compared = recommend([r["movie_id"] for r in rows], [r["rating"] for r in rows], visit, [r["seconds"] for r in rows], FACTS[user_id])
    liked = [MOVIES[r["movie_id"]] for r in reversed(rows) if r["rating"] >= 4][:6]
    return jsonify(user_id=user_id, rated=len(rows), liked=liked, recommendations=answer, compared=compared,
                   milliseconds=round(1000 * (time.perf_counter() - start), 1))


@app.get("/api/recommendations")
def for_movies():
    """For a new person: /api/recommendations?movies=1,260,1196&visit=this"""
    start, visit = time.perf_counter(), asked_visit()
    try:
        liked = list(dict.fromkeys(int(x) for x in request.args.get("movies", "").split(",") if x.strip()))[:50]
    except ValueError:
        return jsonify(error="movies must be numbers, for example movies=1,260"), 400
    unknown = [m for m in liked if m not in COLUMN]
    if unknown:
        return jsonify(error=f"No rated movie has this number: {unknown}"), 404
    answer, compared = recommend(liked, [5] * len(liked), visit)
    return jsonify(recommendations=answer, compared=compared, milliseconds=round(1000 * (time.perf_counter() - start), 1))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, threaded=True)

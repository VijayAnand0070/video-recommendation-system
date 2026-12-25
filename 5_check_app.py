"""Step 5: check the running API and measure its speed. Start 4_app.py first.

Run:  python 5_check_app.py
"""
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import connect

BASE = "http://127.0.0.1:5050"


def get(path):
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(BASE + path, timeout=20) as r:
            code, body = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        code, body = e.code, json.load(e)
    return code, body, 1000 * (time.perf_counter() - start)


def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    return ok


db = connect()
cur = db.cursor()
rng = random.Random(2027)
people = rng.sample(range(1, 6041), 200)
answers = {u: get(f"/api/users/{u}/recommendations")[1]["recommendations"] for u in people}
seen_again = 0
for u in people:
    cur.execute("SELECT movie_id FROM ratings WHERE user_id = %s", (u,))
    seen_again += len({m for m, in cur.fetchall()} & {m["movie_id"] for m in answers[u]})
picked = get("/api/recommendations?movies=1,260,1196")[1]["recommendations"]
ok = [
    check("200 people each get 10 different movies", all(len({m["movie_id"] for m in a}) == 10 for a in answers.values())),
    check("nobody is shown a movie they already rated", seen_again == 0),
    check("different people get different lists", len({tuple(m["movie_id"] for m in a) for a in answers.values()}) > 190),
    check("a new person who picks 3 movies gets 10 others", len(picked) == 10 and not {1, 260, 1196} & {m["movie_id"] for m in picked}),
    check("a new person who picks nothing gets the popular list", len(get("/api/recommendations")[1]["recommendations"]) == 10),
    check("the next visit gives a different list for most people", sum(get(f"/api/users/{u}/recommendations?visit=later")[1]["recommendations"] != answers[u] for u in people[:50]) > 40),
    check("a wrong visit gives a clear 400", get("/api/users/1/recommendations?visit=never")[0] == 400),
    check("a movie picked twice counts once", get("/api/recommendations?movies=1,1,260,1196")[1]["recommendations"] == picked),
    check("the search finds a movie, also with the words in another order",
          all(get(f"/api/movies?search={text}")[1][0]["title"] == "Matrix, The" for text in ("matrix", "the%20matrix"))),
    check("an unknown person gives a clear 404", get("/api/users/999999/recommendations")[0] == 404),
    check("an unknown movie gives a clear 404", get("/api/recommendations?movies=999999")[0] == 404),
    check("letters instead of numbers give a clear 400", get("/api/recommendations?movies=abc")[0] == 400),
]
one = [get(f"/api/users/{u}/recommendations")[2] for u in people]
print(f"\nOne person at a time: median {statistics.median(one):.0f} ms, 95% under {sorted(one)[189]:.0f} ms")
many = [f"/api/users/{rng.randint(1, 6040)}/recommendations" for _ in range(1000)]
start = time.perf_counter()
with ThreadPoolExecutor(20) as pool:
    done = list(pool.map(get, many))
took = time.perf_counter() - start
times = sorted(d[2] for d in done)
print(f"20 people at once: {len(done) / took:.0f} requests a second, 95% under {times[949]:.0f} ms, errors {sum(d[0] != 200 for d in done)}")
print("ALL CHECKS PASSED" if all(ok) else "SOME CHECKS FAILED")

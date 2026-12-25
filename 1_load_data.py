"""Step 1 (ETL): read the MovieLens files, check every row, load the good rows into MySQL.

Run:  python 1_load_data.py
"""
import time
from pathlib import Path

import pandas as pd

from common import DATABASE, connect

HERE = Path(__file__).parent
DATA = HERE / "data"


def read(name, columns):
    return pd.read_csv(DATA / name, sep="::", engine="python", names=columns, encoding="latin-1")


def read_ratings():
    # The rating file only holds numbers, so the fast reader can be used: "::" gives one empty column in between.
    return pd.read_csv(DATA / "ratings.dat", sep=":", header=None, usecols=[0, 2, 4, 6]).set_axis(
        ["user_id", "movie_id", "rating", "seconds"], axis=1)


def check(users, movies, ratings):
    """Returns the good ratings and how many rows failed each check."""
    bad = pd.DataFrame({
        "missing value": ratings.isna().any(axis=1),
        "rating not 1 to 5": ~ratings.rating.between(1, 5),
        "unknown user": ~ratings.user_id.isin(users.user_id),
        "unknown movie": ~ratings.movie_id.isin(movies.movie_id),
        "same user and movie twice": ratings.duplicated(["user_id", "movie_id"]),
    })
    return ratings[~bad.any(axis=1)], bad.sum()


def insert(cursor, table, frame, size=20_000):
    marks = ", ".join(["%s"] * frame.shape[1])
    rows = list(frame.astype(object).itertuples(index=False, name=None))
    for i in range(0, len(rows), size):
        cursor.executemany(f"INSERT INTO {table} ({', '.join(frame.columns)}) VALUES ({marks})", rows[i:i + size])


def main():
    start = time.perf_counter()
    users = read("users.dat", ["user_id", "gender", "age_band", "job_code", "zip"]).drop(columns="zip")
    movies = read("movies.dat", ["movie_id", "title", "genres"])
    ratings = read_ratings()

    # Transform: "Toy Story (1995)" becomes a title and a year, and "Animation|Comedy" becomes two rows.
    parts = movies.title.str.extract(r"^(.*?)\s*\((\d{4})\)$")
    assert parts.notna().all().all(), "a movie has no year"
    movies["title"], movies["release_year"] = parts[0], parts[1].astype(int)
    long = movies[["movie_id", "genres"]].assign(genre_name=movies.genres.str.split("|")).explode("genre_name")
    genres = pd.DataFrame({"genre_name": sorted(long.genre_name.unique())})
    genres.insert(0, "genre_id", range(1, len(genres) + 1))
    movie_genres = long.merge(genres, on="genre_name")[["movie_id", "genre_id"]]
    good, failed = check(users, movies, ratings)
    good = good.assign(rated_at=pd.to_datetime(good.seconds, unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")).drop(columns="seconds")
    print(f"Read and checked {len(ratings):,} ratings. Rows rejected: {len(ratings) - len(good):,}")
    print(failed.to_string())

    db = connect(None)
    cur = db.cursor()
    cur.execute(f"DROP DATABASE IF EXISTS {DATABASE}")
    cur.execute(f"CREATE DATABASE {DATABASE} CHARACTER SET utf8mb4")
    cur.execute(f"USE {DATABASE}")
    sql = "\n".join(x for x in (HERE / "schema.sql").read_text("utf-8").splitlines() if not x.startswith("--"))
    for statement in filter(str.strip, sql.split(";")):
        cur.execute(statement)
    tables = {"users": users, "movies": movies[["movie_id", "title", "release_year"]], "genres": genres,
              "movie_genres": movie_genres, "ratings": good}
    for name, frame in tables.items():             # all rows are saved together, or none are
        insert(cur, name, frame)
    for name, frame in tables.items():
        cur.execute(f"SELECT COUNT(*) FROM {name}")
        count = cur.fetchone()[0]
        assert count == len(frame), f"{name}: {count} rows in MySQL but {len(frame)} expected"
        print(f"  {name:<14}{count:>10,} rows  OK")
    db.commit()
    print(f"Finished in {time.perf_counter() - start:.1f} seconds")


if __name__ == "__main__":
    main()

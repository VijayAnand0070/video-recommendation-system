"""Shared settings: how every step connects to MySQL."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "E:/MySQL/pylib")            # only used on my laptop, other computers use the installed one
import mysql.connector                           # noqa: E402
from mysql.connector.pooling import MySQLConnectionPool  # noqa: E402

DATABASE = "movie_recommender"


def settings(database=DATABASE):
    """127.0.0.1, root and no password unless the MYSQL_* settings say otherwise."""
    return dict(host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                user=os.getenv("MYSQL_USER", "root"), password=os.getenv("MYSQL_PASSWORD", ""), database=database)


def connect(database=DATABASE):
    return mysql.connector.connect(**settings(database))


def connection_pool(size):
    """Opening a connection is slow, so the web page keeps `size` of them open and reuses them."""
    return MySQLConnectionPool(pool_size=size, pool_name="web", **settings())


def read_ratings():
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT user_id, movie_id, rating, TIMESTAMPDIFF(SECOND, '1970-01-01', rated_at) FROM ratings")
    return pd.DataFrame(np.array(cur.fetchall(), dtype=np.int64), columns=["user_id", "movie_id", "rating", "seconds"])

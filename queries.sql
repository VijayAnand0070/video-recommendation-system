-- SQL practice on 1,000,209 real ratings. Open this file in MySQL Workbench after step 1.
USE movie_recommender;

-- 1. How many rows are in each table?
SELECT 'users' AS table_name, COUNT(*) AS row_count FROM users
UNION ALL SELECT 'movies', COUNT(*) FROM movies
UNION ALL SELECT 'genres', COUNT(*) FROM genres
UNION ALL SELECT 'movie_genres', COUNT(*) FROM movie_genres
UNION ALL SELECT 'ratings', COUNT(*) FROM ratings;

-- 2. Which 10 movies have the best average, counting only movies with 500 ratings or more? (JOIN, GROUP BY, HAVING)
SELECT m.title, COUNT(*) AS ratings, ROUND(AVG(r.rating), 2) AS average_rating
FROM ratings r JOIN movies m ON m.movie_id = r.movie_id
GROUP BY m.movie_id, m.title
HAVING COUNT(*) >= 500
ORDER BY average_rating DESC, ratings DESC
LIMIT 10;

-- 3. What are the 2 most rated movies in each genre? (CTE with the ROW_NUMBER window function)
WITH counts AS (
  SELECT movie_id, COUNT(*) AS ratings FROM ratings GROUP BY movie_id
), ranked AS (
  SELECT g.genre_name, m.title, c.ratings,
         ROW_NUMBER() OVER (PARTITION BY g.genre_name ORDER BY c.ratings DESC, m.movie_id) AS place
  FROM counts c
  JOIN movies m ON m.movie_id = c.movie_id
  JOIN movie_genres mg ON mg.movie_id = m.movie_id
  JOIN genres g ON g.genre_id = mg.genre_id
)
SELECT genre_name, place, title, ratings FROM ranked WHERE place <= 2 ORDER BY genre_name, place;

-- 4. How many ratings came in each month, and how did that change? (LAG window function)
WITH monthly AS (
  SELECT DATE_FORMAT(rated_at, '%Y-%m') AS month, COUNT(*) AS ratings FROM ratings GROUP BY month
)
SELECT month, ratings, ratings - LAG(ratings) OVER (ORDER BY month) AS change_from_last_month
FROM monthly ORDER BY month LIMIT 12;

-- 5. People who liked The Matrix (2571) also liked... (self join: the idea behind the recommender)
SELECT m.title, COUNT(*) AS people
FROM ratings a
JOIN ratings b ON b.user_id = a.user_id AND b.rating >= 4 AND b.movie_id <> a.movie_id
JOIN movies m ON m.movie_id = b.movie_id
WHERE a.movie_id = 2571 AND a.rating >= 4
GROUP BY m.movie_id, m.title
ORDER BY people DESC
LIMIT 5;

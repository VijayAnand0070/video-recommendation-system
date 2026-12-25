-- 5 linked tables. Every rating must belong to a real user and a real movie.
CREATE TABLE users (
  user_id  INT PRIMARY KEY,
  gender   CHAR(1) NOT NULL,
  age_band TINYINT NOT NULL,
  job_code TINYINT NOT NULL
);
CREATE TABLE movies (
  movie_id     INT PRIMARY KEY,
  title        VARCHAR(120) NOT NULL,
  release_year SMALLINT NOT NULL
);
CREATE TABLE genres (
  genre_id   TINYINT AUTO_INCREMENT PRIMARY KEY,
  genre_name VARCHAR(20) NOT NULL UNIQUE
);
-- One movie can have many genres, and one genre has many movies.
CREATE TABLE movie_genres (
  movie_id INT NOT NULL,
  genre_id TINYINT NOT NULL,
  PRIMARY KEY (movie_id, genre_id),
  FOREIGN KEY (movie_id) REFERENCES movies (movie_id),
  FOREIGN KEY (genre_id) REFERENCES genres (genre_id)
);
CREATE TABLE ratings (
  user_id  INT NOT NULL,
  movie_id INT NOT NULL,
  rating   TINYINT NOT NULL,
  rated_at DATETIME NOT NULL,
  PRIMARY KEY (user_id, movie_id),
  FOREIGN KEY (user_id) REFERENCES users (user_id),
  FOREIGN KEY (movie_id) REFERENCES movies (movie_id),
  CHECK (rating BETWEEN 1 AND 5)
);

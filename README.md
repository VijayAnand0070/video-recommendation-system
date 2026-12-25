# Video Recommendation System

Suggests 10 movies to a person. It learns from **1,000,209 real ratings** by 6,040 people (MovieLens 1M).
It has two stages, the design used by large video sites: **find** about 240 good movies, then **rank** them.

**65% of people got at least one hidden favourite in their 10 movies, compared with 27% for a "most popular" list.**

[![Watch the one-minute demo](demo/poster.jpg)](https://vijayanand0070.github.io/video-recommendation-system/demo/)

Click the picture to watch the one-minute demo, or open the [video file](demo/demo.mp4). It has captions and no sound.

Built with Python, PyTorch, LightGBM, MySQL and Flask.

## How to run it
You need Python 3.13 and MySQL 8. The ratings and the trained models are not in this repository, so the first run makes them.

1. Install the packages: `pip install -r requirements.txt`
2. Download `ml-1m.zip` from https://grouplens.org/datasets/movielens/1m/ and put `users.dat`, `movies.dat` and `ratings.dat` in a folder named `data`.
3. Start MySQL. The code uses `127.0.0.1`, port 3306 and the user `root` with no password. To change that, set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER` and `MYSQL_PASSWORD`.
4. Load the data: `python 1_load_data.py`. It creates the database `movie_recommender`, and replaces it if it already exists.
5. Train the models: `python 2_train_and_test.py`, then `python 3_train_advanced.py`. The second one takes about an hour the first time, because it learns 5 Transformers. They are kept in the folder `work`, so later runs take about 11 minutes.
6. Start the web page: `python 4_app.py`, or double-click `Start_Web_Page.cmd` on Windows. Open http://127.0.0.1:5050
7. To test it, keep the page running and run `python 5_check_app.py`.

## What each file does
| File | Job |
|---|---|
| `schema.sql`, `1_load_data.py` | ETL: reads the raw files, runs 5 checks on every rating, loads 5 linked MySQL tables |
| `model.py`, `2_train_and_test.py` | The simple model and its test |
| `finders.py` | "This visit": the finders and the 30 signals |
| `ahead.py` | The finders *near* and *far*: regression that knows the order of the movies |
| `transformer.py`, `reader.py` | The finder *sequence*: a small Transformer. The first file learns (PyTorch), the second one reads (NumPy) |
| `later_visit.py` | "A later visit": its own finders, 48 signals and rankers |
| `3_train_advanced.py` | Trains everything, both final tests and the leak check |
| `4_app.py`, `templates/index.html` | Flask REST API and web page |
| `5_check_app.py` | 12 checks and a speed test |
| `queries.sql` | 5 example SQL queries |
| `demo` | The demo video and a page that explains the project |

## How it works
**Stage 1, find.** Four finders each pick 120 movies:
- *liked*: people who liked the same movies also liked this one
- *near*: what people usually like in their next few movies
- *far*: the same, but looking further ahead
- *sequence*: a small Transformer reads the last 150 movies in order, with each rating and the pause before it, and guesses what comes next

**Stage 2, rank.** LightGBM orders them with 30 signals: 7 scores and places (the 4 finders and 3 simpler ones), and 16 facts about the movie and the person.

**A later visit** is a different question, so it has its own model. It learns from each person's own returns after a break of a day or more, and from what is popular that month.

## Results on this laptop, 23 December 2026
The number is the share of people who got at least one hidden favourite in their 10 movies. A favourite is a movie rated 4 or 5.

| Method | This visit (5,785 people) | A later visit (1,157 people) |
|---|---|---|
| Most popular list | 27.2% | 63.4% |
| Simple model (EASE) | 42.2% | 69.7% |
| First advanced version | 60.5% | 77.0% |
| **This version** | **65.0%** | **78.5%** |
| Gain over the popular list | 37.8 points (36.3 to 39.3) | 15.0 points (12.5 to 17.7) |
| Gain over the first version | 4.4 points (3.4 to 5.5) | 1.5 points (-0.3 to 3.2) |

- **This visit:** each person's newest 10% of ratings are hidden. Half of them were made within 5 minutes of the last known one.
- **A later visit:** everything is learned before 29 December 2000 and tested on what came after. These people have more hidden favourites, so all the numbers are higher. Compare numbers inside a column only.
- **The gain on later visits is not proven.** Its range includes zero, so it could be luck.
- **A second run** with the code in this folder gives 65.1% and 78.6%. Small rounding differences change a few suggestions.
- **No leaks:** every model gets a copy of the ratings with the hidden ones cut out, so it can't see them. A small check confirms that swapping the hidden movies changes nothing in that copy.
- **Speed:** about 30 ms for a full web request, and about 60 requests a second with 20 people at once, with no errors.

## How this version was chosen
All choices were made on older ratings (the tenth before the newest one, and five earlier dates). The rule for choosing was written down first, and then the final test was run once.
What each new part added there, for this visit:

| Version | People with a hit |
|---|---|
| First advanced version | 62.4% |
| With *near* and *far* | 66.1% |
| With *near*, *far* and *sequence* | 67.9% to 68.2% |

- About 30 other changes to the ranker were tried. None gave a clear gain, so they were left out.
- A version with 44 signals was 0.4 points better. That could be luck, so the simpler one with 30 signals was kept.
- Both final tests had been used before. The first one had tested the simple models and the first advanced version, and the second one had been used three times. A test that is used again is a little less strict each time.

## What went wrong, and how it was fixed
The first advanced model was trained only on "what next in this visit". On later visits it got **64.6%, worse than the simple model's 69.7%**.
So later visits got their own model, trained on what people liked after a break of a day or more.

## Questions and answers
- **Why two stages?** Checking every movie with a heavy model is slow. A quick step finds about 240, and the careful step ranks only those.
- **What is EASE?** Ridge regression, which is linear regression with a brake against overfitting. For every movie it learns weights from the other movies people liked.
- **What does the Transformer do?** It looks back at the person's movies and decides which of them matter most for the next one. A newer movie usually matters more, but not always.
- **Why not only the Transformer?** Alone it got 62.1% on older ratings. Together with the other finders and the ranker it got about 68%.
- **What is a ranker?** LightGBM with the LambdaRank goal. It learns to put favourites above the other movies in one person's list.
- **How do you know there is no leak?** The models get a copy of the ratings with the hidden ones cut out. Swapping the hidden movies changes nothing in that copy.
- **What was the hardest part?** A good test score in one situation did not carry over to another. See "What went wrong".
- **What is weak?** The data is from 2000 to 2003. People often rated movies in the order the site listed them, which makes "this visit" easier to guess. A new movie with no ratings can't be suggested.
- **What about a new person?** They pick a few movies and get suggestions at once. With no choice made, they see the popular list.

## Rules for the data
MovieLens 1M belongs to GroupLens Research, University of Minnesota. It is for research and learning, not for business use. Do not upload the `data` folder anywhere.
Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19. https://doi.org/10.1145/2827872
Simple model: Harald Steck. 2019. Embarrassingly Shallow Autoencoders for Sparse Data. WWW 2019.
Transformer: Wang-Cheng Kang and Julian McAuley. 2018. Self-Attentive Sequential Recommendation. ICDM 2018.

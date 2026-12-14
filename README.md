# Movie Rating Prediction

A collaborative-filtering baseline that predicts a held-out MovieLens 100K rating using user and movie identifiers.

## Features
- Loads MovieLens 100K ratings
- Reproducible train/test split
- One-hot encoding for user/movie IDs
- Ridge regression pipeline
- MAE and RMSE evaluation
- Actual-vs-predicted diagnostic plot

## Dataset
Download the official [MovieLens 100K dataset](https://grouplens.org/datasets/movielens/100k/) and place `u.data` at `Dataset/ml-100k/u.data`. The dataset is not included in this repository.

## Setup and run
```bash
pip install -r requirements.txt
python movie_rating_prediction.py --data-dir Dataset/ml-100k
```

## Project structure
- `movie_rating_prediction.py` — data loading, model pipeline and evaluation
- `requirements.txt` — dependencies
- `DATASET_SOURCE.txt` — dataset instructions
- `ARCHITECTURE.md` — workflow diagram

## Limitations
This is an educational collaborative-filtering baseline. The random split includes known users/items in both partitions and does not measure cold-start performance. It does not use movie genres, descriptions or user demographics.

from sklearn.neighbors import NearestNeighbors
import pandas as pd
import numpy as np

# --- Filter data for significance ---
user_counts = ratings['user_id'].value_counts()
book_counts = ratings['isbn'].value_counts()

ratings_f = ratings[
    ratings['user_id'].isin(user_counts[user_counts >= 200].index) &
    ratings['isbn'].isin(book_counts[book_counts >= 100].index)
]

# --- Create user–book matrix ---
book_user_mat = ratings_f.pivot_table(
    index='isbn',
    columns='user_id',
    values='rating'
).fillna(0)

# Map ISBN to book titles
isbn_to_title = books.set_index('isbn')['title'].to_dict()
title_to_isbn = {v: k for k, v in isbn_to_title.items()}

# --- Train KNN model ---
model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(book_user_mat.values)

# --- Recommendation function ---
def get_recommends(book_title):
    if book_title not in title_to_isbn:
        return None

    isbn = title_to_isbn[book_title]
    idx = book_user_mat.index.get_loc(isbn)

    distances, indices = model.kneighbors(
        book_user_mat.iloc[idx].values.reshape(1, -1),
        n_neighbors=6
    )

    recs = []
    for dist, i in zip(distances[0][1:], indices[0][1:]):
        rec_isbn = book_user_mat.index[i]
        recs.append([isbn_to_title[rec_isbn], float(dist)])

    return [book_title, recs]

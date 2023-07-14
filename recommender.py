import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.user_item_matrix = None
    
    def load_data(self, movies_path, ratings_path):
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)
    
    def create_matrix(self):
        self.user_item_matrix = self.ratings.pivot(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
    def get_similar_movies(self, movie_id, top_n=5):
        movie_idx = self.movies[self.movies['movieId'] == movie_id].index[0]
        movie_ratings = self.user_item_matrix.iloc[movie_idx].values.reshape(1, -1)
        similarities = cosine_similarity(movie_ratings, self.user_item_matrix)[0]
        similar_indices = np.argsort(similarities)[::-1][:top_n+1]
        return self.movies.iloc[similar_indices][['title', 'genres']]

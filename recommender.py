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
    def get_recommendations_for_user(self, user_id, top_n=10):
        user_ratings = self.user_item_matrix.loc[user_id].values
        avg_rating = np.mean(user_ratings[user_ratings > 0])
        recommendations = []
        for movie_id in self.user_item_matrix.columns:
            if self.user_item_matrix.loc[user_id, movie_id] == 0:
                similarity = self.get_similar_movies(movie_id, 1)
                recommendations.append({
                    'movieId': movie_id,
                    'predicted_rating': avg_rating
                })
        return sorted(recommendations, key=lambda x: x['predicted_rating'], reverse=True)[:top_n]

from flask import Flask, jsonify
from recommender import MovieRecommender
app = Flask(__name__)
recommender = MovieRecommender()
@app.route('/api/movies/<int:movie_id>/similar')
def similar_movies(movie_id):
    movies = recommender.get_similar_movies(movie_id)
    return jsonify(movies.to_dict())
@app.route('/api/users/<int:user_id>/recommendations')
def user_recommendations(user_id):
    recs = recommender.get_recommendations_for_user(user_id)
    return jsonify(recs)
if __name__ == '__main__':
    app.run(debug=True)

import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# Load preprocessed data (you should prepare and save this in advance)
ratings = pd.read_csv("ratings.csv")  # movieId, userId, rating
movies = pd.read_csv("movies.csv")    # movieId, title

# Build user-item matrix
user_item_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

# Fill NaNs with 0
user_item_matrix_filled = user_item_matrix.fillna(0)

# Compute user similarity
user_similarity = cosine_similarity(user_item_matrix_filled)
user_similarity_df = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

# Function to get recommendations
def get_user_recommendations(user_id, k=10):
    if user_id not in user_similarity_df.index:
        return []

    sim_users = user_similarity_df[user_id].drop(user_id).sort_values(ascending=False)
    top_sim_users = sim_users.head(10).index

    user_ratings = user_item_matrix.loc[user_id]
    unseen_movies = user_ratings[user_ratings.isna()].index

    weighted_scores = {}

    for movie_id in unseen_movies:
        score = 0
        sim_sum = 0
        for sim_user in top_sim_users:
            rating = user_item_matrix.loc[sim_user, movie_id]
            if not pd.isna(rating):
                score += user_similarity_df.loc[user_id, sim_user] * rating
                sim_sum += user_similarity_df.loc[user_id, sim_user]
        if sim_sum != 0:
            weighted_scores[movie_id] = score / sim_sum

    top_movies = sorted(weighted_scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return [movies[movies['movieId'] == movie_id]['title'].values[0] for movie_id, _ in top_movies]

# --- Streamlit UI ---
st.title("🎬 Movie Recommendation System")

user_id = st.number_input("Enter User ID:", min_value=int(user_item_matrix.index.min()), 
                          max_value=int(user_item_matrix.index.max()), value=1, step=1)

k = st.slider("Select number of recommendations (K):", min_value=1, max_value=20, value=10)

if st.button("Get Recommendations"):
    recommendations = get_user_recommendations(user_id, k)
    if recommendations:
        st.subheader(f"Top {k} Recommended Movies for User {user_id}")
        for idx, movie in enumerate(recommendations, 1):
            st.write(f"{idx}. {movie}")
    else:
        st.warning("No recommendations found for this user.")

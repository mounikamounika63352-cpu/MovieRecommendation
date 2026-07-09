import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres to vectors
cv = CountVectorizer()
matrix = cv.fit_transform(movies["genre"])

# Calculate similarity
similarity = cosine_similarity(matrix)

# Streamlit UI
st.title("Movie Recommendation System")

movie = st.selectbox("Select a Movie", movies["title"])

if st.button("Recommend"):
    index = movies[movies["title"] == movie].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    st.subheader("Recommended Movies")

    for i in scores[1:6]:
        st.write(movies.iloc[i[0]].title)

import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches


# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ratings.csv"

ratings = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Total ratings:", len(ratings))
print("Total users:", ratings["userId"].nunique())
print("Total movies:", ratings["movieId"].nunique())


# ==========================================
# 2. CREATE MOVIE-USER MATRIX
# ==========================================

def create_matrix(df):

    user_mapper = {
        uid: i for i, uid in enumerate(df["userId"].unique())
    }

    movie_mapper = {
        mid: i for i, mid in enumerate(df["movieId"].unique())
    }

    movie_inv_mapper = {
        i: mid for mid, i in movie_mapper.items()
    }

    user_index = df["userId"].map(user_mapper)
    movie_index = df["movieId"].map(movie_mapper)

    X = csr_matrix(
        (
            df["rating"],
            (movie_index, user_index)
        ),
        shape=(len(movie_mapper), len(user_mapper))
    )

    return X, movie_mapper, movie_inv_mapper


# ==========================================
# 3. PREPARE RECOMMENDATION DATA
# ==========================================

X, movie_mapper, movie_inv_mapper = create_matrix(ratings)

# Map movie IDs to their titles
movie_titles = (
    ratings[["movieId", "title"]]
    .drop_duplicates("movieId")
    .set_index("movieId")["title"]
    .to_dict()
)

# Store normalized titles for searching
title_lookup = {}

for movie_id, title in movie_titles.items():
    title_lookup.setdefault(title.strip().casefold(), []).append(movie_id)


# ==========================================
# 4. TRAIN RECOMMENDATION MODEL
# ==========================================

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

model.fit(X)

print("Recommendation model trained successfully!")


# ==========================================
# 5. SEARCH MOVIE
# ==========================================

def search_movie(movie_title):

    query = movie_title.strip().casefold()

    if query in title_lookup:
        return title_lookup[query][0]

    # Find possible matching titles
    matches = get_close_matches(
        query,
        title_lookup.keys(),
        n=5,
        cutoff=0.4
    )

    if matches:
        print("\nMovie not found. Did you mean:")

        for match in matches:
            print("-", match)

    return None


# ==========================================
# 6. RECOMMEND SIMILAR MOVIES
# ==========================================

def recommend_similar(movie_title, k=5):

    movie_id = search_movie(movie_title)

    if movie_id is None:
        print("\nPlease try another movie title.")
        return

    movie_idx = movie_mapper[movie_id]

    movie_vec = X[movie_idx]

    # Avoid requesting more neighbors than available
    total_movies = X.shape[0]
    neighbors_count = min(k + 1, total_movies)

    distances, indices = model.kneighbors(
        movie_vec,
        n_neighbors=neighbors_count
    )

    print(f"\nRecommendations for: {movie_titles[movie_id]}")
    print("-" * 55)

    count = 0

    for distance, index in zip(
        distances.flatten(),
        indices.flatten()
    ):

        # Skip the input movie itself
        if index == movie_idx:
            continue

        recommended_id = movie_inv_mapper[index]

        recommended_title = movie_titles[recommended_id]

        similarity = (1 - distance) * 100

        print(
            f"{count + 1}. {recommended_title}"
            f" | Similarity: {similarity:.2f}%"
        )

        count += 1

        if count == k:
            break

    if count == 0:
        print("No similar movies found.")


# ==========================================
# 7. INTERACTIVE USER MENU
# ==========================================

def main():

    print("\n===================================")
    print("     MOVIE RECOMMENDATION SYSTEM")
    print("===================================")

    while True:

        print("\n1. Get Movie Recommendations")
        print("2. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":

            movie = input("\nEnter movie name: ").strip()

            if not movie:
                print("Movie name cannot be empty.")
                continue

            try:
                k = int(
                    input("How many recommendations? (default 5): ")
                    or 5
                )

                if k <= 0:
                    print("Please enter a positive number.")
                    continue

            except ValueError:
                print("Please enter a valid integer.")
                continue

            recommend_similar(movie, k)

        elif choice == "2":

            print("\nThank you for using Movie Recommendation System!")
            break

        else:
            print("\nInvalid choice. Please select 1 or 2.")


# ==========================================
# 8. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()

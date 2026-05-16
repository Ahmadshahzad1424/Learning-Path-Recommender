import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from typing import List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LearningPathRecommender:
    """
    Personalized Learning Path Recommendation System.
    Uses Matrix Factorization (SVD) to suggest courses based on intern-course interaction patterns.
    """
    
    def __init__(self, n_components: int = 10):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.interaction_matrix = None
        self.course_mapping = None
        self.intern_mapping = None

    def create_synthetic_data(self, n_interns: int = 100, n_courses: int = 20) -> pd.DataFrame:
        """
        Generates synthetic intern-course interaction data (scores 1-5).
        """
        np.random.seed(42)
        data = []
        courses = [f"Course_{i}" for i in range(n_courses)]
        
        for intern_id in range(n_interns):
            # Each intern completes 3 to 10 courses
            n_completed = np.random.randint(3, 11)
            completed_courses = np.random.choice(courses, n_completed, replace=False)
            
            for course in completed_courses:
                rating = np.random.randint(3, 6) # Assume mostly positive interactions
                data.append({'intern_id': f"Intern_{intern_id}", 'course_id': course, 'rating': rating})
                
        df = pd.DataFrame(data)
        logger.info(f"Generated {len(df)} interactions between {n_interns} interns and {n_courses} courses.")
        return df

    def fit(self, df: pd.DataFrame):
        """
        Trains the recommendation model.
        """
        # Create Pivot Table
        self.interaction_matrix = df.pivot(index='intern_id', columns='course_id', values='rating').fillna(0)
        
        # Latent Factor Analysis
        matrix_values = self.interaction_matrix.values
        self.svd.fit(matrix_values)
        
        # Item-latent space
        self.item_factors = self.svd.components_.T
        logger.info(f"Model fitted with {self.n_components} latent factors.")

    def recommend(self, intern_id: str, top_n: int = 3) -> List[str]:
        """
        Recommends top N courses for a specific intern.
        """
        if intern_id not in self.interaction_matrix.index:
            return ["Intro to AI", "Professional Communication", "Git Fundamentals"] # Cold start defaults

        intern_index = self.interaction_matrix.index.get_loc(intern_id)
        intern_ratings = self.interaction_matrix.iloc[intern_index].values.reshape(1, -1)
        
        # Predict ratings by transforming to latent space and back
        latent_vector = self.svd.transform(intern_ratings)
        predicted_ratings = self.svd.inverse_transform(latent_vector).flatten()
        
        # Filter out already taken courses
        already_taken = self.interaction_matrix.iloc[intern_index] > 0
        predicted_ratings[already_taken] = -1 # Set to low value
        
        # Get top indices
        top_indices = predicted_ratings.argsort()[::-1][:top_n]
        recommendations = [self.interaction_matrix.columns[i] for i in top_indices]
        
        return recommendations

if __name__ == "__main__":
    recommender = LearningPathRecommender(n_components=5)
    data = recommender.create_synthetic_data()
    recommender.fit(data)
    
    # Test recommendations
    test_intern = "Intern_7"
    recs = recommender.recommend(test_intern)
    
    print(f"\n--- Learning Path Recommendations for {test_intern} ---")
    print(f"Past interactions: {data[data['intern_id'] == test_intern]['course_id'].tolist()}")
    print(f"Recommended Courses: {recs}")
    
    # Cold start test
    print(f"\n--- Recommendations for New Intern (Cold Start) ---")
    print(recommender.recommend("New_Intern_999"))

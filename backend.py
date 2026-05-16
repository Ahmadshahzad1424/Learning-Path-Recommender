import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
import os
import logging
from typing import List, Dict

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Recommender")

app = FastAPI(title="Internee.pk Learning Path API")

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Recommendation Engine
class RecommendationEngine:
    def __init__(self, n_components=5):
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.interaction_matrix = None
        self.courses = [
            "Advanced Python for AI", "React Dashboard Design", "FastAPI Microservices",
            "Cloud Deployment (AWS/Azure)", "SQL for Data Science", "UI/UX Case Studies",
            "Git & GitHub Professional", "Machine Learning Ops (MLOps)", "Docker & Kubernetes",
            "Mobile App Dev with Flutter"
        ]
        self.is_fitted = False

    def initialize_data(self):
        logger.info("Initializing Collaborative Filtering data...")
        # Generate synthetic interactions: 50 interns, 10 courses
        np.random.seed(42)
        data = []
        for i in range(50):
            # Each intern has completed 2-5 courses
            n_comp = np.random.randint(2, 6)
            comp = np.random.choice(self.courses, n_comp, replace=False)
            for c in comp:
                data.append({"intern_id": f"Intern_{i}", "course_id": c, "rating": np.random.randint(3, 6)})
        
        df = pd.DataFrame(data)
        self.interaction_matrix = df.pivot(index='intern_id', columns='course_id', values='rating').fillna(0)
        
        # Fit SVD
        self.svd.fit(self.interaction_matrix.values)
        self.is_fitted = True
        logger.info("Recommendation engine fitted.")

    def get_recommendations(self, completed_courses: List[str], top_n=3):
        if not self.is_fitted:
            self.initialize_data()
            
        # Create a vector for the current user
        user_vector = np.zeros(len(self.interaction_matrix.columns))
        for i, course in enumerate(self.interaction_matrix.columns):
            if course in completed_courses:
                user_vector[i] = 5 # High weight for completed courses
                
        # Transform to latent space and back to predict ratings
        latent = self.svd.transform(user_vector.reshape(1, -1))
        predictions = self.svd.inverse_transform(latent).flatten()
        
        # Filter out already taken courses
        for i, course in enumerate(self.interaction_matrix.columns):
            if course in completed_courses:
                predictions[i] = -1
                
        # Get top N
        top_indices = predictions.argsort()[::-1][:top_n]
        return [self.interaction_matrix.columns[i] for i in top_indices]

engine = RecommendationEngine()

class UserProfile(BaseModel):
    completed_courses: List[str]

@app.get("/")
async def read_index():
    from fastapi.responses import FileResponse
    return FileResponse("static/index.html")

@app.post("/recommend")
async def recommend(profile: UserProfile):
    try:
        recs = engine.get_recommendations(profile.completed_courses)
        return {"recommendations": recs}
    except Exception as e:
        logger.error(f"Recommendation Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    engine.initialize_data()
    uvicorn.run(app, host="0.0.0.0", port=8002)

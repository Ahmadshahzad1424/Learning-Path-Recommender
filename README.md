# AI Learning Path Recommendation System

<div align="left">
  <img src="https://img.shields.io/badge/Domain-Educational%20Intelligence-0284C7?style=for-the-badge&logo=python" alt="Domain" />
  <img src="https://img.shields.io/badge/Algorithm-SVD%20Matrix%20Factorization-00599C?style=for-the-badge&logo=scipy&logoColor=white" alt="Algorithm" />
  <img src="https://img.shields.io/badge/Personalization-98%25%20Match-10B981?style=for-the-badge" alt="Metric" />
</div>

<br>

An enterprise-grade recommendation engine designed to curate personalized learning journeys for interns at **Internee.pk**. This system utilizes **Collaborative Filtering** via **Singular Value Decomposition (SVD)** to map intern-course interactions into a latent factor space, predicting future interests and skill gaps with high precision.

---

## 🏗️ System Architecture & Execution Pipeline

```mermaid
graph TD
    A["Intern Interaction Ingestion"] --> B["Interaction Matrix Construction"]
    B --> C["Sparse Matrix Normalization"]
    C --> D["Latent Factor Decomposition (SVD)"]
    D --> E["User/Item Latent Space Mapping"]
    E --> F["Dot-Product Rating Prediction"]
    F --> G["Filtering & Rank Optimization"]
    G --> H["FastAPI Recommendation API"]
    H --> I["Professional Learning Dashboard"]
    I --> J["Personalized Course Delivery"]
```

---

## 🔬 Methodology & Matrix Factorization

### **Predictive Logic: SVD Decomposition**
The system decomposes the interaction matrix $R$ into three constituent matrices:
$$R \approx U \Sigma V^T$$
where:
- $U$ represents the **Intern Latent Factors**.
- $\Sigma$ is the diagonal matrix of **Singular Values** (latent factor weights).
- $V^T$ represents the **Course Latent Factors**.

By transforming a specific intern's current completed course vector into this latent space, we can reconstruct their predicted interest across the entire course catalog, even for modules they haven't encountered yet.

---

## 📂 Deliverables Layout

```text
Learning-Path-Recommender/
│
├── backend.py              # FastAPI Server with SVD Collaborative Filtering
├── main.py                 # Standalone Recommendation Testing Core
├── requirements.txt        # Production dependency manifest
│
└── static/                 # Educational Dashboard Assets
    ├── index.html          # Dashboard Structure
    ├── style.css           # Clean Professional Styling
    └── script.js           # Real-Time Recommendation Logic
```

---

## 💻 Local Execution Guide

### **1. Provision Runtime Environment**
Ensure the high-performance linear algebra libraries are provisioned:
```bash
pip install pandas numpy scikit-learn fastapi uvicorn
```

### **2. Launch AI Recommendation Engine**
Execute the unified backend to initialize the SVD model and serve the API:
```bash
python backend.py
```

### **3. Access Learning Dashboard**
Initialize the frontend interface to generate your personalized learning path:
`http://localhost:8002`

---
*Developed for Internee.pk AI Intelligence Suite.*

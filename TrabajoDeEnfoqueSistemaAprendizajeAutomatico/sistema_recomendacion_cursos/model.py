"""
Módulo de modelos de Machine Learning
"""

import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

class CourseRecommender:
    
    def __init__(self):
        self.kmeans_model = None
        self.labels_ = None
        self.user_features_norm = None
        self.interaction_matrix = None
        self.course_data = None
        
    def train_kmeans(self, features_norm, n_clusters=3, random_state=42):
        self.user_features_norm = features_norm
        self.kmeans_model = KMeans(
            n_clusters=n_clusters, 
            random_state=random_state,
            n_init=10,
            max_iter=300
        )
        self.labels_ = self.kmeans_model.fit_predict(features_norm)
        return self.labels_
    
    def prepare_dbscan(self, features_norm, eps=0.5, min_samples=5):
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        return dbscan.fit_predict(features_norm)
    
    def evaluate_clustering(self, features_norm, labels):
        if len(set(labels)) > 1:
            return silhouette_score(features_norm, labels)
        return -1
    
    def precision_at_k(self, recommendations, actual_interests, k=5):
        recommended_top_k = [rec['course_id'] - 1 for rec in recommendations[:k]]
        if len(recommended_top_k) == 0:
            return 0.0
        relevant = sum(1 for c in recommended_top_k if c in actual_interests)
        return relevant / k
    
    def optimize_hyperparameters(self, features_norm, interaction_matrix, user_ids, course_data):
        best_score = -1
        best_n_clusters = 3
        best_model = None
        best_labels = None
        
        print("\n=== OPTIMIZANDO HIPERPARÁMETROS ===\n")
        
        for n_clusters in range(2, 11):
            temp_kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            temp_labels = temp_kmeans.fit_predict(features_norm)
            
            if len(set(temp_labels)) > 1:
                score = silhouette_score(features_norm, temp_labels)
                print(f"n_clusters={n_clusters:2d}, Silhouette={score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_n_clusters = n_clusters
                    best_labels = temp_labels
                    best_model = temp_kmeans
        
        baseline = KMeans(n_clusters=3, random_state=42, n_init=10)
        baseline_labels = baseline.fit_predict(features_norm)
        baseline_score = silhouette_score(features_norm, baseline_labels)
        
        improvement = ((best_score - baseline_score) / abs(baseline_score)) * 100 if baseline_score != 0 else 0
        
        print(f"\n{'='*50}")
        print(f"Baseline (k=3): {baseline_score:.4f}")
        print(f"Optimizado (k={best_n_clusters}): {best_score:.4f}")
        print(f"Mejora: {improvement:.2f}%")
        print(f"{'='*50}\n")
        
        self.kmeans_model = best_model
        self.labels_ = best_labels
        self.user_features_norm = features_norm
        
        return best_n_clusters, best_score, improvement
"""
API REST con FastAPI - VERSIÓN COMPLETA PARA STREAMLIT
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import pandas as pd
import numpy as np
from data_processing import DataProcessor
from sklearn.cluster import KMeans

app = FastAPI(title="Sistema de Recomendación de Cursos")

# Configurar CORS para permitir conexiones desde Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== INICIALIZACIÓN DE DATOS ====================
print("🔄 Inicializando Sistema de Recomendación...")
print("-" * 50)

# Cargar procesador y datos
processor = DataProcessor()

# Generar datos sintéticos (100 usuarios, 20 cursos)
user_data, course_data, interaction_matrix, user_types = processor.generate_synthetic_data(n_users=100, n_courses=20)

print(f"✅ Datos cargados: {len(user_data)} usuarios, {len(course_data)} cursos")

# Procesar características para clustering
features_norm, feature_names = processor.extract_features(user_data)

# Entrenar modelo K-means con 3 clusters
print("🤖 Entrenando modelo K-means...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(features_norm)

print(f"✅ Modelo entrenado. Clusters: {len(set(labels))}")
print(f"   Distribución: {dict(zip(*np.unique(labels, return_counts=True)))}")
print("-" * 50)
print("🚀 API lista en http://localhost:8000")
print("📖 Documentación: http://localhost:8000/docs")
print("-" * 50)

# ==================== MODELOS DE RESPUESTA ====================

class RecommendationResponse(BaseModel):
    user_id: int
    cluster: int
    recommendations: List[Dict]

class ClusterStatsResponse(BaseModel):
    cluster_id: str
    n_users: int
    avg_progress: float
    avg_grade: float
    avg_engagement: float
    tipo: str

# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    """Endpoint raíz - información del sistema"""
    return {
        "status": "active",
        "n_users": len(user_data),
        "n_courses": len(course_data),
        "n_clusters": len(set(labels)),
        "message": "Sistema de Recomendación de Cursos funcionando correctamente"
    }

@app.get("/health")
async def health_check():
    """Verificación de salud del sistema"""
    return {
        "status": "ok",
        "users": len(user_data),
        "courses": len(course_data),
        "clusters": len(set(labels)),
        "interactions": int(np.count_nonzero(interaction_matrix))
    }

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(user_id: int, k: int = Query(5, ge=1, le=20)):
    """
    Recomienda cursos para un usuario específico
    
    - **user_id**: ID del usuario (1-100)
    - **k**: Número de cursos a recomendar (1-20)
    """
    # Validar que el usuario existe
    user_index = user_id - 1
    if user_index < 0 or user_index >= len(user_data):
        raise HTTPException(status_code=404, detail=f"Usuario {user_id} no encontrado. Usuarios disponibles: 1-100")
    
    print(f"\n📝 Generando recomendaciones para usuario {user_id}")
    
    # Obtener cluster del usuario
    user_cluster = labels[user_index]
    print(f"   Cluster asignado: {user_cluster}")
    
    # Obtener usuarios del mismo cluster (excluyendo al actual)
    cluster_users = [i for i, label in enumerate(labels) if label == user_cluster and i != user_index]
    
    if len(cluster_users) == 0:
        print("   ⚠️ No hay otros usuarios en el cluster, usando todos como fallback")
        cluster_users = [i for i in range(len(user_data)) if i != user_index]
    
    # Calcular puntuación promedio de cada curso en el cluster
    cluster_scores = np.mean(interaction_matrix[cluster_users], axis=0)
    
    # Cursos que el usuario ya ha visto (calificación > 0)
    user_courses = np.where(interaction_matrix[user_index] > 0)[0]
    print(f"   Cursos ya vistos: {len(user_courses)}")
    
    # Recomendar cursos no vistos, ordenados por score
    candidates = []
    for course_id in range(len(cluster_scores)):
        if course_id not in user_courses:
            candidates.append((course_id, cluster_scores[course_id]))
    
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_courses = candidates[:k]
    
    # Construir respuesta con nombres de cursos
    recommendations = []
    for course_id, score in top_courses:
        course = course_data.iloc[course_id]
        recommendations.append({
            'course_id': int(course['course_id']),
            'course_name': str(course['course_name']),
            'category': str(course['category']),
            'difficulty': str(course['difficulty']),
            'relevance_score': float(score)
        })
    
    print(f"   Recomendaciones generadas: {len(recommendations)}")
    
    return RecommendationResponse(
        user_id=user_id,
        cluster=int(user_cluster),
        recommendations=recommendations
    )

@app.get("/cluster-stats")
async def get_cluster_statistics():
    """Obtener estadísticas detalladas de cada cluster"""
    stats = {}
    
    for cluster_id in sorted(set(labels)):
        cluster_users = np.where(labels == cluster_id)[0]
        cluster_data = user_data.iloc[cluster_users]
        
        # Calcular engagement promedio del cluster
        avg_engagement = cluster_data['engagement_score'].mean()
        
        # Determinar tipo de cluster
        if avg_engagement > 0.7:
            tipo = "🎓 DEDICADO - Alto rendimiento"
        elif avg_engagement > 0.4:
            tipo = "📚 REGULAR - Rendimiento medio"
        else:
            tipo = "🌱 CASUAL - Bajo rendimiento"
        
        stats[f"Cluster_{cluster_id}"] = {
            "n_users": len(cluster_users),
            "avg_progress": float(cluster_data['avg_progress'].mean()),
            "avg_grade": float(cluster_data['avg_grade'].mean()),
            "avg_engagement": float(avg_engagement),
            "tipo": tipo,
            "usuarios": cluster_data['user_id'].tolist()
        }
    
    return stats

@app.get("/user/{user_id}")
async def get_user_info(user_id: int):
    """Obtener información detallada de un usuario específico"""
    user_index = user_id - 1
    if user_index < 0 or user_index >= len(user_data):
        raise HTTPException(status_code=404, detail=f"Usuario {user_id} no encontrado")
    
    user_info = user_data.iloc[user_index].to_dict()
    user_info['cluster'] = int(labels[user_index])
    
    # Determinar tipo de alumno
    if user_info['engagement_score'] > 0.7:
        user_info['tipo_alumno'] = "Dedicado (Alto rendimiento)"
    elif user_info['engagement_score'] > 0.4:
        user_info['tipo_alumno'] = "Regular (Rendimiento medio)"
    else:
        user_info['tipo_alumno'] = "Casual (Bajo rendimiento)"
    
    return user_info

@app.get("/courses")
async def get_all_courses():
    """Obtener listado de todos los cursos disponibles"""
    return course_data.to_dict(orient='records')

@app.get("/course/{course_id}")
async def get_course_info(course_id: int):
    """Obtener información de un curso específico"""
    course = course_data[course_data['course_id'] == course_id]
    if len(course) == 0:
        raise HTTPException(status_code=404, detail=f"Curso {course_id} no encontrado")
    return course.iloc[0].to_dict()

@app.post("/retrain")
async def retrain_model(n_clusters: int = Query(3, ge=2, le=10)):
    """Reentrenar el modelo con diferente número de clusters"""
    global labels, kmeans
    
    print(f"🔄 Reentrenando modelo con {n_clusters} clusters...")
    
    # Reentrenar K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    new_labels = kmeans.fit_predict(features_norm)
    
    # Actualizar labels globales
    labels = new_labels
    
    return {
        "message": f"Modelo reentrenado con {n_clusters} clusters",
        "cluster_distribution": dict(zip(*np.unique(labels, return_counts=True)))
    }

@app.get("/available-users")
async def get_available_users():
    """Devuelve la lista de IDs de usuario disponibles"""
    return {
        "user_ids": user_data['user_id'].tolist(),
        "total": len(user_data),
        "range": "1-100"
    }

# ==================== EJECUCIÓN (para pruebas locales) ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
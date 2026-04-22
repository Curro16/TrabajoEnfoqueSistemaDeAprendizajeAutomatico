"""
Dashboard interactivo con Streamlit - VERSIÓN ORIGINAL COMPLETA
Muestra datos del usuario + cursos recomendados + gráficas
SIN PRECISIÓN@K (eliminada porque no funcionaba correctamente)
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from data_processing import DataProcessor
from model import CourseRecommender

# Configuración de página
st.set_page_config(
    page_title="Recomendador de Cursos | Machine Learning",
    page_icon="🎓",
    layout="wide"
)

# Título principal
st.title("🎓 SISTEMA DE RECOMENDACIÓN DE CURSOS")
st.markdown("### Análisis de comportamiento y recomendación personalizada de cursos")
st.markdown("---")

# Inicializar procesador de datos
@st.cache_resource
def load_data():
    processor = DataProcessor()
    user_data, course_data, interaction_matrix, user_types = processor.generate_synthetic_data(n_users=100, n_courses=20)
    features_norm, _ = processor.extract_features(user_data)
    return processor, user_data, course_data, interaction_matrix, user_types, features_norm

# Cargar datos
processor, user_data, course_data, interaction_matrix, user_types, features_norm = load_data()

# Sidebar
st.sidebar.header("👨‍🎓 Selección de Alumno")

user_ids = user_data['user_id'].tolist()
user_id = st.sidebar.selectbox(
    "Selecciona un Alumno por ID",
    options=user_ids,
    format_func=lambda x: f"🎓 Alumno #{x}"
)

k_recommendations = st.sidebar.slider(
    "Número de cursos a recomendar", 
    min_value=1, 
    max_value=10, 
    value=5
)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Cómo funciona el sistema:**\n\n"
    "1. Analizamos el comportamiento del alumno\n"
    "2. Lo agrupamos con alumnos similares usando K-means\n"
    "3. Recomendamos cursos que gustaron a alumnos de su mismo grupo\n"
    "4. Usamos filtrado colaborativo intra-cluster"
)

# Botón principal
if st.sidebar.button("🎯 RECOMENDAR CURSOS", type="primary", use_container_width=True):
    with st.spinner("Analizando perfil del alumno y generando recomendaciones..."):
        try:
            api_url = "http://localhost:8000"
            response = requests.get(f"{api_url}/recommend/{user_id}", params={"k": k_recommendations})
            
            if response.status_code == 200:
                data = response.json()
                
                # ==================== 1. DATOS DEL USUARIO ====================
                st.header("📊 1. DATOS DEL ALUMNO")
                
                user_index = user_id - 1
                user_info = user_data.iloc[user_index]
                
                # Mostrar información básica
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🎓 ID del Alumno", user_id)
                with col2:
                    st.metric("📌 Grupo Asignado", f"Grupo {data['cluster']}")
                with col3:
                    # Determinar tipo de alumno por su engagement
                    if user_info['engagement_score'] > 0.7:
                        tipo_alumno = "🎓 DEDICADO (Alto rendimiento)"
                        color_tipo = "green"
                    elif user_info['engagement_score'] > 0.4:
                        tipo_alumno = "📚 REGULAR (Rendimiento medio)"
                        color_tipo = "orange"
                    else:
                        tipo_alumno = "🌱 CASUAL (Bajo rendimiento)"
                        color_tipo = "red"
                    st.metric("📊 Perfil del Alumno", tipo_alumno)
                
                st.markdown("---")
                
                # Tabla detallada de comportamiento
                st.subheader("📈 Comportamiento de aprendizaje del alumno")
                
                user_behavior = pd.DataFrame({
                    'Métrica': [
                        '📚 Cursos visualizados',
                        '📊 Progreso promedio',
                        '⭐ Calificación promedio',
                        '⏱️ Duración por sesión',
                        '🔄 Frecuencia de acceso semanal',
                        '✅ Cursos completados',
                        '💪 Score de engagement'
                    ],
                    'Valor': [
                        f"{int(user_info['courses_viewed'])} cursos",
                        f"{user_info['avg_progress']:.1%}",
                        f"{user_info['avg_grade']:.1f} / 100",
                        f"{user_info['session_duration_min']:.0f} minutos",
                        f"{int(user_info['access_frequency_weekly'])} veces por semana",
                        f"{int(user_info['completed_courses'])} cursos",
                        f"{user_info['engagement_score']:.2f} / 1.00"
                    ],
                    'Interpretación': [
                        'Cantidad total de cursos que ha iniciado',
                        'Porcentaje promedio completado por curso',
                        'Nota media obtenida en los cursos',
                        'Tiempo promedio que dedica por sesión de estudio',
                        'Cuántas veces accede a la plataforma por semana',
                        'Número de cursos que ha finalizado exitosamente',
                        'Nivel de compromiso general (0=mínimo, 1=máximo)'
                    ]
                })
                
                st.dataframe(user_behavior, use_container_width=True, hide_index=True)
                
                # Gráfico comparativo con el promedio
                st.subheader("📊 Comparativa: Alumno vs Promedio Global")
                
                metrics = ['courses_viewed', 'avg_progress', 'avg_grade', 
                          'session_duration_min', 'access_frequency_weekly', 
                          'completed_courses', 'engagement_score']
                
                metricas_nombres = ['Cursos vistos', 'Progreso', 'Nota', 'Duración\nsesión', 
                                   'Frecuencia', 'Completados', 'Engagement']
                
                user_values = [user_info[m] for m in metrics]
                avg_values = [user_data[m].mean() for m in metrics]
                
                # Normalizar para comparación
                user_norm = [v / max(user_data[m].max(), 1) for v, m in zip(user_values, metrics)]
                avg_norm = [v / max(user_data[m].max(), 1) for v, m in zip(avg_values, metrics)]
                
                fig, ax = plt.subplots(figsize=(12, 5))
                x = np.arange(len(metrics))
                width = 0.35
                
                bars1 = ax.bar(x - width/2, user_norm, width, label=f'Alumno {user_id}', color='#2E86AB', alpha=0.8)
                bars2 = ax.bar(x + width/2, avg_norm, width, label='Promedio Global', color='#A23B72', alpha=0.8)
                
                ax.set_xlabel('Métricas de aprendizaje', fontsize=12)
                ax.set_ylabel('Valor normalizado (0-1)', fontsize=12)
                ax.set_title(f'Comparativa del Alumno #{user_id} vs el promedio de todos los alumnos', fontsize=14)
                ax.set_xticks(x)
                ax.set_xticklabels(metricas_nombres, fontsize=10)
                ax.legend(loc='upper right', fontsize=11)
                ax.grid(True, alpha=0.3, axis='y')
                ax.set_ylim(0, 1.1)
                
                # Añadir valores en las barras
                for bar in bars1:
                    height = bar.get_height()
                    ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                               xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
                for bar in bars2:
                    height = bar.get_height()
                    ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                               xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
                
                st.pyplot(fig)
                
                # ==================== 2. CURSOS RECOMENDADOS ====================
                st.header("🎯 2. CURSOS RECOMENDADOS PARA ESTE ALUMNO")
                st.markdown(f"Basado en el perfil del Alumno **#{user_id}** (pertenece al **Grupo {data['cluster']}**), estos son los cursos sugeridos:")
                
                recommendations = data['recommendations']
                
                if recommendations:
                    # Eliminar duplicados por nombre
                    seen = set()
                    unique_recs = []
                    for rec in recommendations:
                        if rec['course_name'] not in seen:
                            seen.add(rec['course_name'])
                            unique_recs.append(rec)
                    
                    # Mostrar cada recomendación en una tarjeta
                    for i, course in enumerate(unique_recs[:k_recommendations], 1):
                        with st.container():
                            # Color según dificultad
                            if course['difficulty'] == 'Beginner':
                                bg_color = "#92C7A8"
                            elif course['difficulty'] == 'Intermediate':
                                bg_color = "#92C7A8"
                            else:
                                bg_color = "#92C7A8"
                            
                            st.markdown(f"""
                            <div style="background-color: {bg_color}; padding: 15px; border-radius: 10px; margin-bottom: 10px;">
                                <h4 style="margin: 0;">📚 {i}. {course['course_name']}</h4>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            col_a, col_b, col_c = st.columns([2, 1, 1])
                            with col_a:
                                st.markdown(f"**📂 Categoría:** {course['category']}")
                            with col_b:
                                st.markdown(f"**⭐ Dificultad:** {course['difficulty']}")
                            with col_c:
                                st.markdown(f"**🎯 Score de relevancia:** {course['relevance_score']:.1%}")
                            
                            # Barra de progreso de relevancia
                            st.progress(course['relevance_score'], text=f"Nivel de coincidencia con tu perfil: {course['relevance_score']:.1%}")
                            st.markdown("---")
                    
                    # Tabla resumen
                    st.subheader("📋 Resumen de cursos recomendados")
                    df_recs = pd.DataFrame(unique_recs[:k_recommendations])
                    df_recs['Relevancia'] = df_recs['relevance_score'].apply(lambda x: f"{x:.1%}")
                    df_recs_display = df_recs[['course_name', 'category', 'difficulty', 'Relevancia']]
                    df_recs_display.columns = ['Nombre del Curso', 'Categoría', 'Dificultad', 'Relevancia']
                    
                    st.dataframe(df_recs_display, use_container_width=True, hide_index=True)
                    
                    # Gráfico de relevancia de recomendaciones
                    fig, ax = plt.subplots(figsize=(10, 6))
                    courses_names = [c['course_name'] for c in unique_recs[:k_recommendations]]
                    scores = [c['relevance_score'] for c in unique_recs[:k_recommendations]]
                    
                    # Colores según score
                    colors = ['#2E86AB' if s > 0.7 else '#F18F01' if s > 0.4 else '#C73E1D' for s in scores]
                    bars = ax.barh(courses_names, scores, color=colors)
                    ax.set_xlabel('Nivel de Relevancia', fontsize=12)
                    ax.set_title(f'Relevancia de los cursos recomendados para Alumno #{user_id}', fontsize=14)
                    ax.set_xlim(0, 1)
                    
                    # Añadir valores
                    for bar, score in zip(bars, scores):
                        ax.text(score + 0.02, bar.get_y() + bar.get_height()/2, 
                               f'{score:.1%}', va='center', fontweight='bold', fontsize=11)
                    
                    st.pyplot(fig)
                    
                else:
                    st.warning("No hay recomendaciones disponibles para este alumno")
                
                # ==================== 3. ANÁLISIS DEL CLUSTER ====================
                st.header("🔬 3. Análisis del Grupo de Aprendizaje (Cluster)")
                
                response_stats = requests.get(f"{api_url}/cluster-stats")
                if response_stats.status_code == 200:
                    stats = response_stats.json()
                    
                    cluster_id = data['cluster']
                    cluster_info = stats.get(f"Cluster_{cluster_id}", {})
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("📊 Alumnos en este cluster", cluster_info.get('n_users', 'N/A'))
                    with col2:
                        st.metric("📈 Progreso promedio", f"{cluster_info.get('avg_progress', 0):.1%}")
                    with col3:
                        st.metric("⭐ Calificación promedio", f"{cluster_info.get('avg_grade', 0):.1f}")
                    with col4:
                        st.metric("💪 Engagement promedio", f"{cluster_info.get('avg_engagement', 0):.2f}")
                    
                    st.subheader("📝 Descripción del perfil de aprendizaje")
                    
                    avg_engagement = cluster_info.get('avg_engagement', 0)
                    if avg_engagement > 0.7:
                        st.success("""
                        ### 🎓 PERFIL DEDICADO - Alumnos de Alto Rendimiento
                        
                        **Características principales:**
                        - ✅ Alto compromiso con el aprendizaje (engagement > 0.7)
                        - ✅ Completa la mayoría de los cursos que inicia
                        - ✅ Obtiene calificaciones sobresalientes (> 85%)
                        - ✅ Prefiere cursos avanzados y técnicos
                        
                        **Recomendación para este perfil:**
                        - Cursos especializados y desafiantes
                        - Certificaciones profesionales
                        - Proyectos prácticos complejos
                        """)
                    elif avg_engagement > 0.4:
                        st.info("""
                        ### 📚 PERFIL REGULAR - Alumnos de Rendimiento Medio
                        
                        **Características principales:**
                        - 📖 Compromiso moderado (engagement entre 0.4 y 0.7)
                        - 📖 Progreso constante pero no sobresaliente
                        - 📖 Equilibrio entre cursos básicos e intermedios
                        - 📖 Calificaciones en rango medio (60-80%)
                        
                        **Recomendación para este perfil:**
                        - Cursos variados con certificación
                        - Combinación de teoría y práctica
                        - Rutas de aprendizaje estructuradas
                        """)
                    else:
                        st.warning("""
                        ### 🌱 PERFIL CASUAL - Alumnos de Bajo Rendimiento
                        
                        **Características principales:**
                        - 🌿 Bajo compromiso (engagement < 0.4)
                        - 🌿 Aprendizaje esporádico e irregular
                        - 🌿 Prefiere cursos cortos e introductorios
                        - 🌿 Mayor tasa de abandono en cursos largos
                        
                        **Recomendación para este perfil:**
                        - Micro-cursos y contenido práctico
                        - Lecciones cortas y gamificadas
                        - Recordatorios y seguimiento personalizado
                        """)
                
                # ==================== 4. VISUALIZACIÓN DE CLUSTERS ====================
                st.header("📊 4. Visualización de Clusters (Mapa de Alumnos)")
                st.markdown("Este gráfico muestra cómo se agrupan los alumnos según sus patrones de aprendizaje.")
                
                # Entrenar modelo para visualización
                recommender = CourseRecommender()
                labels = recommender.train_kmeans(features_norm, n_clusters=3)
                
                # Reducción a 2D con PCA
                pca = PCA(n_components=2)
                features_2d = pca.fit_transform(features_norm)
                
                fig, ax = plt.subplots(figsize=(14, 9))
                
                # Colorear por cluster
                scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], 
                                   c=labels, cmap='viridis', 
                                   alpha=0.6, s=100)
                
                # Resaltar al usuario actual
                ax.scatter(features_2d[user_index, 0], features_2d[user_index, 1], 
                          color='red', s=400, edgecolors='white', linewidth=3, 
                          marker='*', label=f'⭐ Alumno #{user_id} (seleccionado)', zorder=5)
                
                ax.set_xlabel('Componente Principal 1 (Mide el nivel de compromiso y actividad)', fontsize=12)
                ax.set_ylabel('Componente Principal 2 (Mide el rendimiento académico)', fontsize=12)
                ax.set_title('Mapa de Clusters de Alumnos - Visualización 2D con PCA', fontsize=14)
                ax.legend(loc='upper right', fontsize=11)
                plt.colorbar(scatter, label='Cluster (Grupo de aprendizaje)', ax=ax)
                
                # Añadir anotaciones de los clusters
                centroides = []
                for cluster_id in sorted(set(labels)):
                    mask = labels == cluster_id
                    centroid_x = features_2d[mask, 0].mean()
                    centroid_y = features_2d[mask, 1].mean()
                    centroides.append((centroid_x, centroid_y, cluster_id))
                
                for cx, cy, cid in centroides:
                    if features_2d[user_index, 0] > 0:
                        offset_x = -0.05
                    else:
                        offset_x = 0.05
                    ax.annotate(f'Cluster {cid}', xy=(cx, cy), xytext=(cx + offset_x, cy + 0.05),
                               fontsize=11, fontweight='bold', ha='center', 
                               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
                
                st.pyplot(fig)
                
                st.caption("⭐ **La estrella roja muestra la ubicación del alumno seleccionado**")
                st.caption("📌 **Eje X (PC1):** Alumnos a la derecha = Mayor compromiso | Alumnos a la izquierda = Menor compromiso")
                st.caption("📌 **Eje Y (PC2):** Alumnos arriba = Mejor rendimiento | Alumnos abajo = Peor rendimiento")
                
            else:
                st.error(f"Error al obtener recomendaciones: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("❌ No se pudo conectar a la API")
            st.info("Asegúrate de que la API está ejecutándose: python -m uvicorn api:app --reload")
            st.info("Si la API ya está corriendo, verifica que esté en el puerto 8000")

else:
    # Pantalla de bienvenida
    st.info("👈 **Selecciona un alumno del menú lateral y haz clic en 'RECOMENDAR CURSOS'**")
    
    # Explicación del sistema
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("1️⃣ Analizamos al alumno")
        st.markdown("""
        El sistema analiza **7 dimensiones** del comportamiento:
        - 📚 Cursos visualizados
        - 📊 Progreso promedio
        - ⭐ Calificaciones obtenidas
        - ⏱️ Tiempo por sesión de estudio
        - 🔄 Frecuencia de acceso semanal
        - ✅ Cursos completados
        - 💪 Score de engagement
        """)
    
    with col2:
        st.subheader("2️⃣ Agrupamos por similitud")
        st.markdown("""
        Usamos **K-means clustering** para:
        - Identificar patrones de aprendizaje
        - Crear grupos (clusters) de alumnos similares
        - Entender comportamientos y preferencias
        - Detectar alumnos atípicos
        """)
    
    with col3:
        st.subheader("3️⃣ Recomendamos cursos")
        st.markdown("""
        **Filtrado colaborativo intra-cluster**:
        - Analizamos qué cursos les gustaron a alumnos similares
        - Adaptamos las recomendaciones al nivel y ritmo
        - Priorizamos cursos no vistos por el alumno
        - Generamos recomendaciones 100% personalizadas
        """)
    
    # Mostrar estadísticas rápidas
    st.markdown("---")
    st.subheader("📊 Estadísticas rápidas del sistema")
    
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.metric("👥 Total Alumnos", len(user_data))
    with col_b:
        st.metric("📚 Total Cursos", len(course_data))
    with col_c:
        tipos = user_data['engagement_score'].apply(lambda x: 'Dedicado' if x > 0.7 else 'Regular' if x > 0.4 else 'Casual')
        st.metric("🎓 Alumnos Dedicados", sum(tipos == 'Dedicado'))
    with col_d:
        st.metric("🌱 Alumnos Casuales", sum(tipos == 'Casual'))
    
    # Mostrar ejemplo de datos
    st.subheader("📋 Ejemplo de datos de alumnos disponibles")
    
    sample_users = user_data.head(15)[['user_id', 'courses_viewed', 'avg_progress', 
                                        'avg_grade', 'completed_courses', 'engagement_score']]
    sample_users.columns = ['ID', 'Cursos vistos', 'Progreso', 'Nota media', 'Cursos completados', 'Engagement']
    sample_users['Progreso'] = sample_users['Progreso'].apply(lambda x: f"{x:.1%}")
    sample_users['Nota media'] = sample_users['Nota media'].apply(lambda x: f"{x:.1f}")
    sample_users['Engagement'] = sample_users['Engagement'].apply(lambda x: f"{x:.2f}")
    
    st.dataframe(sample_users, use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p>🎓 <strong>Sistema de Recomendación de Cursos con Machine Learning</strong></p>
    <p>Algoritmos: K-means Clustering + Filtrado Colaborativo Intra-cluster</p>
    <p>Tecnologías: Python, FastAPI, Streamlit, Scikit-learn, Pandas, Matplotlib</p>
    <p>© 2024 - Recomendación personalizada basada en patrones de aprendizaje</p>
</div>
""", unsafe_allow_html=True)
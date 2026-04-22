"""
Módulo de procesamiento de datos - VERSIÓN CORREGIDA
Asegura que todos los usuarios tengan cursos para recomendar
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataProcessor:
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def generate_synthetic_data(self, n_users=100, n_courses=20):
        """
        Genera datos sintéticos ASEGURANDO que todos tengan cursos para recomendar
        """
        np.random.seed(42)
        
        # Tipos de usuario (0=Dedicado, 1=Regular, 2=Casual)
        user_types = np.random.choice([0, 1, 2], n_users, p=[0.33, 0.34, 0.33])
        
        user_data = pd.DataFrame({'user_id': range(1, n_users + 1)})
        
        # Características por tipo
        courses_viewed = np.zeros(n_users, dtype=int)
        avg_progress = np.zeros(n_users)
        avg_grade = np.zeros(n_users)
        session_duration = np.zeros(n_users)
        access_frequency = np.zeros(n_users)
        completed_courses = np.zeros(n_users, dtype=int)
        
        for i in range(n_users):
            if user_types[i] == 0:  # DEDICADO
                courses_viewed[i] = np.random.randint(10, 18)  # REDUCIDO para que deje cursos sin ver
                avg_progress[i] = np.random.uniform(0.7, 0.95)
                avg_grade[i] = np.random.uniform(75, 95)
                session_duration[i] = np.random.uniform(45, 90)
                access_frequency[i] = np.random.randint(4, 7)
                completed_courses[i] = np.random.randint(3, 8)
            elif user_types[i] == 1:  # REGULAR
                courses_viewed[i] = np.random.randint(6, 12)   # REDUCIDO
                avg_progress[i] = np.random.uniform(0.5, 0.75)
                avg_grade[i] = np.random.uniform(60, 80)
                session_duration[i] = np.random.uniform(25, 50)
                access_frequency[i] = np.random.randint(2, 5)
                completed_courses[i] = np.random.randint(1, 4)
            else:  # CASUAL
                courses_viewed[i] = np.random.randint(3, 8)    # REDUCIDO
                avg_progress[i] = np.random.uniform(0.3, 0.55)
                avg_grade[i] = np.random.uniform(45, 65)
                session_duration[i] = np.random.uniform(10, 30)
                access_frequency[i] = np.random.randint(1, 3)
                completed_courses[i] = np.random.randint(0, 2)
        
        user_data['courses_viewed'] = courses_viewed
        user_data['avg_progress'] = avg_progress
        user_data['avg_grade'] = avg_grade
        user_data['session_duration_min'] = session_duration
        user_data['access_frequency_weekly'] = access_frequency
        user_data['completed_courses'] = completed_courses
        
        # Engagement score
        user_data['engagement_score'] = (
            (avg_progress * 0.3) + 
            ((avg_grade / 100) * 0.3) + 
            ((access_frequency / 7) * 0.2) + 
            (completed_courses / 10) * 0.2
        )
        
        # CURSOS - Nombres EXPLÍCITOS y atractivos
        course_names = [
            "🐍 Python desde Cero", "🐍 Python Intermedio", "🐍 Python Avanzado",
            "📊 Introducción a Data Science", "📊 Data Science Práctico", "📊 Data Science Profesional",
            "🤖 Machine Learning Intro", "🤖 Machine Learning Aplicado", "🤖 Deep Learning Avanzado",
            "🌐 HTML y CSS", "🌐 JavaScript Intermedio", "🌐 React Framework",
            "🗄️ SQL Básico", "🗄️ SQL Avanzado", "🗄️ Base de Datos NoSQL",
            "📈 Power BI Desktop", "📈 Tableau Visualización", "📈 Excel Avanzado",
            "☁️ Cloud Computing AWS", "☁️ Azure Fundamentals"
        ][:n_courses]
        
        course_categories = ['Python', 'Python', 'Python',
                            'Data Science', 'Data Science', 'Data Science',
                            'ML', 'ML', 'ML',
                            'Web Dev', 'Web Dev', 'Web Dev',
                            'Databases', 'Databases', 'Databases',
                            'Visualization', 'Visualization', 'Visualization',
                            'Cloud', 'Cloud'][:n_courses]
        
        course_difficulty = ['Beginner', 'Intermediate', 'Advanced',
                            'Beginner', 'Intermediate', 'Advanced',
                            'Beginner', 'Intermediate', 'Advanced',
                            'Beginner', 'Intermediate', 'Advanced',
                            'Beginner', 'Advanced', 'Intermediate',
                            'Beginner', 'Intermediate', 'Advanced',
                            'Beginner', 'Intermediate'][:n_courses]
        
        course_data = pd.DataFrame({
            'course_id': range(1, n_courses + 1),
            'course_name': course_names,
            'category': course_categories,
            'difficulty': course_difficulty
        })
        
        # MATRIZ DE INTERACCIÓN - Cada usuario ve SOLO la mitad de los cursos
        interaction_matrix = np.zeros((n_users, n_courses))
        
        for user in range(n_users):
            # Determinar preferencias según tipo
            if user_types[user] == 0:  # DEDICADO
                preferred_cats = ['ML', 'Data Science', 'Python']
                preferred_diff = ['Advanced', 'Intermediate']
                base_rating = 0.85
            elif user_types[user] == 1:  # REGULAR
                preferred_cats = ['Python', 'Data Science', 'Web Dev']
                preferred_diff = ['Intermediate', 'Beginner']
                base_rating = 0.70
            else:  # CASUAL
                preferred_cats = ['Python', 'Web Dev', 'Visualization']
                preferred_diff = ['Beginner']
                base_rating = 0.55
            
            # Cada usuario ve entre 5 y 12 cursos (deja muchos sin ver)
            n_rated = min(max(5, int(courses_viewed[user])), n_courses - 3)
            rated_courses = np.random.choice(n_courses, n_rated, replace=False)
            
            for course in rated_courses:
                rating = base_rating + np.random.uniform(-0.2, 0.2)
                
                # Bonus por categoría preferida
                if course_categories[course] in preferred_cats:
                    rating += 0.2
                if course_difficulty[course] in preferred_diff:
                    rating += 0.1
                
                # Asegurar rango
                rating = np.clip(rating, 0.3, 1.0)
                interaction_matrix[user, course] = rating
        
        return user_data, course_data, interaction_matrix, user_types
    
    def extract_features(self, user_data):
        """Extrae y normaliza características"""
        feature_columns = [
            'courses_viewed', 'avg_progress', 'avg_grade',
            'session_duration_min', 'access_frequency_weekly',
            'completed_courses', 'engagement_score'
        ]
        
        features = user_data[feature_columns].copy()
        features_normalized = self.scaler.fit_transform(features)
        
        return features_normalized, feature_columns
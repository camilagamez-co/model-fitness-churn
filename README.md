# Model Fitness — Predicción de Churn y Estrategia de Retención

> 4,000 clientes. 92.25% de accuracy. 5 segmentos de riesgo identificados.  
> Un modelo que detecta el 83% de los clientes que cancelarán antes de que lo hagan.

---

## 🎯 Problema de negocio

Model Fitness, cadena de gimnasios, enfrentaba una alta rotación de clientes sin ningún sistema para anticiparla. Sin visibilidad sobre qué clientes estaban en riesgo ni por qué cancelaban, la empresa solo podía reaccionar después de perder al cliente. El objetivo: construir un modelo predictivo y segmentar la base de usuarios para intervenir a tiempo.

---

## 🛠️ Herramientas usadas

- Python (Pandas, NumPy, Matplotlib, Seaborn)
- Scikit-learn (Regresión Logística, Random Forest, KMeans, StandardScaler)
- SciPy (clustering jerárquico, dendrograma)

---

## 🔍 Metodología

- EDA completo con estadísticas descriptivas, comparación Churn vs No Churn y matriz de correlación sobre 14 variables
- Feature engineering y estandarización con StandardScaler (fit solo en train para evitar data leakage)
- Entrenamiento y comparación de Regresión Logística vs Random Forest con métricas: accuracy, precision, recall, F1 y ROC-AUC
- Clustering jerárquico (dendrograma) para determinar número óptimo de segmentos, seguido de KMeans con k=5
- Perfilado de cada clúster con valores medios y tasa de churn para derivar estrategias de retención diferenciadas

---

## 💡 Hallazgo principal

La Regresión Logística alcanzó 92.25% de accuracy y 97.06% de ROC-AUC, superando al Random Forest en todas las métricas. El clustering identificó 5 segmentos con tasas de churn que van del 2.77% (contratos anuales, alta participación grupal) al 51.43% (contratos mensuales, baja asistencia), revelando que el riesgo no es homogéneo sino estructural.

---

## 📊 Impacto o decisión que genera

El modelo permite a Model Fitness activar alertas automáticas por segmento: intervención urgente en los Clústeres 2 y 3 (44-51% de churn) con ofertas de renovación y onboarding intensivo, y programas VIP para el Clúster 0. La meta propuesta es reducir la tasa de churn general del 26.6% a menos del 20% en 12 meses, con foco en reducir 15 puntos porcentuales en los segmentos de mayor riesgo.

---

## ▶️ Cómo correr el código

```bash
git clone https://github.com/tu-usuario/model-fitness-churn
cd model-fitness-churn
pip install -r requirements.txt
jupyter notebook Model_Fitness_-_Predicción_de_Churn.ipynb
```

**Dataset requerido** (colocar en carpeta `/datasets/`):
- `gym_churn_us.csv`

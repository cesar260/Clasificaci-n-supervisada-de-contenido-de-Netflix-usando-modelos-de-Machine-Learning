
# -------------------------------------------------------------
# CLASIFICACIÓN SUPERVISADA CON DATASET DE NETFLIX
# Modelos: Regresión Logística y Árbol de Decisión
# Autor: [Tu nombre]
# Fecha: Octubre 2025
# -------------------------------------------------------------

# Importar librerías necesarias
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 1. CARGA Y PREPROCESAMIENTO DE LOS DATOS
# -------------------------------------------------------------
# Cargar el dataset 
df = pd.read_csv(r"C:\Users\PERSONAL\Downloads\netflix_titles_CLEANED.csv")

# Mostrar las columnas reales del CSV
print("📄 Columnas encontradas en el dataset:\n", df.columns.tolist(), "\n")

# Limpiar nombres de columnas (quitar espacios, minúsculas)
df.columns = df.columns.str.strip().str.lower()

# Verificamos qué columnas relevantes existen realmente
columnas_disponibles = df.columns.tolist()
columnas_necesarias = ['type', 'release_year', 'rating', 'duration', 'country']

# Solo usar las columnas que existan
columnas_usadas = [col for col in columnas_necesarias if col in columnas_disponibles]
df = df[columnas_usadas].dropna()

print(f"✅ Columnas utilizadas para el modelo: {columnas_usadas}\n")

# Codificar variables categóricas automáticamente
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Procesar la duración (si existe)
if 'duration' in df.columns:
    df['duration'] = (
        df['duration']
        .astype(str)
        .str.replace(' min', '', regex=False)
        .str.replace(' Season', '', regex=False)
        .str.replace('s', '', regex=False)
    )
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
    df = df.dropna(subset=['duration'])

# Definir X y y (dependiendo de las columnas presentes)
X_cols = [c for c in df.columns if c != 'type']
X = df[X_cols]
y = df['type']

# Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("✅ Preprocesamiento completado correctamente.\n")

# -------------------------------------------------------------
# 2. REGRESIÓN LOGÍSTICA
# -------------------------------------------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

acc_log = accuracy_score(y_test, y_pred_log)
cm_log = confusion_matrix(y_test, y_pred_log)

print("📊 RESULTADOS - REGRESIÓN LOGÍSTICA")
print(f"Precisión (accuracy): {acc_log:.4f}")
print("Matriz de confusión:")
print(cm_log)
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred_log))

# -------------------------------------------------------------
# 3. ÁRBOL DE DECISIÓN
# -------------------------------------------------------------
tree_model = DecisionTreeClassifier(random_state=42, max_depth=6)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

acc_tree = accuracy_score(y_test, y_pred_tree)
cm_tree = confusion_matrix(y_test, y_pred_tree)

print("\n📊 RESULTADOS - ÁRBOL DE DECISIÓN")
print(f"Precisión (accuracy): {acc_tree:.4f}")
print("Matriz de confusión:")
print(cm_tree)
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred_tree))

# -------------------------------------------------------------
# 4. COMPARACIÓN DE RESULTADOS
# -------------------------------------------------------------
print("\n🔎 COMPARACIÓN GENERAL DE MODELOS")
print(f"Regresión Logística - Precisión: {acc_log:.4f}")
print(f"Árbol de Decisión   - Precisión: {acc_tree:.4f}")

# -------------------------------------------------------------
# 5. VISUALIZACIÓN DE MATRICES DE CONFUSIÓN
# -------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues', ax=ax[0])
ax[0].set_title("Matriz de Confusión - Regresión Logística")
ax[0].set_xlabel("Predicción")
ax[0].set_ylabel("Real")

sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Greens', ax=ax[1])
ax[1].set_title("Matriz de Confusión - Árbol de Decisión")
ax[1].set_xlabel("Predicción")
ax[1].set_ylabel("Real")

plt.tight_layout()
plt.show()

# -------------------------------------------------------------
# 6. CONCLUSIÓN
# -------------------------------------------------------------
print("\n✅ Ejecución finalizada. Analiza las métricas anteriores para comparar ambos modelos.")


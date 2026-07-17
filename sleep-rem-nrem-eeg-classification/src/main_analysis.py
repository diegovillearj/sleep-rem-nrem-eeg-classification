# -*- coding: utf-8 -*-
"""
Created on Wed Sep 24 08:27:02 2025

@author: diego
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # para gráficas 3D
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ==========================================================
#  LEER ARCHIVO CSV
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ruta_csv = PROJECT_ROOT / "data" / "REM_NREM.csv"
datos = pd.read_csv(ruta_csv)

# ==========================================================
#  VARIABLES POR BANDA Y CANAL (F4, C4, O2)
# ==========================================================

# ----- F4 -----
vars_delta_f4 = ["MeanP_Delta_F4","MedianF_Delta_F4","MeanF_Delta_F4",
                 "Spectral Edge_Delta_F4","PeakF_Delta_F4"]
vars_theta_f4 = ["MeanP_Theta_F4","MedianF_Theta_F4","MeanF_Theta_F4",
                 "Spectral Edge_Theta_F4","PeakF_Theta_F4"]
vars_alpha_f4 = ["MeanP_Alpha_F4","MedianF_Alpha_F4","MeanF_Alpha_F4",
                 "Spectral Edge_Alpha_F4","PeakF_Alpha_F4"]
vars_beta_f4  = ["MeanP_Beta_F4","MedianF_Beta_F4","MeanF_Beta_F4",
                 "Spectral Edge_Beta_F4","PeakF_Beta_F4"]
vars_gamma_f4 = ["MeanP_Gamma_F4","MedianF_Gamma_F4","MeanF_Gamma_F4",
                 "Spectral Edge_Gamma_F4","PeakF_Gamma_F4"]

todas_vars_f4 = (vars_delta_f4 + vars_theta_f4 + vars_alpha_f4 +
                 vars_beta_f4 + vars_gamma_f4)

# ----- C4 -----
vars_delta_c4 = ["MeanP_Delta_C4","MedianF_Delta_C4","MeanF_Delta_C4",
                 "Spectral Edge_Delta_C4","PeakF_Delta_C4"]
vars_theta_c4 = ["MeanP_Theta_C4","MedianF_Theta_C4","MeanF_Theta_C4",
                 "Spectral Edge_Theta_C4","PeakF_Theta_C4"]
vars_alpha_c4 = ["MeanP_Alpha_C4","MedianF_Alpha_C4","MeanF_Alpha_C4",
                 "Spectral Edge_Alpha_C4","PeakF_Alpha_C4"]
vars_beta_c4  = ["MeanP_Beta_C4","MedianF_Beta_C4","MeanF_Beta_C4",
                 "Spectral Edge_Beta_C4","PeakF_Beta_C4"]
vars_gamma_c4 = ["MeanP_Gamma_C4","MedianF_Gamma_C4","MeanF_Gamma_C4",
                 "Spectral Edge_Gamma_C4","PeakF_Gamma_C4"]

todas_vars_c4 = (vars_delta_c4 + vars_theta_c4 + vars_alpha_c4 +
                 vars_beta_c4 + vars_gamma_c4)

# ----- O2 -----
vars_delta_o2 = ["MeanP_Delta_O2","MedianF_Delta_O2","MeanF_Delta_O2",
                 "Spectral Edge_Delta_O2","PeakF_Delta_O2"]
vars_theta_o2 = ["MeanP_Theta_O2","MedianF_Theta_O2","MeanF_Theta_O2",
                 "Spectral Edge_Theta_O2","PeakF_Theta_O2"]
vars_alpha_o2 = ["MeanP_Alpha_O2","MedianF_Alpha_O2","MeanF_Alpha_O2",
                 "Spectral Edge_Alpha_O2","PeakF_Alpha_O2"]
vars_beta_o2  = ["MeanP_Beta_O2","MedianF_Beta_O2","MeanF_Beta_O2",
                 "Spectral Edge_Beta_O2","PeakF_Beta_O2"]
vars_gamma_o2 = ["MeanP_Gamma_O2","MedianF_Gamma_O2","MeanF_Gamma_O2",
                 "Spectral Edge_Gamma_O2","PeakF_Gamma_O2"]

todas_vars_o2 = (vars_delta_o2 + vars_theta_o2 + vars_alpha_o2 +
                 vars_beta_o2 + vars_gamma_o2)

# ----- TODAS LAS 75 VARIABLES -----
todas_vars_75 = todas_vars_f4 + todas_vars_c4 + todas_vars_o2

# ==========================================================
#  TABLA DE ESTADÍSTICOS (F4) COMO LO TENÍAS
# ==========================================================
resumen_f4 = pd.DataFrame(index=todas_vars_f4)
resumen_f4["Minimo"]   = [datos[c].min() for c in todas_vars_f4]
resumen_f4["Q1"]       = [datos[c].quantile(0.25) for c in todas_vars_f4]
resumen_f4["Mediana"]  = [datos[c].median() for c in todas_vars_f4]
resumen_f4["Q3"]       = [datos[c].quantile(0.75) for c in todas_vars_f4]
resumen_f4["Maximo"]   = [datos[c].max() for c in todas_vars_f4]
resumen_f4["Promedio"] = [datos[c].mean() for c in todas_vars_f4]
resumen_f4["DesvStd"]  = [datos[c].std() for c in todas_vars_f4]

print("Resumen F4 (primeras filas):")
print(resumen_f4.head())

# ==========================================================
#  BOX-PLOTS POR BANDA (F4) – IGUAL QUE TU CÓDIGO
# ==========================================================
datos_delta_f4 = [datos[c].values for c in vars_delta_f4]
datos_theta_f4 = [datos[c].values for c in vars_theta_f4]
datos_alpha_f4 = [datos[c].values for c in vars_alpha_f4]
datos_beta_f4  = [datos[c].values for c in vars_beta_f4]
datos_gamma_f4 = [datos[c].values for c in vars_gamma_f4]

etiquetas = ["MeanP", "MedianF", "MeanF", "SpectralEdge", "PeakF"]

plt.figure(1)
plt.boxplot(datos_delta_f4, showmeans=True, labels=etiquetas)
plt.title("Banda Delta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

plt.figure(2)
plt.boxplot(datos_theta_f4, showmeans=True, labels=etiquetas)
plt.title("Banda Theta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

plt.figure(3)
plt.boxplot(datos_alpha_f4, showmeans=True, labels=etiquetas)
plt.title("Banda Alpha (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

plt.figure(4)
plt.boxplot(datos_beta_f4, showmeans=True, labels=etiquetas)
plt.title("Banda Beta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

plt.figure(5)
plt.boxplot(datos_gamma_f4, showmeans=True, labels=etiquetas)
plt.title("Banda Gamma (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

# Figura con las 25 de F4
datos_f4 = [datos[c].values for c in todas_vars_f4]
etiquetas_global = [lab + "_" + banda for banda in ["Delta","Theta","Alpha","Beta","Gamma"]
                    for lab in etiquetas]

plt.figure(6)
plt.boxplot(datos_f4, showmeans=True, labels=etiquetas_global)
plt.title("Distribución global - 25 variables F4")
plt.ylabel("Valor")
plt.xticks(rotation=90)
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()

# ==========================================================
#  CORRELACIÓN DE PEARSON F4 
# ==========================================================
vars_f4 = todas_vars_f4
A_f4 = datos[vars_f4].values
A_centrado_f4 = A_f4 - A_f4.mean(axis=0)
corr_f4 = np.corrcoef(A_centrado_f4.T)

plt.figure(7)
plt.clf()
plt.imshow(corr_f4, cmap='jet')
plt.colorbar()
plt.title("Correlación de Pearson - Variables F4")
plt.show()

umbral = 0.90
print("\nPares con correlación |r| >= ", umbral, " (F4):\n")
for i in range(len(vars_f4)):
    for j in range(i+1, len(vars_f4)):
        r = corr_f4[i, j]
        if abs(r) >= umbral:
            print(vars_f4[i], " <-> ", vars_f4[j], "   r = ", round(r, 3))

# ==========================================================
#  VARIABLE DEPENDIENTE NUMÉRICA (REM=1, NREM=0)
# ==========================================================
y = np.where(datos["Sleep_Stage"] == "REM", 1, 0)

print("\nCorrelación con la variable dependiente (Sleep_Stage) – F4:\n")
for v in todas_vars_f4:
    x = datos[v].values
    rdep = np.corrcoef(x, y)[0, 1]
    print(v, "  r = ", round(rdep, 3))

# ==========================================================
#  RANGOS ORIGINALES (MÍN–MÁX) – F4
# ==========================================================
mins_delta_f4 = [resumen_f4.loc[v, "Minimo"] for v in vars_delta_f4]
maxs_delta_f4 = [resumen_f4.loc[v, "Maximo"] for v in vars_delta_f4]
x_idx = np.arange(len(vars_delta_f4))
plt.figure(8)
plt.plot(x_idx, mins_delta_f4,  label="Mínimo")
plt.plot(x_idx, maxs_delta_f4,  label="Máximo")
plt.xticks(x_idx, etiquetas, rotation=45)
plt.title("Rangos originales (Mín–Máx) - Banda Delta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--")
plt.legend()
plt.show()

mins_theta_f4 = [resumen_f4.loc[v, "Minimo"] for v in vars_theta_f4]
maxs_theta_f4 = [resumen_f4.loc[v, "Maximo"] for v in vars_theta_f4]
x_idx = np.arange(len(vars_theta_f4))
plt.figure(9)
plt.plot(x_idx, mins_theta_f4, label="Mínimo")
plt.plot(x_idx, maxs_theta_f4,  label="Máximo")
plt.xticks(x_idx, etiquetas, rotation=45)
plt.title("Rangos originales (Mín–Máx) - Banda Theta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--")
plt.legend()
plt.show()

mins_alpha_f4 = [resumen_f4.loc[v, "Minimo"] for v in vars_alpha_f4]
maxs_alpha_f4 = [resumen_f4.loc[v, "Maximo"] for v in vars_alpha_f4]
x_idx = np.arange(len(vars_alpha_f4))
plt.figure(10)
plt.plot(x_idx, mins_alpha_f4, label="Mínimo")
plt.plot(x_idx, maxs_alpha_f4, label="Máximo")
plt.xticks(x_idx, etiquetas, rotation=45)
plt.title("Rangos originales (Mín–Máx) - Banda Alpha (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--")
plt.legend()
plt.show()

mins_beta_f4 = [resumen_f4.loc[v, "Minimo"] for v in vars_beta_f4]
maxs_beta_f4 = [resumen_f4.loc[v, "Maximo"] for v in vars_beta_f4]
x_idx = np.arange(len(vars_beta_f4))
plt.figure(11)
plt.plot(x_idx, mins_beta_f4, label="Mínimo")
plt.plot(x_idx, maxs_beta_f4, marker="o", label="Máximo")
plt.xticks(x_idx, etiquetas, rotation=45)
plt.title("Rangos originales (Mín–Máx) - Banda Beta (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--")
plt.legend()
plt.show()

mins_gamma_f4 = [resumen_f4.loc[v, "Minimo"] for v in vars_gamma_f4]
maxs_gamma_f4 = [resumen_f4.loc[v, "Maximo"] for v in vars_gamma_f4]
x_idx = np.arange(len(vars_gamma_f4))
plt.figure(12)
plt.plot(x_idx, mins_gamma_f4,  label="Mínimo")
plt.plot(x_idx, maxs_gamma_f4,  label="Máximo")
plt.xticks(x_idx, etiquetas, rotation=45)
plt.title("Rangos originales (Mín–Máx) - Banda Gamma (F4)")
plt.ylabel("Valor")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.legend()
plt.show()

# ==========================================================
#  DESCARTE DE VARIABLES (F4) POR ALTA CORRELACIÓN
# ==========================================================
conteo_f4 = {}
for i in range(len(vars_f4)):
    for j in range(i+1, len(vars_f4)):
        r = corr_f4[i, j]
        if abs(r) >= umbral:
            conteo_f4[vars_f4[i]] = conteo_f4.get(vars_f4[i], 0) + 1
            conteo_f4[vars_f4[j]] = conteo_f4.get(vars_f4[j], 0) + 1

print("\nConteo de apariciones en pares con correlación |r| >= ", umbral, " (F4)")
for v, veces in sorted(conteo_f4.items(), key=lambda t: t[1], reverse=True):
    print(v, ":", veces, "apariciones")

# ==========================================================
#  PCA F4 – COMO YA LO TENÍAS
# ==========================================================
X_f4 = datos[todas_vars_f4].values
Xs_f4 = X_f4 - X_f4.mean()

C_f4 = np.cov(Xs_f4.T)
U_f4, S_f4, V_f4 = np.linalg.svd(C_f4)

print('\nEigenvalores de la matriz de covarianza (F4):')
print(S_f4)

pi_f4 = 100*S_f4/np.sum(S_f4)
plt.figure(13); plt.clf()
plt.plot(np.cumsum(pi_f4))
plt.grid(True)
plt.title('Porcentaje de información acumulado (F4)')
plt.show()

print('Varianza (1 PC):', pi_f4[0])
print('Varianza (3 PCs):', np.sum(pi_f4[:3]))
print('Varianza (5 PCs):', np.sum(pi_f4[:5]))

k = 5
P_f4 = V_f4[:, :k]
Y_f4 = Xs_f4 @ P_f4
print('Forma de Y_f4 (n x 5):', Y_f4.shape)

# Colores por clase REM/NREM
y_num = y.copy()

plt.figure(14); plt.clf()
plt.scatter(Y_f4[:,0], Y_f4[:,1], c=y_num, cmap='jet')
plt.colorbar()
plt.grid(True)
plt.title('PCA F4 (2D): PC1 vs PC2')
plt.show()

fig = plt.figure(15); plt.clf()
ax = fig.add_subplot(projection='3d')
sc = ax.scatter(Y_f4[:,0], Y_f4[:,1], Y_f4[:,2], c=y_num, cmap='jet')
fig.colorbar(sc, ax=ax)
plt.title('PCA F4 (3D): PC1, PC2, PC3')
plt.show()

# ==========================================================
#  RESUMEN GENERAL 75 VARIABLES (F4, C4, O2)
# ==========================================================
resumen_general = pd.DataFrame(index=todas_vars_75)
resumen_general["Minimo"]   = [datos[c].min() for c in todas_vars_75]
resumen_general["Q1"]       = [datos[c].quantile(0.25) for c in todas_vars_75]
resumen_general["Mediana"]  = [datos[c].median() for c in todas_vars_75]
resumen_general["Q3"]       = [datos[c].quantile(0.75) for c in todas_vars_75]
resumen_general["Maximo"]   = [datos[c].max() for c in todas_vars_75]
resumen_general["Promedio"] = [datos[c].mean() for c in todas_vars_75]
resumen_general["DesvStd"]  = [datos[c].std() for c in todas_vars_75]

print("\nResumen general (75 variables) – primeras filas:")
print(resumen_general.head())

# ==========================================================
#  PCA GLOBAL (75 VARIABLES) PARA VISUALIZAR F4, C4 Y O2 JUNTOS
# ==========================================================
X_all = datos[todas_vars_75].values
Xs_all = X_all - X_all.mean()

C_all = np.cov(Xs_all.T)
U_all, S_all, V_all = np.linalg.svd(C_all)

pi_all = 100*S_all/np.sum(S_all)
plt.figure(16); plt.clf()
plt.plot(np.cumsum(pi_all))
plt.grid(True)
plt.title('Porcentaje de información acumulado (75 variables)')
plt.show()

k_all = 5
P_all = V_all[:, :k_all]
Y_all = Xs_all @ P_all
print('Forma de Y_all (n x 5):', Y_all.shape)

plt.figure(17); plt.clf()
plt.scatter(Y_all[:,0], Y_all[:,1], c=y_num, cmap='jet')
plt.colorbar()
plt.grid(True)
plt.title('PCA global (F4, C4, O2) – PC1 vs PC2')
plt.show()

# ==========================================================
#  CLASIFICACIÓN SUPERVISADA: REGRESIÓN LOGÍSTICA (REM vs NREM)
# ==========================================================

# Usamos todas las variables (75) centradas
X_clf = Xs_all        # ya centrado arriba
y_clf = y_num         # 0 = NREM, 1 = REM

# División entrenamiento / prueba
X_train, X_test, y_train, y_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=0, stratify=y_clf
)

# Modelo de Regresión Logística (forma estándar)
modelo = LogisticRegression(max_iter=200)
modelo.fit(X_train, y_train)

# Predicciones
y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]  # probabilidad de REM

# Métricas
acc = accuracy_score(y_test, y_pred)
print("\n=== RESULTADOS REGRESIÓN LOGÍSTICA (75 variables) ===")
print("Exactitud (accuracy):", acc)
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Gráfica: distribución de probabilidades P(REM | X)
# ----------------------------------------------------------
plt.figure(18); plt.clf()
plt.hist(y_prob[y_test==0], bins=50, alpha=0.5, label="NREM (0)")
plt.hist(y_prob[y_test==1], bins=50, alpha=0.5, label="REM (1)")
plt.xlabel("Probabilidad predicha de REM")
plt.ylabel("Frecuencia")
plt.title("Distribución de probabilidades P(REM | X)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

# ----------------------------------------------------------
# Proyección PCA + predicción (visualización aproximada)
# ----------------------------------------------------------
# Proyección de los datos de prueba al espacio PCA global (PC1, PC2)
Y_test = X_test @ P_all  # misma P_all de antes (75 x 5)

plt.figure(19); plt.clf()
plt.scatter(Y_test[:,0], Y_test[:,1], c=y_pred, cmap='jet')
plt.colorbar()
plt.grid(True)
plt.title("Datos de prueba proyectados (PC1 vs PC2) coloreados por predicción")
plt.show()
#%%
# ==========================================================
#  ANÁLISIS COMPLETO DEL CANAL C4
# ==========================================================

print("\n===============================================")
print("        ANÁLISIS COMPLETO DEL CANAL C4")
print("===============================================\n")

# -------- VARIABLES POR BANDA (C4) --------
bandas_c4 = {
    "Delta": vars_delta_c4,
    "Theta": vars_theta_c4,
    "Alpha": vars_alpha_c4,
    "Beta":  vars_beta_c4,
    "Gamma": vars_gamma_c4
}

# -------- TABLA DE ESTADÍSTICOS C4 --------
resumen_c4 = pd.DataFrame(index=todas_vars_c4)
resumen_c4["Minimo"]   = [datos[c].min() for c in todas_vars_c4]
resumen_c4["Q1"]       = [datos[c].quantile(0.25) for c in todas_vars_c4]
resumen_c4["Mediana"]  = [datos[c].median() for c in todas_vars_c4]
resumen_c4["Q3"]       = [datos[c].quantile(0.75) for c in todas_vars_c4]
resumen_c4["Maximo"]   = [datos[c].max() for c in todas_vars_c4]
resumen_c4["Promedio"] = [datos[c].mean() for c in todas_vars_c4]
resumen_c4["DesvStd"]  = [datos[c].std() for c in todas_vars_c4]

print("Resumen estadístico C4 (primeras filas):")
print(resumen_c4.head())


# ==========================================================
#  BOX-PLOTS POR BANDA (C4)
# ==========================================================
for banda, lista_vars in bandas_c4.items():

    datos_banda = [datos[c].values for c in lista_vars]

    plt.figure(22)
    plt.boxplot(datos_banda, showmeans=True, labels=etiquetas)
    plt.title(f"Banda {banda} (C4)")
    plt.ylabel("Valor")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.show()


# ==========================================================
#  BOX-PLOT GLOBAL (25 VARIABLES C4)
# ==========================================================
datos_c4 = [datos[c].values for c in todas_vars_c4]

etiquetas_global_c4 = [lab + "_" + banda
                       for banda in ["Delta","Theta","Alpha","Beta","Gamma"]
                       for lab in etiquetas]

plt.figure(23)
plt.boxplot(datos_c4, showmeans=True, labels=etiquetas_global_c4)
plt.xticks(rotation=90)
plt.title("Distribución global – 25 variables C4")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()


# ==========================================================
#  MATRIZ DE CORRELACIÓN (C4)
# ==========================================================
A_c4 = datos[todas_vars_c4].values
A_c4_cent = A_c4 - A_c4.mean(axis=0)
corr_c4 = np.corrcoef(A_c4_cent.T)

plt.figure(24)
plt.imshow(corr_c4, cmap='jet')
plt.colorbar()
plt.title("Correlación de Pearson – C4")
plt.show()


# -------- PARES CON CORRELACIÓN ALTA --------
print("\nPares con correlación alta (|r| ≥ 0.90) – C4:")
for i in range(len(todas_vars_c4)):
    for j in range(i+1, len(todas_vars_c4)):
        r = corr_c4[i, j]
        if abs(r) >= 0.90:
            print(todas_vars_c4[i], "<->", todas_vars_c4[j], "r =", round(r, 3))


# ==========================================================
#  CORRELACIÓN C4 CONTRA LA VARIABLE DEPENDIENTE
# ==========================================================
print("\nCorrelación con la variable Sleep_Stage – C4:")
for v in todas_vars_c4:
    rdep = np.corrcoef(datos[v].values, y)[0, 1]
    print(v, "r =", round(rdep, 3))


# ==========================================================
#  PCA DEL CANAL C4
# ==========================================================
X_c4 = datos[todas_vars_c4].values
Xs_c4 = X_c4 - X_c4.mean()

C_c4 = np.cov(Xs_c4.T)
U_c4, S_c4, V_c4 = np.linalg.svd(C_c4)

pi_c4 = 100*S_c4/np.sum(S_c4)

plt.figure(25)
plt.plot(np.cumsum(pi_c4))
plt.grid(True)
plt.title("PCA C4 – Varianza acumulada")
plt.show()

# Proyección (PC1 – PC2)
P_c4 = V_c4[:, :3]
Y_c4 = Xs_c4 @ P_c4

plt.figure(26)
plt.scatter(Y_c4[:,0], Y_c4[:,1], c=y, cmap='jet')
plt.colorbar()
plt.title("PCA C4 – PC1 vs PC2")
plt.grid(True)
plt.show()

# PCA 3D
fig = plt.figure(27)
ax = fig.add_subplot(projection='3d')
sc = ax.scatter(Y_c4[:,0], Y_c4[:,1], Y_c4[:,2], c=y, cmap='jet')
plt.colorbar(sc)
ax.set_title("PCA C4 – 3D")
plt.show()

#%%# ==========================================================
#  ANÁLISIS COMPLETO DEL CANAL O2
# ==========================================================

print("\n===============================================")
print("        ANÁLISIS COMPLETO DEL CANAL O2")
print("===============================================\n")

# -------- VARIABLES POR BANDA (O2) --------
bandas_o2 = {
    "Delta": vars_delta_o2,
    "Theta": vars_theta_o2,
    "Alpha": vars_alpha_o2,
    "Beta":  vars_beta_o2,
    "Gamma": vars_gamma_o2
}

# -------- TABLA DE ESTADÍSTICOS O2 --------
resumen_o2 = pd.DataFrame(index=todas_vars_o2)
resumen_o2["Minimo"]   = [datos[c].min() for c in todas_vars_o2]
resumen_o2["Q1"]       = [datos[c].quantile(0.25) for c in todas_vars_o2]
resumen_o2["Mediana"]  = [datos[c].median() for c in todas_vars_o2]
resumen_o2["Q3"]       = [datos[c].quantile(0.75) for c in todas_vars_o2]
resumen_o2["Maximo"]   = [datos[c].max() for c in todas_vars_o2]
resumen_o2["Promedio"] = [datos[c].mean() for c in todas_vars_o2]
resumen_o2["DesvStd"]  = [datos[c].std() for c in todas_vars_o2]

print("Resumen estadístico O2 (primeras filas):")
print(resumen_o2.head())


# ==========================================================
#  BOX-PLOTS POR BANDA (O2)
# ==========================================================
for banda, lista_vars in bandas_o2.items():

    datos_banda = [datos[c].values for c in lista_vars]

    plt.figure(30)
    plt.boxplot(datos_banda, showmeans=True, labels=etiquetas)
    plt.title(f"Banda {banda} (O2)")
    plt.ylabel("Valor")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)
    plt.show()


# ==========================================================
#  BOX-PLOT GLOBAL (25 VARIABLES O2)
# ==========================================================
datos_o2 = [datos[c].values for c in todas_vars_o2]

etiquetas_global_o2 = [lab + "_" + banda
                       for banda in ["Delta","Theta","Alpha","Beta","Gamma"]
                       for lab in etiquetas]

plt.figure(31)
plt.boxplot(datos_o2, showmeans=True, labels=etiquetas_global_o2)
plt.xticks(rotation=90)
plt.title("Distribución global – 25 variables O2")
plt.grid(True, axis="y", linestyle="--", alpha=0.6)
plt.show()


# ==========================================================
#  MATRIZ DE CORRELACIÓN (O2)
# ==========================================================
A_o2 = datos[todas_vars_o2].values
A_o2_cent = A_o2 - A_o2.mean(axis=0)
corr_o2 = np.corrcoef(A_o2_cent.T)

plt.figure(32)
plt.imshow(corr_o2, cmap='jet')
plt.colorbar()
plt.title("Correlación de Pearson – O2")
plt.show()


# -------- PARES CON CORRELACIÓN ALTA --------
print("\nPares con correlación alta (|r| ≥ 0.90) – O2:")
for i in range(len(todas_vars_o2)):
    for j in range(i+1, len(todas_vars_o2)):
        r = corr_o2[i, j]
        if abs(r) >= 0.90:
            print(todas_vars_o2[i], "<->", todas_vars_o2[j], "r =", round(r, 3))


# ==========================================================
#  CORRELACIÓN O2 CONTRA LA VARIABLE DEPENDIENTE
# ==========================================================
print("\nCorrelación con la variable Sleep_Stage – O2:")
for v in todas_vars_o2:
    rdep = np.corrcoef(datos[v].values, y)[0, 1]
    print(v, "r =", round(rdep, 3))


# ==========================================================
#  PCA DEL CANAL O2
# ==========================================================
X_o2 = datos[todas_vars_o2].values
Xs_o2 = X_o2 - X_o2.mean()

C_o2 = np.cov(Xs_o2.T)
U_o2, S_o2, V_o2 = np.linalg.svd(C_o2)

pi_o2 = 100*S_o2/np.sum(S_o2)

plt.figure(33)
plt.plot(np.cumsum(pi_o2))
plt.grid(True)
plt.title("PCA O2 – Varianza acumulada")
plt.show()

# Proyección (PC1 – PC2 – PC3)
P_o2 = V_o2[:, :3]
Y_o2 = Xs_o2 @ P_o2

plt.figure(34)
plt.scatter(Y_o2[:,0], Y_o2[:,1], c=y, cmap='jet')
plt.colorbar()
plt.title("PCA O2 – PC1 vs PC2")
plt.grid(True)
plt.show()

# PCA 3D
fig = plt.figure(35)
ax = fig.add_subplot(projection='3d')
sc = ax.scatter(Y_o2[:,0], Y_o2[:,1], Y_o2[:,2], c=y, cmap='jet')
plt.colorbar(sc)
ax.set_title("PCA O2 – 3D")
plt.show()
#%%# ============================================================
#   REGRESIÓN LOGÍSTICA POR CANAL (F4, C4, O2)
# ============================================================


# Convertir etiqueta a número: REM = 1, NREM = 0
y = np.where(datos["Sleep_Stage"] == "REM", 1, 0)
m = len(y)

# -------------------------------------------
# Funciones necesarias
# -------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def costo(Xb, y, theta):
    h = sigmoid(Xb @ theta)
    return (-1/m) * np.sum( y*np.log(h+1e-10) + (1-y)*np.log(1-h+1e-10) )

def entrenar_logistica(X, y, nombre_canal):
    # Normalizar (centrar la media)
    Xn = X - X.mean(axis=0)

    # Agregar columna de 1s
    Xb = np.hstack([np.ones((m,1)), Xn])

    # Inicializar parámetros
    theta = np.zeros(Xb.shape[1])

    alpha = 0.001
    iters = 500
    J_history = []

    for i in range(iters):
        h = sigmoid(Xb @ theta)
        grad = (1/m) * (Xb.T @ (h - y))
        theta = theta - alpha * grad
        J_history.append(costo(Xb, y, theta))

    # Graficar costo
    plt.figure()
    plt.plot(J_history, '-o')
    plt.xlabel("Iteración")
    plt.ylabel("Función de costo J(θ)")
    plt.title(f"Evolución del costo — Canal {nombre_canal}")
    plt.grid(True)
    fname = f"costo_{nombre_canal.lower()}.png"
    plt.savefig(fname, dpi=300)
    plt.show()

    print(f"Gráfica guardada como {fname}")

# ============================================================
# BLOQUE 1 — ENTRENAMIENTO PARA CANAL F4
# ============================================================

vars_f4 = todas_vars_f4  # ya definidas en tu código original
X_f4 = datos[vars_f4].values

entrenar_logistica(X_f4, y, "F4")

# ============================================================
# BLOQUE 2 — ENTRENAMIENTO PARA CANAL C4
# ============================================================

vars_c4 = [v.replace("_F4", "_C4") for v in todas_vars_f4]  # crear lista equivalente
X_c4 = datos[vars_c4].values

entrenar_logistica(X_c4, y, "C4")

# ============================================================
# BLOQUE 3 — ENTRENAMIENTO PARA CANAL O2
# ============================================================

vars_o2 = [v.replace("_F4", "_O2") for v in todas_vars_f4]
X_o2 = datos[vars_o2].values

entrenar_logistica(X_o2, y, "O2")
#%%
# ============================================
#      PCA 2D y 3D PARA F4, C4 Y O2
# ============================================

from mpl_toolkits.mplot3d import Axes3D

canales = {
    "F4": todas_vars_f4,
    "C4": todas_vars_c4,
    "O2": todas_vars_o2
}

y = np.where(datos["Sleep_Stage"] == "REM", 1, 0)

def generar_pca(imagen_prefijo, X, canal):
    # Centrado
    Xs = X - X.mean(axis=0)

    # Matriz de covarianza
    C = np.cov(Xs.T)

    # Descomposición SVD
    U, S, V = np.linalg.svd(C)

    # Proyección a 3 componentes
    P = V[:, :3]
    Yp = Xs @ P

    # ================================
    #             PCA 2D
    # ================================
    plt.figure()
    plt.scatter(Yp[:, 0], Yp[:, 1], c=y, cmap='jet')
    plt.title(f"PCA 2D — Canal {canal}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)
    archivo_2d = f"{imagen_prefijo}_{canal}_2d.png"
    plt.savefig(archivo_2d, dpi=300)
    plt.close()
    print(f"✔ Guardado: {archivo_2d}")

    # ================================
    #             PCA 3D
    # ================================
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(Yp[:, 0], Yp[:, 1], Yp[:, 2], c=y, cmap='jet')
    fig.colorbar(sc)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(f"PCA 3D — Canal {canal}")
    archivo_3d = f"{imagen_prefijo}_{canal}_3d.png"
    plt.savefig(archivo_3d, dpi=300)
    plt.close()
    print(f"✔ Guardado: {archivo_3d}")

# Ejecutar PCA para todos los canales
for canal, lista_vars in canales.items():
    X = datos[lista_vars].values
    generar_pca("pca", X, canal)



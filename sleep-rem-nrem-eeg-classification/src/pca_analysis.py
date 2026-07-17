# -*- coding: utf-8 -*-
"""
Created on Thu Oct  9 15:20:47 2025

@author: diego
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

#%% Leer archivo CSV
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ruta_csv = PROJECT_ROOT / "data" / "REM_NREM.csv"
datos = pd.read_csv(ruta_csv)

#%% Seleccionar variables por banda (O2)
vars_o2 = [
    "MeanP_Delta_O2","MedianF_Delta_O2","MeanF_Delta_O2","Spectral Edge_Delta_O2","PeakF_Delta_O2",
    "MeanP_Theta_O2","MedianF_Theta_O2","MeanF_Theta_O2","Spectral Edge_Theta_O2","PeakF_Theta_O2",
    "MeanP_Alpha_O2","MedianF_Alpha_O2","MeanF_Alpha_O2","Spectral Edge_Alpha_O2","PeakF_Alpha_O2",
    "MeanP_Beta_O2","MedianF_Beta_O2","MeanF_Beta_O2","Spectral Edge_Beta_O2","PeakF_Beta_O2",
    "MeanP_Gamma_O2","MedianF_Gamma_O2","MeanF_Gamma_O2","Spectral Edge_Gamma_O2","PeakF_Gamma_O2"
]

# Matriz de datos 
A = datos[vars_o2].values
A = A.astype(float)

# Etiquetas: REM=1, NREM=0
y = np.where(datos["Sleep_Stage"] == "REM", 1, 0)

#%% Centrar los datos (media 0)
As = A - A.mean(axis=0)

#%% Calcular matriz de covarianza
C = np.cov(As.T)

#%% Descomposición SVD
U, S, Vt = np.linalg.svd(C)

print("Eigenvalores de la matriz de covarianza:")
print(S)

#%% Porcentaje de varianza explicada
pi = 100 * S / np.sum(S)

plt.figure(1); plt.clf()
plt.plot(np.cumsum(pi), '-o')
plt.grid(True)
plt.title('Varianza acumulada (%)')
plt.xlabel('Número de componentes principales')
plt.ylabel('Varianza acumulada (%)')
plt.show()

#%% Varianza con 1, 3 y 5 componentes
print("Varianza con 1 componente:", round(np.cumsum(pi)[0], 2), "%")
print("Varianza con 3 componentes:", round(np.cumsum(pi)[2], 2), "%")
print("Varianza con 5 componentes:", round(np.cumsum(pi)[4], 2), "%")

#%% Proyección PCA (reducir a k=3)
k = 3
P = Vt.T[:, :k]
Y = As @ P

print("Forma de Y (n x 3):", Y.shape)

#%% Proyección 2D (PC1 vs PC2)
plt.figure(2); plt.clf()
plt.scatter(Y[:,0], Y[:,1], c=y, cmap='jet', alpha=0.7)
plt.colorbar(label='Etapa de sueño (0=NREM, 1=REM)')
plt.xlabel('Componente principal 1 (PC1)')
plt.ylabel('Componente principal 2 (PC2)')
plt.title('Proyección PCA (2D) - Datos EEG REM/NREM')
plt.grid(True)
plt.show()

#%% Proyección 3D
fig = plt.figure(3); plt.clf()
ax = fig.add_subplot(projection='3d')
sc = ax.scatter(Y[:,0], Y[:,1], Y[:,2], c=y, cmap='jet', alpha=0.7)
fig.colorbar(sc, ax=ax, label='Etapa de sueño')
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('PC3')
plt.title('Proyección PCA (3D) - EEG REM/NREM')
plt.show()
#%%
plt.imshow(C, cmap='jet')
plt.colorbar()
plt.title("Matriz de covarianza - EEG REM/NREM")
plt.savefig("covarianza_remnrem.png", dpi=150, bbox_inches="tight")

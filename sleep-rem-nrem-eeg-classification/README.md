# Clasificacion REM vs NREM con EEG

## Descripcion
Analisis de EEG para diferenciar sueno REM y NREM con estadistica descriptiva, correlacion de Pearson, PCA y regresion logistica. Incluye notebook, scripts y graficas.

## Archivos
- `src/main_analysis.py`: analisis estadistico, PCA y clasificacion.
- `src/pca_analysis.py`: reduccion de dimensionalidad con PCA.
- `docs/analysis_notebook.ipynb`: reporte en notebook.
- `assets/`: graficas exportadas.

## Datos
Coloca `REM_NREM.csv` en `data/REM_NREM.csv`. No se incluye porque es pesado para GitHub.

## Ejecutar
```bash
pip install -r requirements.txt
python src/main_analysis.py
```


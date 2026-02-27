# Fine-Tuning para Clasificación de Correos (Spam vs Ham)
 
 Proyecto de **NLP** donde se realiza **fine-tuning** de un modelo Transformer para clasificar texto en dos clases:
 
 - **ham** (no spam)
 - **spam**
 
 El trabajo principal (exploración, entrenamiento, evaluación, comparativas y bonus) está documentado en el notebook dentro de `notebooks/`.
 
 ## Objetivos
 
 - Entrenar (fine-tuning) un modelo basado en Transformers para **clasificación binaria de texto**.
 - Evaluar el rendimiento con métricas estándar (Accuracy, F1, Precision, Recall).
 - Guardar el modelo entrenado para inferencia.
 - Añadir componentes de MLOps / tracking (MLflow) y interpretabilidad (LIME) como bonus.
 - Exponer una inferencia sencilla mediante **FastAPI** y una interfaz ligera con **Streamlit**.
 
 ## Dataset
 
 Se utiliza el dataset público de HuggingFace:
 
 - `sms_spam`
 - Campo de texto: `sms`
 - Etiqueta: `label` (0 = ham, 1 = spam)
 
 En el notebook se realiza un split estratificado en:
 
 - Train
 - Validation
 - Test
 
 ## Métricas (resumen)
 
 En el notebook se muestran las métricas finales y la matriz de confusión. Como referencia, el modelo fine-tuneado alcanza un rendimiento muy alto en este dataset (Accuracy y F1 cercanos a 0.99).
 
 > Nota: los valores exactos pueden variar ligeramente según el modelo base elegido y la ejecución.
 
 ## Ejemplos de predicción

> **Nota importante:** El modelo fue entrenado con un dataset en inglés, por lo que funciona mejor con textos en ese idioma. A continuación se incluyen ejemplos en inglés para probar el clasificador:

### Ejemplos SPAM:

1. **Fake Prize:**
   ```
   CONGRATULATIONS! You have won $1,000,000 in our lottery. Click here to claim your prize now.
   ```
   - Predicción esperada: **spam**

2. **Urgent Offer:**
   ```
   LIMITED OFFER: Buy 1 get 10 FREE. Today only! Visit our store for amazing deals.
   ```
   - Predicción esperada: **spam**

3. **Bank Phishing:**
   ```
   XYZ Bank: Your account has been suspended due to suspicious activity. Verify your details immediately.
   ```
   - Predicción esperada: **spam**

### Ejemplos HAM (No Spam):

1. **Personal Message:**
   ```
   Hi, how are you? I'm writing to confirm our meeting tomorrow at 3pm at the office.
   ```
   - Predicción esperada: **ham**

2. **Work Communication:**
   ```
   Good morning team, attached is the project report you requested. Please review and send comments.
   ```
   - Predicción esperada: **ham**

3. **Real Purchase Confirmation:**
   ```
   Amazon: Your order #123-456789 has been shipped. It will arrive next Tuesday between 2pm-6pm.
   ```
   - Predicción esperada: **ham**

(En el notebook se incluyen más ejemplos y análisis cualitativo.)

 ## Estructura del repositorio
 
 ```
 Fine-Tuning-Clasificacion-Correos/
 ├── interface/
 │   ├── api.py              # Backend FastAPI para inferencia
 │   ├── app.py              # UI Streamlit (caja de texto + botón)
 │   └── run_all.py          # Script para iniciar ambos servicios automáticamente
 ├── models/
 │   └── clasfcorreos/        # Modelo/tokenizer guardados desde el notebook
 ├── notebooks/
 │   └── ft_clasificacion_correos.ipynb
 ├── requirements.txt
 └── README.md
 ```
 
 ## Cómo reproducir (entrenamiento / notebook)
 
 1. Crea/activa tu entorno.
 2. Instala dependencias:
 
    ```bash
    pip install -r requirements.txt
    ```
 
 3. Abre el notebook:
 
    - `notebooks/ft_clasificacion_correos.ipynb`
 
 4. Ejecuta las celdas para:
 
    - cargar datos
    - tokenizar
    - entrenar
    - evaluar
    - guardar el modelo en `models/clasfcorreos`
 
 ## MLflow UI (Experiment Tracking)

El proyecto incluye tracking de experimentos con MLflow para monitorizar el entrenamiento y comparar modelos.

### Acceder a la UI de MLflow

Para iniciar la interfaz web de MLflow y visualizar los experimentos:

```bash
cd "c:\Users\sferr\Desktop\Repos-Linkdn-Ensenianza\NLP-Y-MODELOS-DE-LENGUAJE\Fine-Tuning-Clasificacion-Correos"
python -m mlflow ui --backend-store-uri file:./mlruns --port 5000
```

Una vez iniciado, abre tu navegador en: **http://localhost:5000**

### Qué encontrarás en MLflow UI

- **Experiments**: Lista de experimentos (ej: `email_classification_distilbert`)
- **Runs**: Cada ejecución de entrenamiento con métricas detalladas
- **Parameters**: Configuración del modelo (learning rate, batch size, epochs)
- **Metrics**: Accuracy, F1, Precision, Recall durante el entrenamiento
- **Artifacts**: Modelos guardados y logs
- **Charts**: Visualización comparativa de métricas entre diferentes runs

### Notas importantes

- Asegúrate de haber ejecutado el notebook para generar datos de tracking
- Los experimentos se guardan en la carpeta `mlruns/`
- Para detener el servidor MLflow, presiona `Ctrl+C` en la terminal

 ## Interfaz (FastAPI + Streamlit)

La interfaz se compone de:

- **FastAPI**: expone `POST /predict` y carga el modelo desde `models/clasfcorreos`.
- **Streamlit**: UI con caja de texto y botón que llama al endpoint.

### Opción 1: Ejecutar todo automáticamente (recomendado)

Para iniciar ambos servicios con un solo comando:

```bash
cd interface
python run_all.py
```

Este script:
- Inicia FastAPI en `http://127.0.0.1:8000`
- Espera 5 segundos y luego inicia Streamlit en `http://localhost:8501`
- Verifica que los archivos necesarios existan
- Muestra instrucciones claras en consola

### Opción 2: Ejecutar manualmente (dos terminales)

#### 1) Backend (FastAPI)

Desde el root del proyecto:

```bash
uvicorn interface.api:app --reload
```

- Healthcheck: `GET http://127.0.0.1:8000/health`

#### 2) Frontend (Streamlit)

En otra terminal, desde el root del proyecto:

```bash
streamlit run interface/app.py
```

Por defecto, la UI apunta a `http://127.0.0.1:8000`.

### Notas importantes

- Asegúrate de haber ejecutado el notebook primero para generar el modelo en `models/clasfcorreos`
- Si el modelo no existe, el sistema mostrará una advertencia pero permitirá continuar
- Para detener todo, presiona `Ctrl+C` en ambas terminales (o cierra la ventana)

 ## Sección visual (flujo de fine-tuning)

Esta sección incluye dos diagramas que representan el mismo flujo completo del proceso:

**Diagrama 1:** Pipeline de fine-tuning en inglés - muestra el flujo completo desde la carga de datos hasta el despliegue del modelo.
![alt text](image.png)
**Diagrama 2:** Pipeline de fine-tuning en español - mismo contenido que el diagrama 1 pero traducido al español.
![alt text](image-1.png)
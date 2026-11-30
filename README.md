# Marginación municipal en México — simulador con IA

Proyecto final (Datatón). Categoría **Población** de [datos.gob.mx](https://www.datos.gob.mx/group/poblacion).

- **Dataset:** CONAPO, *Índices de marginación 2020* por municipio (2,469 municipios).
- **Entradas (9):** analfabetismo, sin educación básica, sin drenaje, sin electricidad, sin agua entubada,
  piso de tierra, hacinamiento, población en localidades < 5,000 hab., ingreso ≤ 2 salarios mínimos.
- **Objetivo:** grado de marginación (Muy bajo, Bajo, Medio, Alto, Muy alto).
- **Modelo:** regresión logística (scikit-learn), accuracy ≈ 97 % en prueba → `modelo.pkl`.
- **App:** Streamlit con simulador de escenarios, `predict_proba()`, panorama nacional y recomendaciones
  estratégicas generadas con la API de Groq (modelo activo detectado dinámicamente).

## Ejecutar en local
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                      # limpia datos y genera modelo.pkl
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # y pon tu GROQ_API_KEY
streamlit run app.py
```

## Despliegue (Streamlit Community Cloud)
1. Sube el repo a GitHub (`.streamlit/secrets.toml` está en `.gitignore`).
2. En share.streamlit.io crea la app apuntando a `app.py`.
3. En *Advanced settings → Secrets* pega `GROQ_API_KEY = "gsk_..."`.

## Nota metodológica
`IM_2020` es una combinación lineal exacta de las 9 variables y el grado sale de cortes fijos sobre ese
índice, por eso la precisión es tan alta. El valor de la app está en **simular escenarios** y apoyar
decisiones, no en "adivinar" un dato que ya existe.

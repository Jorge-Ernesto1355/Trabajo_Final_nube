"""Simulador de marginación municipal (CONAPO 2020) + recomendaciones con Groq."""
import json
import math
import os
import queue
import re
import threading
import time
import unicodedata
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx

ROOT = Path(__file__).parent
ORDEN = ["Muy bajo", "Bajo", "Medio", "Alto", "Muy alto"]
COLORES = ["#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#c0392b"]
ESCALA = alt.Scale(domain=ORDEN, range=COLORES)
C_REAL, C_SIM, C_EST = "#2f5d8a", "#c8741a", "#4b5563"  # real · simulado · estimado por el modelo

ETIQUETAS = {
    "ANALF": "Población analfabeta (15+ años)",
    "SBASC": "Población 15+ sin educación básica completa",
    "OVSDE": "Viviendas sin drenaje ni excusado",
    "OVSEE": "Viviendas sin energía eléctrica",
    "OVSAE": "Viviendas sin agua entubada",
    "OVPT": "Viviendas con piso de tierra",
    "VHAC": "Viviendas con hacinamiento",
    "PL_5000": "Población en localidades de < 5,000 hab.",
    "PO2SM": "Población con ingreso ≤ 2 salarios mínimos",
}
GRUPOS = {
    "Educación": ["ANALF", "SBASC"],
    "Vivienda": ["OVSDE", "OVSEE", "OVSAE", "OVPT", "VHAC"],
    "Ingreso y ubicación": ["PO2SM", "PL_5000"],
}
VIVIENDA = GRUPOS["Vivienda"]

st.set_page_config(page_title="Marginación municipal · México", page_icon=":material/map:", layout="wide")


# ───────────────────────────── carga de datos y modelo ─────────────────────────────
@st.cache_data
def cargar_datos() -> pd.DataFrame:
    ruta = ROOT / "data" / "municipios_limpio.csv"
    if not ruta.exists():
        import train

        train.main()
    return pd.read_csv(ruta)


@st.cache_resource
def cargar_modelo():
    try:
        return joblib.load(ROOT / "modelo.pkl")
    except Exception:  # versión de scikit-learn distinta a la del entrenamiento
        import train

        train.main()
        return joblib.load(ROOT / "modelo.pkl")


@st.cache_data
def cargar_metricas() -> dict:
    ruta = ROOT / "metricas.json"
    return json.loads(ruta.read_text()) if ruta.exists() else {}


df = cargar_datos()
bundle = cargar_modelo()
metricas = cargar_metricas()
modelo, im_model, cortes = bundle["model"], bundle["im_model"], bundle["cortes_im"]
FEATURES = bundle["features"]


def proba(x: dict) -> np.ndarray:
    """Probabilidades por grado, siempre en el orden Muy bajo → Muy alto."""
    p = modelo.predict_proba(pd.DataFrame([x], columns=FEATURES))[0]
    d = dict(zip(modelo.classes_, p))
    return np.array([d[g] for g in ORDEN])


def indice(x: dict) -> float:
    return float(im_model.predict(pd.DataFrame([x], columns=FEATURES))[0])


# ───────────────────────────── Groq ─────────────────────────────
GROQ_URL = "https://api.groq.com/openai/v1"
PREFERIDOS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]
EXCLUIR = ("whisper", "guard", "tts", "orpheus", "playai", "embed", "safeguard", "allam")


def groq_key() -> str | None:
    try:
        k = st.secrets.get("GROQ_API_KEY")
    except Exception:
        k = None
    return k or os.environ.get("GROQ_API_KEY") or st.session_state.get("groq_key_input") or None


@st.cache_data(ttl=600, show_spinner=False)
def modelos_activos(key: str) -> list[str]:
    """Detecta dinámicamente qué modelos de chat están activos en la cuenta."""
    r = requests.get(f"{GROQ_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    r.raise_for_status()
    ids = [
        m["id"]
        for m in r.json().get("data", [])
        if m.get("active", True) and not any(t in m["id"].lower() for t in EXCLUIR)
    ]
    ordenados = [m for m in PREFERIDOS if m in ids] + [m for m in ids if m not in PREFERIDOS]
    return ordenados


def _leer_stream(r: requests.Response, avisar, cancelar: threading.Event) -> str:
    """Lee la respuesta de Groq pedazo por pedazo y avisa conforme llega."""
    partes = []
    for linea in r.iter_lines():
        if cancelar.is_set():
            break
        if not linea.startswith(b"data:"):
            continue
        dato = linea[5:].strip()
        if dato == b"[DONE]":
            return "".join(partes)
        evento = json.loads(dato)
        if "error" in evento:
            raise ValueError(str(evento["error"])[:200])
        if not evento.get("choices"):
            continue
        delta = evento["choices"][0].get("delta", {})
        if delta.get("reasoning"):
            avisar("razonando", None)
        if delta.get("content"):
            partes.append(delta["content"])
            avisar("texto", delta["content"])
    raise ValueError("la respuesta se cortó antes de terminar")


def _trabajo_groq(key: str, sistema: str, usuario: str, eventos: queue.Queue, cancelar: threading.Event):
    """Corre en un hilo aparte: prueba los modelos activos en orden (con reintento) hasta que uno responda."""

    def avisar(tipo, valor):
        eventos.put((tipo, valor))

    ultimo_error = "sin modelos disponibles"
    try:
        modelos = modelos_activos(key)[:4]
        avisar("modelos", len(modelos))
        for mid in modelos:
            cuerpo = {
                "model": mid,
                "temperature": 0.4,
                "max_tokens": 1500,
                "stream": True,
                "messages": [
                    {"role": "system", "content": sistema},
                    {"role": "user", "content": usuario},
                ],
            }
            if mid.startswith("openai/gpt-oss"):
                cuerpo["reasoning_effort"] = "low"  # respuestas más rápidas
            for intento in range(1, 4):  # Groq a veces deja colgada una llamada: timeout corto + reintento
                if cancelar.is_set():
                    return
                avisar("intento", (mid, intento))
                try:
                    with requests.post(
                        f"{GROQ_URL}/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json=cuerpo,
                        timeout=12,
                        stream=True,
                    ) as r:
                        if not r.ok:
                            ultimo_error = f"{mid}: HTTP {r.status_code} {r.text[:200]}"
                            avisar("fallo", f"`{mid}` respondió HTTP {r.status_code}")
                            if r.status_code in (400, 401, 403, 404):
                                break  # no tiene caso reintentar el mismo modelo
                            continue
                        texto = _leer_stream(r, avisar, cancelar)
                except (requests.RequestException, ValueError) as e:
                    ultimo_error = f"{mid}: {type(e).__name__} {e}"[:250]
                    avisar("fallo", f"`{mid}` no completó la respuesta (intento {intento})")
                    continue
                if texto.strip():
                    avisar("fin", (texto, mid))
                    return
                ultimo_error = f"{mid}: respuesta vacía"
                avisar("fallo", f"`{mid}` devolvió una respuesta vacía")
        avisar("error", ultimo_error)
    except Exception as e:  # cualquier otro fallo debe llegar a la pantalla, no morir en el hilo
        avisar("error", str(e))


GIROS = "·✢✳✶✻✽✻✶✳✢"
PALABRAS = {
    "buscando": ["Conectando con Groq", "Buscando modelos", "Preparando todo"],
    "esperando": ["Enviando el perfil", "Esperando al modelo", "Calentando motores"],
    "razonando": ["Pensando", "Analizando indicadores", "Cruzando datos", "Ponderando carencias", "Atando cabos"],
    "escribiendo": ["Redactando", "Armando el diagnóstico", "Priorizando acciones", "Afinando ideas", "Dando forma al plan"],
}


def groq_generar_en_vivo(key: str, sistema: str, usuario: str) -> tuple[str, str, float]:
    """Genera con Groq mostrando en pantalla el avance: estado animado, modelo en uso y texto conforme llega."""
    estado_ui, pasos_ui, texto_ui = st.empty(), st.empty(), st.empty()
    eventos: queue.Queue = queue.Queue()
    cancelar = threading.Event()
    hilo = threading.Thread(target=_trabajo_groq, args=(key, sistema, usuario, eventos, cancelar), daemon=True)
    add_script_run_ctx(hilo)

    pasos = ["✓ Perfil del municipio y escenario preparados"]
    fase, modelo_actual, texto = "buscando", None, ""
    inicio = time.monotonic()
    hilo.start()
    try:
        while True:
            try:
                pendientes = [eventos.get(timeout=0.12)]
            except queue.Empty:
                pendientes = []
            while not eventos.empty():
                pendientes.append(eventos.get())

            for tipo, valor in pendientes:
                if tipo == "modelos":
                    pasos.append(f"✓ {valor} modelos disponibles detectados en Groq")
                elif tipo == "intento":
                    modelo_actual, intento = valor
                    fase, texto = "esperando", ""
                    pasos.append(f"→ Consultando `{modelo_actual}`" + (f" (intento {intento})" if intento > 1 else ""))
                elif tipo == "razonando" and fase == "esperando":
                    fase = "razonando"
                    pasos.append("✓ El modelo recibió los datos y está razonando")
                elif tipo == "texto":
                    if fase != "escribiendo":
                        fase = "escribiendo"
                        pasos.append(f"✓ Primeras palabras recibidas a los {time.monotonic() - inicio:.1f} s")
                    texto += valor
                elif tipo == "fallo":
                    fase, texto = "esperando", ""
                    pasos.append(f"✗ {valor}")
                elif tipo == "fin":
                    for caja in (estado_ui, pasos_ui, texto_ui):
                        caja.empty()
                    return valor[0], valor[1], time.monotonic() - inicio
                elif tipo == "error":
                    estado_ui.empty()
                    texto_ui.empty()
                    raise RuntimeError(valor)

            t = time.monotonic() - inicio
            palabra = PALABRAS[fase][int(t / 1.8) % len(PALABRAS[fase])]
            detalle = f"{t:.0f} s" + (f" · {len(texto.split())} palabras" if texto else "")
            estado_ui.markdown(
                f":orange[**{GIROS[int(t * 8) % len(GIROS)]} {palabra}…**] :gray[({detalle})]  \n"
                + (f":gray[Modelo en uso:] `{modelo_actual}`" if modelo_actual else ":gray[Eligiendo modelo…]")
            )
            pasos_ui.caption("  \n".join(pasos))
            if texto:
                texto_ui.markdown(texto + " ▌")
            else:
                texto_ui.empty()
    finally:
        cancelar.set()  # si el usuario mueve algo a media generación, el hilo se detiene


# ───────────────────────────── lugares mencionados en la petición ─────────────────────────────
ALIAS_ESTADOS = {"edomex": "Estado de México", "edo. de mexico": "Estado de México", "cdmx": "Ciudad de México"}
# nombres de municipios que también son palabras comunes: solo cuentan con "municipio de …" o junto a su estado
AMBIGUOS = {
    "centro", "progreso", "victoria", "union", "la union", "reforma", "libertad", "la libertad", "independencia",
    "la independencia", "trabajo", "salvador", "el salvador", "paz", "la paz", "valle", "union hidalgo", "mexico",
}


def normalizar(t: str) -> str:
    """Minúsculas y sin acentos, para comparar nombres."""
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if not unicodedata.combining(c))


def detectar_lugares(texto: str, datos: pd.DataFrame, estado_actual: str) -> list[tuple[str, str | int]]:
    """Devuelve los estados y municipios nombrados en el texto: ("estado", nombre) o ("municipio", CVE_MUN)."""
    t = normalizar(texto)
    if not t.strip():
        return []

    nombres_estado = {normalizar(e): e for e in datos["NOM_ENT"].unique()}
    nombres_estado.update(ALIAS_ESTADOS)
    municipios: dict[str, list] = {}
    for r in datos.itertuples():
        municipios.setdefault(normalizar(r.NOM_MUN), []).append(r)

    ocupado: list[tuple[int, int]] = []
    hallados: list[tuple[int, str, str]] = []  # (posición, tipo, nombre normalizado)
    candidatos = [(n, "estado") for n in nombres_estado] + [(n, "municipio") for n in municipios]
    for nombre, tipo in sorted(candidatos, key=lambda c: (-len(c[0]), c[1])):  # primero los nombres más largos
        if nombre not in t:
            continue
        for m in re.finditer(rf"(?<!\w){re.escape(nombre)}(?!\w)", t):
            if any(m.start() < f and m.end() > i for i, f in ocupado):
                continue
            explicito = re.search(r"municipio (de |del )?$", t[: m.start()]) is not None
            if tipo == "municipio" and not explicito and (len(nombre) < 5 or nombre in AMBIGUOS):
                continue
            ocupado.append((m.start(), m.end()))
            hallados.append((m.start(), tipo, nombre))

    estados_citados = {nombres_estado[n] for _, tipo, n in hallados if tipo == "estado"}
    lugares, estados_cubiertos = [], set()
    for _, tipo, nombre in sorted(hallados):
        if tipo != "municipio":
            continue
        opciones = municipios[nombre]
        preferidas = (
            [r for r in opciones if r.NOM_ENT in estados_citados]
            or [r for r in opciones if r.NOM_ENT == estado_actual]
            or opciones
        )
        elegido = max(preferidas, key=lambda r: r.POB_TOT)
        estados_cubiertos.add(elegido.NOM_ENT)  # "Culiacán, Sinaloa" pide el municipio, no además todo el estado
        lugares.append(("municipio", int(elegido.CVE_MUN)))
    lugares += [("estado", e) for e in sorted(estados_citados - estados_cubiertos)]
    return list(dict.fromkeys(lugares))[:4]


# ───────────────────────────── barra lateral ─────────────────────────────
st.sidebar.header("Controles")
st.sidebar.caption("Los controles son **simulados**: parten del dato real del municipio y tú lo cambias para ver qué pasaría.")
estados = sorted(df["NOM_ENT"].unique())
estado = st.sidebar.selectbox("Estado", estados, index=estados.index("Oaxaca"))
sub = df[df["NOM_ENT"] == estado].sort_values("NOM_MUN")
municipio = st.sidebar.selectbox("Municipio", sub["NOM_MUN"].tolist())
fila = sub[sub["NOM_MUN"] == municipio].iloc[0]
cve = int(fila["CVE_MUN"])
base = {f: round(float(fila[f]), 1) for f in FEATURES}
maximos = {f: float(math.ceil(df[f].max())) for f in FEATURES}


def k(f: str) -> str:
    return f"s_{cve}_{f}"


for f in FEATURES:  # inicializa los sliders sin pasar `value` (permite cambiarlos con botones)
    if k(f) not in st.session_state:
        st.session_state[k(f)] = base[f]


def aplicar_factor(feats: list[str], factor: float):
    for f in feats:
        st.session_state[k(f)] = round(base[f] * factor, 1)


c1, c2 = st.sidebar.columns(2)
c1.button("Restablecer", icon=":material/restart_alt:", on_click=aplicar_factor, args=(FEATURES, 1.0), width="stretch")
c2.button("−50% todo", on_click=aplicar_factor, args=(FEATURES, 0.5), width="stretch")
st.sidebar.button(
    "−50% carencias de vivienda", on_click=aplicar_factor, args=(VIVIENDA, 0.5), width="stretch"
)

sim = {}
for grupo, feats in GRUPOS.items():
    st.sidebar.markdown(f"**{grupo}**")
    for f in feats:
        sim[f] = st.sidebar.slider(
            f"{ETIQUETAS[f]} (%)",
            0.0,
            maximos[f],
            step=0.1,
            format="%.1f",
            key=k(f),
            help=f"Dato REAL del municipio (CONAPO 2020): {base[f]}%. El slider es tu valor simulado.",
        )

with st.sidebar.expander("API key de Groq", icon=":material/key:"):
    if groq_key() and not st.session_state.get("groq_key_input"):
        st.success("Clave cargada desde st.secrets / variable de entorno.")
    st.text_input("Pega tu clave (solo vive en esta sesión)", type="password", key="groq_key_input")

# ───────────────────────────── cálculos del escenario ─────────────────────────────
p_base, p_sim = proba(base), proba(sim)
g_base, g_sim = ORDEN[int(p_base.argmax())], ORDEN[int(p_sim.argmax())]
im_base, im_sim = indice(base), indice(sim)
cambio = any(abs(sim[f] - base[f]) > 0.06 for f in FEATURES)
delta_grados = ORDEN.index(g_base) - ORDEN.index(g_sim)  # >0 = mejora

# Índice de bienestar (0-100): el IMN_2020 de CONAPO (= IM / 63.86) expresado en escala de 100.
IM_TOPE = float((df["IM_2020"] / df["IMN_2020"]).median())
df["BIEN"] = df["IMN_2020"] * 100
bien_real = float(fila["IMN_2020"]) * 100
bien_sim = im_sim / IM_TOPE * 100
bien_nac = float(df["BIEN"].mean())

# ───────────────────────────── encabezado ─────────────────────────────
st.title("Marginación municipal en México")
st.caption(
    "Fuente: CONAPO, Índices de marginación 2020 (datos.gob.mx · categoría Población). "
    "Los datos del municipio son reales; los escenarios que armas con los controles son simulaciones y las cifras del modelo son estimaciones."
)

tab_sim, tab_pan, tab_ia, tab_mod = st.tabs(
    [":material/tune: Simulador", ":material/bar_chart: Panorama nacional", ":material/lightbulb: Recomendaciones", ":material/info: Sobre el modelo"]
)

# ───────────────────────────── 1. SIMULADOR ─────────────────────────────
with tab_sim:
    st.subheader(f"{fila['NOM_MUN']}, {estado}")

    # Leyenda: qué es real, qué es simulado y qué calcula el modelo
    def _chip(color, titulo, texto):
        return (
            f"<div style='border-left:4px solid {color};padding:2px 0 2px 10px'>"
            f"<div style='font-weight:600;color:{color};font-size:.85rem;letter-spacing:.03em'>{titulo}</div>"
            f"<div style='font-size:.85rem;color:#4b5563'>{texto}</div></div>"
        )

    l1, l2, l3 = st.columns(3)
    l1.markdown(_chip(C_REAL, "DATO REAL", "Publicado por CONAPO (2020)."), unsafe_allow_html=True)
    l2.markdown(_chip(C_SIM, "DATO SIMULADO", "Lo que tú cambias en los controles."), unsafe_allow_html=True)
    l3.markdown(_chip(C_EST, "ESTIMADO", "Lo calcula el modelo a partir de los datos."), unsafe_allow_html=True)
    st.write("")

    with st.expander(":material/help: ¿Qué es el Índice de Marginación (IM) y cómo leerlo?", expanded=not cambio):
        st.markdown(
            f"""
- El **IM** es un número que resume en un solo valor qué tan carente está un municipio de educación, vivienda, ingresos y acceso a servicios.
- **Más alto = MENOS marginación** (mejor). Más bajo = más marginación. Por ejemplo, el IM oficial de este municipio es **{fila['IM_2020']:.1f}**.
- El **grado** (Muy bajo, Bajo, Medio, Alto, Muy alto) se obtiene al comparar el IM contra cortes fijos. Cada vez que el IM cruza un corte, el municipio cambia de grado.
- **Índice estimado (IM)** = el IM que el modelo calcula con los valores de los controles. Si no mueves nada, sale casi igual al oficial. Si los mueves, te dice *cuánto cambiaría* el IM en ese escenario hipotético.
- El **índice de bienestar** es el mismo IM pero en escala de 0 a 100 (el IM normalizado de CONAPO × 100), para leerlo como una calificación: **100 = lo mejor posible, 0 = lo peor**. No es un índice oficial aparte: es otra forma de presentar el IM.
- Cada punto de IM se suma o se resta según el peso de cada carencia. Reducir una carencia sube el IM; por eso el ranking de abajo mide “puntos de IM ganados”.
"""
        )

    st.markdown(f"<span style='color:{C_REAL};font-weight:600'>Datos reales del municipio</span>", unsafe_allow_html=True)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Población (Censo 2020)", f"{int(fila['POB_TOT']):,}", help="Dato real del Censo 2020.")
    r2.metric("Grado de marginación oficial", fila["GM_2020"], help="Dato real publicado por CONAPO.")
    r3.metric("IM oficial (CONAPO)", f"{fila['IM_2020']:.1f}", help="Dato real. Más alto = menos marginación.")
    r4.metric("Bienestar real (0 a 100)", f"{bien_real:.1f}", help="IM normalizado de CONAPO × 100. Más alto = mejor.")

    st.markdown(
        f"<span style='color:{C_EST};font-weight:600'>Estimación del modelo con los valores de tu escenario</span>"
        + (f" <span style='color:{C_SIM}'>(incluye cambios simulados)</span>" if cambio else " <span style='color:#6b7280'>(sin cambios: coincide con la realidad)</span>"),
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Índice estimado (IM)",
        f"{im_sim:.1f}",
        f"{im_sim - im_base:+.1f} pts vs. situación real" if cambio else None,
        help="Calculado por el modelo con los valores de los controles. Más alto = MENOS marginación.",
    )
    if cambio and delta_grados != 0:
        txt = f"{'mejora' if delta_grados > 0 else 'empeora'} {abs(delta_grados)} grado(s)"
        m2.metric("Grado estimado", g_sim, txt, delta_color="normal" if delta_grados > 0 else "inverse",
                  help="Grado que el modelo predice para el escenario.")
    else:
        m2.metric("Grado estimado", g_sim, help="Grado que el modelo predice para el escenario.")
    m3.metric(
        "Bienestar estimado (0 a 100)",
        f"{bien_sim:.1f}",
        f"{bien_sim - bien_real:+.1f} pts vs. situación real" if cambio else None,
        help="El índice estimado convertido a escala de 100. Más alto = mejor.",
    )
    m4.metric("Confianza del modelo", f"{p_sim.max():.0%}", help="Probabilidad que el modelo asigna al grado estimado.")

    # ── ÍNDICE DE BIENESTAR ──
    st.markdown("---")
    st.markdown("## Índice de bienestar")
    st.markdown(
        "Es una calificación de **0 a 100** que resume qué tan bien vive la población del municipio en educación, "
        "vivienda, servicios e ingreso. **Más alto = más bienestar.** Se obtiene del IM de CONAPO, "
        "así que la parte real viene de los datos oficiales y la parte simulada de tu escenario."
    )
    pct_real = (df["BIEN"] < bien_real).mean() * 100
    pct_sim = (df["BIEN"] < bien_sim).mean() * 100
    lugar_real = int((df["BIEN"] > bien_real).sum()) + 1
    lugar_sim = int((df["BIEN"] > bien_sim).sum()) + 1
    coef_b = dict(zip(FEATURES, im_model.coef_))
    resta = sorted(((ETIQUETAS[f], -coef_b[f] * sim[f] / IM_TOPE * 100) for f in FEATURES), key=lambda t: -t[1])
    techo = float(im_model.intercept_) / IM_TOPE * 100

    hist_df = df[["BIEN"]].copy()
    marcas = [{"Marca": "Real (este municipio)", "Valor": bien_real}, {"Marca": "Promedio nacional", "Valor": bien_nac}]
    if cambio:
        marcas.append({"Marca": "Simulado (tu escenario)", "Valor": bien_sim})
    mk = pd.DataFrame(marcas)
    hb, tb = st.columns([3, 2])
    with hb:
        hist = alt.Chart(hist_df).mark_bar(color="#d5dae1").encode(
            x=alt.X("BIEN:Q", bin=alt.Bin(maxbins=32), title="Índice de bienestar (0 a 100)"),
            y=alt.Y("count()", title="Número de municipios"),
        )
        reglas = alt.Chart(mk).mark_rule(strokeWidth=3).encode(
            x="Valor:Q",
            color=alt.Color(
                "Marca:N",
                scale=alt.Scale(
                    domain=["Real (este municipio)", "Promedio nacional", "Simulado (tu escenario)"],
                    range=[C_REAL, "#6b7280", C_SIM],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Marca", alt.Tooltip("Valor:Q", format=".1f")],
        )
        st.altair_chart((hist + reglas).properties(height=320), width="stretch")
    with tb:
        st.markdown("**Cómo leer la gráfica**")
        st.markdown(
            "Cada barra gris cuenta cuántos municipios de México tienen ese nivel de bienestar. "
            "Las líneas de color marcan dónde cae este municipio."
        )
        comp_txt = "por debajo" if bien_real < bien_nac else "por encima"
        st.markdown(
            f"- Con **{bien_real:.1f}** de 100, está {comp_txt} del promedio nacional (**{bien_nac:.1f}**) y "
            f"supera al **{pct_real:.0f}%** de los municipios (lugar {lugar_real:,} de {len(df):,})."
        )
        st.markdown(
            f"- **Por qué tiene ese puntaje:** lo que más le resta es *{resta[0][0].lower()}* (−{resta[0][1]:.1f} pts), "
            f"seguido de *{resta[1][0].lower()}* (−{resta[1][1]:.1f} pts). "
            f"Sin ninguna carencia llegaría a unos {techo:.0f} puntos."
        )
        if cambio:
            st.markdown(
                f"- **En tu escenario** sube a **{bien_sim:.1f}** ({bien_sim - bien_real:+.1f}): superaría al "
                f"**{pct_sim:.0f}%** de los municipios y pasaría al lugar {lugar_sim:,}."
            )
        else:
            st.markdown("- Mueve los controles de la izquierda para ver cómo cambiaría su lugar en esta gráfica.")

    # ── PROTAGONISTA: qué mejora pesa más ──
    coef = dict(zip(FEATURES, im_model.coef_))
    imp = pd.DataFrame(
        {
            "Variable": [ETIQUETAS[f] for f in FEATURES],
            "Ahora": [sim[f] for f in FEATURES],
            "Despues": [sim[f] * 0.5 for f in FEATURES],
            "Ganancia": [-coef[f] * 0.5 * sim[f] for f in FEATURES],
        }
    ).sort_values("Ganancia", ascending=False).reset_index(drop=True)
    top1 = imp.iloc[0]
    tot = imp["Ganancia"].sum()

    st.markdown("---")
    st.markdown("## ¿Qué mejora pesa más?")
    st.markdown(
        "Imagina que **reducimos a la mitad una sola carencia** (por ejemplo, de 40% a 20% de viviendas sin agua). "
        "La gráfica muestra **cuántos puntos subiría el índice IM** en cada caso. "
        "**Barra más larga = esa mejora rinde más.** "
        f"Es un <span style='color:{C_EST};font-weight:600'>cálculo estimado</span> sobre "
        f"<span style='color:{C_SIM};font-weight:600'>los valores de tu escenario</span>.",
        unsafe_allow_html=True,
    )
    if top1["Ganancia"] > 0.005:
        st.success(
            f"**Mayor palanca: {top1['Variable']}.** Bajarla de **{top1['Ahora']:.1f}%** a **{top1['Despues']:.1f}%** "
            f"suma **+{top1['Ganancia']:.1f} puntos de IM**, "
            f"es decir **{top1['Ganancia'] / tot:.0%}** de lo que lograría mejorar todas las carencias a la mitad (+{tot:.1f} pts)."
        )
    else:
        st.info("En este escenario las carencias ya son casi nulas: no hay mejoras relevantes que simular.")

    ch2 = (
        alt.Chart(imp)
        .mark_bar(cornerRadiusEnd=4, size=26)
        .encode(
            y=alt.Y("Variable:N", sort=list(imp["Variable"]), title=None, axis=alt.Axis(labelLimit=420, labelFontSize=13)),
            x=alt.X("Ganancia:Q", title="Puntos de IM que se ganan al reducir esa carencia a la mitad"),
            color=alt.condition(alt.datum.Variable == top1["Variable"], alt.value(C_EST), alt.value("#b8bfc9")),
            tooltip=[
                alt.Tooltip("Variable:N", title="Carencia"),
                alt.Tooltip("Ahora:Q", title="% en tu escenario", format=".1f"),
                alt.Tooltip("Despues:Q", title="% si se reduce a la mitad", format=".1f"),
                alt.Tooltip("Ganancia:Q", title="Puntos de IM ganados", format=".2f"),
            ],
        )
    )
    etiquetas = ch2.mark_text(align="left", dx=5, fontSize=13, fontWeight="bold").encode(
        text=alt.Text("Ganancia:Q", format="+.2f"), color=alt.value("#374151")
    )
    st.altair_chart((ch2 + etiquetas).properties(height=380), width="stretch")
    st.caption(
        "Cómo se calcula: cada carencia tiene un “peso” en la fórmula del IM. Ganancia = peso × (la mitad del % actual). "
        "Las carencias que hoy son altas y pesan mucho en la fórmula son las que más rinden."
    )

    st.markdown("---")
    st.markdown("### Probabilidad de cada grado de marginación")
    st.caption(
        "Barras azules = el modelo aplicado a los **datos reales** del municipio. "
        "Barras naranjas = el modelo aplicado a **tu escenario simulado** (aparecen al mover los controles). "
        "Entre más alta la barra, más probable es ese grado."
    )
    izq, der = st.columns([3, 2])
    with izq:
        filas = [{"Escenario": "Real (datos CONAPO)", "Grado": g, "Probabilidad": float(v)} for g, v in zip(ORDEN, p_base)]
        if cambio:
            filas += [{"Escenario": "Simulado (tu escenario)", "Grado": g, "Probabilidad": float(v)} for g, v in zip(ORDEN, p_sim)]
        pdf = pd.DataFrame(filas)
        chart = (
            alt.Chart(pdf)
            .mark_bar()
            .encode(
                x=alt.X("Grado:N", sort=ORDEN, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Escenario:N",
                y=alt.Y("Probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "Escenario:N",
                    scale=alt.Scale(domain=["Real (datos CONAPO)", "Simulado (tu escenario)"], range=[C_REAL, C_SIM]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Escenario", "Grado", alt.Tooltip("Probabilidad:Q", format=".1%")],
            )
            .properties(height=300)
        )
        st.altair_chart(chart, width="stretch")
        gr_real = ORDEN[int(p_base.argmax())]
        txt_p = (
            f"**Qué dice esta gráfica:** con los datos reales el modelo ve más probable el grado **{gr_real}** "
            f"({p_base.max():.0%}). "
        )
        if cambio:
            txt_p += (
                f"Con tu escenario el grado más probable es **{g_sim}** ({p_sim.max():.0%}). "
                + ("La barra se mueve hacia grados más favorables porque bajaste carencias." if delta_grados > 0
                   else "El grado no cambia: las carencias bajaron, pero el índice aún no cruza el siguiente corte."
                   if delta_grados == 0 else "La barra se mueve hacia grados menos favorables porque subiste carencias.")
            )
        else:
            txt_p += "Casi toda la probabilidad se concentra en un solo grado porque el IM cae claramente dentro de uno de los cortes."
        st.markdown(txt_p)

    with der:
        idx = ORDEN.index(g_sim)
        if idx == 0:
            st.success("El escenario ya está en el grado más favorable (Muy bajo).")
        else:
            umbral = cortes[ORDEN[idx]]
            falta = umbral - im_sim
            if falta > 0:
                st.info(
                    f"**¿Qué falta para subir de grado?**\n\nPara pasar de **{g_sim}** a **{ORDEN[idx - 1]}** "
                    f"el índice debe llegar a **{umbral:.1f}**. Hoy el índice estimado es {im_sim:.1f}: "
                    f"faltan **{falta:.1f} puntos**."
                )
            else:
                st.info(f"El escenario está justo en el borde entre **{g_sim}** y **{ORDEN[idx - 1]}**.")

    st.markdown("### Brecha frente al país y frente a los municipios “Muy bajo”")
    st.caption("Barra naranja = tu escenario simulado. Gris y verde = promedios reales calculados con los datos de CONAPO.")
    prom_nac = df[FEATURES].mean()
    prom_mb = df[df["GM_2020"] == "Muy bajo"][FEATURES].mean()
    comp = pd.concat(
        [
            pd.DataFrame({"Variable": [ETIQUETAS[f] for f in FEATURES], "Valor": [sim[f] for f in FEATURES], "Serie": "Este municipio (escenario)"}),
            pd.DataFrame({"Variable": [ETIQUETAS[f] for f in FEATURES], "Valor": prom_nac.values, "Serie": "Promedio nacional"}),
            pd.DataFrame({"Variable": [ETIQUETAS[f] for f in FEATURES], "Valor": prom_mb.values, "Serie": "Promedio “Muy bajo”"}),
        ]
    )
    ch3 = (
        alt.Chart(comp)
        .mark_bar()
        .encode(
            y=alt.Y("Variable:N", title=None, sort=[ETIQUETAS[f] for f in FEATURES], axis=alt.Axis(labelLimit=300)),
            yOffset="Serie:N",
            x=alt.X("Valor:Q", title="% de la población / viviendas"),
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(
                    domain=["Este municipio (escenario)", "Promedio nacional", "Promedio “Muy bajo”"],
                    range=[C_SIM, "#9aa5b1", "#2a9d8f"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Variable", "Serie", alt.Tooltip("Valor:Q", format=".1f")],
        )
        .properties(height=420)
    )
    st.altair_chart(ch3, width="stretch")
    dif = {f: sim[f] - prom_mb[f] for f in FEATURES}
    peor = max(dif, key=dif.get)
    mejor = min(dif, key=dif.get)
    st.markdown(
        f"**Qué dice esta gráfica:** compara cada carencia del municipio con el promedio nacional y con el de los municipios "
        f"“Muy bajo” (la meta). La mayor distancia está en *{ETIQUETAS[peor].lower()}*: "
        f"{sim[peor]:.1f}% frente a {prom_mb[peor]:.1f}% de la meta. "
        + (f"En cambio, en *{ETIQUETAS[mejor].lower()}* está más cerca de la meta ({sim[mejor]:.1f}% vs. {prom_mb[mejor]:.1f}%)."
           if dif[mejor] < dif[peor] else "")
    )

# ───────────────────────────── 2. PANORAMA ─────────────────────────────
with tab_pan:
    alto = df["GM_2020"].isin(["Alto", "Muy alto"])
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Municipios analizados", f"{len(df):,}")
    n2.metric("Municipios con marginación Alta/Muy alta", f"{alto.sum():,}", f"{alto.mean():.0%} del total", delta_color="off")
    n3.metric("Personas en esos municipios", f"{df.loc[alto, 'POB_TOT'].sum() / 1e6:.1f} M")
    n4.metric("Municipios “Muy alto”", f"{(df['GM_2020'] == 'Muy alto').sum():,}")

    a, b = st.columns(2)
    with a:
        st.markdown("##### Municipios por grado de marginación")
        cnt = df["GM_2020"].value_counts().reindex(ORDEN).reset_index()
        cnt.columns = ["Grado", "Municipios"]
        st.altair_chart(
            alt.Chart(cnt)
            .mark_bar()
            .encode(
                x=alt.X("Grado:N", sort=ORDEN, title=None, axis=alt.Axis(labelAngle=0)),
                y="Municipios:Q",
                color=alt.Color("Grado:N", scale=ESCALA, legend=None),
                tooltip=["Grado", "Municipios"],
            )
            .properties(height=320),
            width="stretch",
        )
        mas = cnt.loc[cnt["Municipios"].idxmax()]
        st.markdown(
            f"**Por qué se ve así:** el grado más común es **{mas['Grado']}** ({int(mas['Municipios']):,} municipios, "
            f"{mas['Municipios'] / len(df):.0%}). Los grados Alto y Muy alto suman {int(alto.sum()):,} municipios, "
            f"pero ahí vive solo el {df.loc[alto, 'POB_TOT'].sum() / df['POB_TOT'].sum():.0%} de la población del país: son municipios más pequeños (mediana de {df.loc[alto, 'POB_TOT'].median():,.0f} habitantes frente a {df['POB_TOT'].median():,.0f} en todo el país)."
        )
    with b:
        st.markdown("##### % de municipios con marginación Alta o Muy alta, por estado")
        est = (alto.groupby(df["NOM_ENT"]).mean() * 100).reset_index()
        est.columns = ["Estado", "Porcentaje"]
        st.altair_chart(
            alt.Chart(est)
            .mark_bar()
            .encode(
                y=alt.Y("Estado:N", sort="-x", title=None),
                x=alt.X("Porcentaje:Q", title="% de municipios"),
                color=alt.condition(
                    alt.datum.Estado == estado, alt.value(C_SIM), alt.value("#b8bfc9")
                ),
                tooltip=["Estado", alt.Tooltip("Porcentaje:Q", format=".0f")],
            )
            .properties(height=520),
            width="stretch",
        )
        e_top = est.loc[est["Porcentaje"].idxmax()]
        e_sel = est.loc[est["Estado"] == estado, "Porcentaje"].iloc[0]
        st.markdown(
            f"**Por qué se ve así:** {e_top['Estado']} encabeza la lista con {e_top['Porcentaje']:.0f}% de sus municipios en "
            f"grado Alto o Muy alto. **{estado}** (en naranja) tiene {e_sel:.0f}%, lugar "
            f"{int((est['Porcentaje'] > e_sel).sum()) + 1} de {len(est)}."
        )

    st.markdown("##### Bienestar promedio por estado (0 a 100)")
    bs = df.groupby("NOM_ENT")["BIEN"].mean().sort_values(ascending=False).reset_index()
    bs.columns = ["Estado", "Bienestar"]
    st.altair_chart(
        alt.Chart(bs)
        .mark_bar()
        .encode(
            y=alt.Y("Estado:N", sort="-x", title=None),
            x=alt.X("Bienestar:Q", title="Índice de bienestar promedio", scale=alt.Scale(domain=[0, 100])),
            color=alt.condition(alt.datum.Estado == estado, alt.value(C_SIM), alt.value("#b8bfc9")),
            tooltip=["Estado", alt.Tooltip("Bienestar:Q", format=".1f")],
        )
        .properties(height=560),
        width="stretch",
    )
    b_sel = float(bs.loc[bs["Estado"] == estado, "Bienestar"].iloc[0])
    st.markdown(
        f"**Qué dice esta gráfica:** es el promedio del índice de bienestar de los municipios de cada estado. "
        f"{bs.iloc[0]['Estado']} tiene el más alto ({bs.iloc[0]['Bienestar']:.1f}) y {bs.iloc[-1]['Estado']} el más bajo "
        f"({bs.iloc[-1]['Bienestar']:.1f}). **{estado}** marca {b_sel:.1f}, "
        f"{abs(b_sel - bien_nac):.1f} pts {'por debajo' if b_sel < bien_nac else 'por encima'} del promedio nacional ({bien_nac:.1f}). "
        "Un promedio bajo indica que muchos de sus municipios acumulan carencias de servicios, educación e ingreso."
    )

    st.markdown("##### Analfabetismo vs. bajos ingresos (cada punto es un municipio)")
    st.altair_chart(
        alt.Chart(df)
        .mark_circle(opacity=0.6)
        .encode(
            x=alt.X("ANALF:Q", title="% población analfabeta"),
            y=alt.Y("PO2SM:Q", title="% con ingreso ≤ 2 salarios mínimos", scale=alt.Scale(zero=False)),
            size=alt.Size("POB_TOT:Q", legend=None, scale=alt.Scale(range=[10, 600], type="sqrt")),
            color=alt.Color("GM_2020:N", scale=ESCALA, sort=ORDEN, title="Grado"),
            tooltip=["NOM_MUN", "NOM_ENT", "GM_2020", alt.Tooltip("POB_TOT:Q", format=","), "ANALF", "PO2SM"],
        )
        .properties(height=420)
        .interactive(),
        width="stretch",
    )
    r_ap = df["ANALF"].corr(df["PO2SM"])
    st.markdown(
        f"**Qué dice esta gráfica:** los municipios con más analfabetismo tienden a tener también más población con ingresos "
        f"bajos (correlación {r_ap:.2f}; 1 sería una relación perfecta). Los puntos rojos y naranjas, de marginación alta, "
        "se concentran arriba a la derecha. El tamaño del punto es la población: ponderando por habitantes, el analfabetismo "
        f"promedio es {(df['POB_TOT'] * df['ANALF']).sum() / df['POB_TOT'].sum():.1f}%, la mitad del {df['ANALF'].mean():.1f}% que sale al promediar municipios."
    )

    st.markdown(f"##### Los 10 municipios más poblados con marginación Alta/Muy alta en {estado}")
    top = (
        df[(df["NOM_ENT"] == estado) & alto]
        .nlargest(10, "POB_TOT")[["NOM_MUN", "POB_TOT", "GM_2020", "ANALF", "OVSAE", "PO2SM"]]
        .rename(
            columns={
                "NOM_MUN": "Municipio",
                "POB_TOT": "Población",
                "GM_2020": "Grado",
                "ANALF": "% analfabetas",
                "OVSAE": "% sin agua entubada",
                "PO2SM": "% ingreso ≤ 2 SM",
            }
        )
    )
    if top.empty:
        st.info(f"{estado} no tiene municipios con marginación Alta o Muy alta.")
    else:
        st.dataframe(top.round(1), hide_index=True, width="stretch")

# ───────────────────────────── 3. IA (GROQ) ─────────────────────────────
with tab_ia:
    st.subheader("Plan estratégico y de impacto social generado por IA")
    st.write(
        "Groq recibe el perfil del municipio, el escenario que simulaste y la predicción del modelo, "
        "y propone prioridades de política pública."
    )
    key = groq_key()
    if not key:
        st.warning("Falta la API key de Groq. Pégala en la barra lateral (en el panel lateral) o configúrala en `st.secrets`.")

    contexto = st.text_area(
        "¿Qué quieres saber? (tiene prioridad sobre los controles)",
        placeholder="Ej.: dame un plan para Sinaloa · compara Culiacán con Mazatlán · enfócate en agua potable con poco presupuesto",
        height=100,
        help="Si nombras un estado o municipio, se analiza ese. Si no, se usa el municipio de la barra lateral.",
    )
    lugares = detectar_lugares(contexto, df, estado)

    def nombre_lugar(tipo, ref) -> str:
        if tipo == "estado":
            return f"{ref} (estado)"
        r = df[df["CVE_MUN"] == ref].iloc[0]
        return f"{r['NOM_MUN']}, {r['NOM_ENT']}"

    objetivo = " · ".join(nombre_lugar(*l) for l in lugares) if lugares else f"{fila['NOM_MUN']}, {estado}"
    st.info(
        f"Se analizará: **{objetivo}** "
        + ("(detectado en tu petición)" if lugares else "(tomado de los controles, porque tu petición no nombra otro lugar)")
    )

    def sensibilidad(valores: dict) -> dict:
        return {ETIQUETAS[f]: round(float(-coef[f] * 0.5 * valores[f]), 2) for f in FEATURES}

    def perfil_municipio(r, valores: dict, es_escenario: bool) -> dict:
        p = proba(valores)
        return {
            "municipio": f"{r['NOM_MUN']}, {r['NOM_ENT']}",
            "poblacion": int(r["POB_TOT"]),
            "grado_oficial_CONAPO_2020": r["GM_2020"],
            "IM_oficial_2020": round(float(r["IM_2020"]), 1),
            "origen_de_los_indicadores": "escenario simulado por el usuario" if es_escenario else "datos reales CONAPO 2020",
            "grado_predicho_por_el_modelo": ORDEN[int(p.argmax())],
            "IM_estimado": round(indice(valores), 1),
            "indicadores_pct": {ETIQUETAS[f]: round(float(valores[f]), 1) for f in FEATURES},
            "puntos_de_IM_ganados_al_reducir_50pct_cada_carencia": sensibilidad(valores),
        }

    def perfil_estado(nombre: str) -> dict:
        e = df[df["NOM_ENT"] == nombre]
        valores = {f: float(np.average(e[f], weights=e["POB_TOT"])) for f in FEATURES}

        def lista(tabla):
            return [
                {"municipio": r.NOM_MUN, "poblacion": int(r.POB_TOT), "grado": r.GM_2020, "IM": round(float(r.IM_2020), 1)}
                for r in tabla.itertuples()
            ]

        return {
            "estado": nombre,
            "poblacion": int(e["POB_TOT"].sum()),
            "total_municipios": len(e),
            "municipios_por_grado": {g: int((e["GM_2020"] == g).sum()) for g in ORDEN},
            "indicadores_pct_ponderados_por_poblacion": {ETIQUETAS[f]: round(v, 1) for f, v in valores.items()},
            "municipios_con_mas_marginacion": lista(e.nsmallest(5, "IM_2020")),
            "municipios_mas_poblados": lista(e.nlargest(5, "POB_TOT")),
            "puntos_de_IM_ganados_al_reducir_50pct_cada_carencia": sensibilidad(valores),
        }

    if st.button("Generar recomendaciones", type="primary", icon=":material/auto_awesome:", disabled=not key):
        perfiles = []
        for tipo, ref in lugares:
            if tipo == "estado":
                perfiles.append(perfil_estado(ref))
            elif ref == cve:  # es el mismo de los controles: se respeta el escenario simulado
                perfiles.append(perfil_municipio(fila, sim, cambio))
            else:
                r = df[df["CVE_MUN"] == ref].iloc[0]
                perfiles.append(perfil_municipio(r, {f: float(r[f]) for f in FEATURES}, False))
        if not perfiles:
            perfiles = [perfil_municipio(fila, sim, cambio)]
        datos = {
            "nota_indice": "IM más alto = menor marginación",
            "promedio_de_municipios_con_marginacion_Muy_baja_pct": {ETIQUETAS[f]: round(float(prom_mb[f]), 1) for f in FEATURES},
            "lugares": perfiles,
        }
        sistema = (
            "Eres un asesor experto en política pública y desarrollo social en México. "
            "Respondes en español, con claridad y sin tecnicismos innecesarios. "
            "La PETICIÓN DEL USUARIO manda: responde exactamente lo que pide, sobre el lugar que pide y en el formato que pida. "
            "Los datos adjuntos son solo apoyo; nunca cambies de lugar ni de tema por ellos. "
            "Si los datos no cubren lo que pide, dilo claramente. "
            "No inventes cifras ni programas inexistentes; si mencionas un tipo de programa, nómbralo de forma "
            "genérica (p. ej. 'programas de agua potable rural')."
        )
        formato = (
            "genera, en formato Markdown y en máximo ~400 palabras:\n"
            "1. **Diagnóstico** (2-3 frases: qué explica su nivel de marginación).\n"
            "2. **Tres acciones prioritarias**, cada una con el indicador que ataca y por qué rinde más "
            "(apóyate en la ganancia de puntos de IM).\n"
            "3. **Impacto social esperado** en la población (personas, servicios, oportunidades).\n"
            "4. **Riesgos y límites** (qué no captura este análisis: salud, violencia, ingreso real, etc.).\n"
        )
        if contexto.strip():
            usuario = (
                f"PETICIÓN DEL USUARIO (máxima prioridad):\n{contexto.strip()}\n\n"
                f"Datos de apoyo sobre {objetivo}:\n```json\n{json.dumps(datos, ensure_ascii=False, indent=2)}\n```\n\n"
                f"Responde la petición. Solo si no pide un formato o una pregunta concreta, {formato}"
            )
        else:
            usuario = f"Analiza {objetivo} y {formato}\nDatos:\n```json\n{json.dumps(datos, ensure_ascii=False, indent=2)}\n```\n"
        try:
            texto, usado, segundos = groq_generar_en_vivo(key, sistema, usuario)
            usa_controles = not lugares or ("municipio", cve) in lugares
            firma = (cve, tuple(sim.values())) if usa_controles else None
            st.session_state["ia_resultado"] = (objetivo, texto, usado, firma, segundos)
        except Exception as e:
            st.session_state.pop("ia_resultado", None)
            st.error(f"No se pudo generar la respuesta: {e}")

    res = st.session_state.get("ia_resultado")
    if res:
        if res[3] and res[3] != (cve, tuple(sim.values())):
            st.warning("Cambiaste los controles después de generar este texto. Vuelve a generar para que refleje el escenario actual.")
        st.markdown(f"**Análisis de: {res[0]}**")
        st.markdown(res[1])
        st.caption(
            f"✓ Listo en {res[4]:.1f} s · {len(res[1].split())} palabras · "
            f"Modelo de Groq usado (detectado automáticamente): `{res[2]}`"
        )

# ───────────────────────────── 4. MODELO ─────────────────────────────
with tab_mod:
    st.subheader("Cómo funciona el modelo")
    if metricas:
        q1, q2, q3 = st.columns(3)
        q1.metric("Modelo elegido", metricas["modelo"])
        q2.metric("Accuracy en prueba", f"{metricas['accuracy_test']:.1%}", help="Meta del proyecto: ≥ 80%")
        q3.metric("Muestras (entrenamiento / prueba)", f"{metricas['n_train']:,} / {metricas['n_test']:,}")

        a, b = st.columns(2)
        with a:
            st.markdown("##### Comparación de modelos (validación cruzada de 5 pliegues)")
            comp_m = pd.DataFrame(
                [{"Modelo": n, "CV accuracy": v["cv_accuracy"], "Test accuracy": v["test_accuracy"]}
                 for n, v in metricas["comparacion"].items()]
            )
            st.dataframe(
                comp_m.style.format({"CV accuracy": "{:.1%}", "Test accuracy": "{:.1%}"}),
                hide_index=True,
                width="stretch",
            )
            _c = metricas["comparacion"]
            _mejor = max(_c, key=lambda n: _c[n]["cv_accuracy"])
            st.markdown(
                f"**Qué significa:** se probaron tres modelos y gana **{_mejor}** "
                f"({_c[_mejor]['cv_accuracy']:.1%} en validación cruzada). Gana el más simple porque el índice oficial "
                "es una suma ponderada de las 9 variables, justo lo que una regresión logística representa bien."
            )
            st.markdown("##### Importancia de variables (permutación)")
            imp_df = pd.DataFrame(
                {"Variable": [ETIQUETAS[f] for f in metricas["importancias"]], "Importancia": list(metricas["importancias"].values())}
            )
            st.altair_chart(
                alt.Chart(imp_df)
                .mark_bar(color=C_EST)
                .encode(
                    y=alt.Y("Variable:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                    x=alt.X("Importancia:Q", title="Caída de accuracy al permutar"),
                )
                .properties(height=300),
                width="stretch",
            )
            _top = max(metricas["importancias"], key=metricas["importancias"].get)
            st.markdown(
                f"**Qué significa:** mide cuánto empeora el modelo si se “revuelve” una variable. La más influyente es "
                f"*{ETIQUETAS[_top].lower()}* ({metricas['importancias'][_top]:.1%} de caída). Es la que más separa un grado de otro."
            )
        with b:
            st.markdown("##### Matriz de confusión (conjunto de prueba)")
            cm = np.array(metricas["matriz_confusion"]["valores"])
            cmdf = pd.DataFrame(
                [{"Real": ORDEN[i], "Predicho": ORDEN[j], "Municipios": int(cm[i, j])} for i in range(5) for j in range(5)]
            )
            base_cm = alt.Chart(cmdf).encode(
                x=alt.X("Predicho:N", sort=ORDEN, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Real:N", sort=ORDEN),
            )
            st.altair_chart(
                base_cm.mark_rect().encode(color=alt.Color("Municipios:Q", scale=alt.Scale(scheme="blues"), legend=None))
                + base_cm.mark_text().encode(text="Municipios:Q"),
                width="stretch",
            )
            _cm = np.array(metricas["matriz_confusion"]["valores"])
            _ok = int(np.trace(_cm))
            st.markdown(
                f"**Cómo leerla:** las filas son el grado real y las columnas el predicho; lo ideal es que todo caiga en la "
                f"diagonal. Acertó {_ok} de {int(_cm.sum())} municipios de prueba y los pocos errores son entre grados vecinos "
                "(por ejemplo, Alto confundido con Muy alto)."
            )

        st.info(
            f"**Dato clave para interpretar el resultado:** el índice oficial `IM_2020` es una combinación "
            f"lineal exacta de estas 9 variables (R² = {metricas['r2_im_lineal']:.2f}) y el grado de marginación "
            "sale de cortes fijos sobre ese índice. Por eso el modelo alcanza una precisión tan alta: está "
            "redescubriendo la fórmula oficial. Su valor práctico no es “adivinar” el grado, sino permitir "
            "**simular escenarios** (¿qué pasa si bajo el analfabetismo o llevo agua?) y alimentar recomendaciones."
        )
    else:
        st.warning("Ejecuta `python train.py` para generar las métricas.")

    st.markdown(
        "**Datos:** CONAPO · Índices de marginación 2020 por municipio · "
        "[datos.gob.mx](https://www.datos.gob.mx/dataset/indices_marginacion). "
        "**Variables de entrada (9):** " + ", ".join(ETIQUETAS.values()) + ". **Objetivo:** grado de marginación (5 clases)."
    )

"""Simulador de marginación municipal (CONAPO 2020) + recomendaciones con Groq."""
import json
import math
import os
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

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


def groq_generar(key: str, sistema: str, usuario: str) -> tuple[str, str]:
    """Prueba los modelos activos en orden (con reintento) hasta que uno responda."""
    ultimo_error = "sin modelos disponibles"
    for mid in modelos_activos(key)[:4]:
        cuerpo = {
            "model": mid,
            "temperature": 0.4,
            "max_tokens": 1500,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
        }
        if mid.startswith("openai/gpt-oss"):
            cuerpo["reasoning_effort"] = "low"  # respuestas más rápidas
        for _ in range(3):  # Groq a veces deja colgada una llamada: timeout corto + reintento
            try:
                r = requests.post(
                    f"{GROQ_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=cuerpo,
                    timeout=12,
                )
            except requests.RequestException as e:
                ultimo_error = f"{mid}: {type(e).__name__}"
                continue
            if r.ok:
                texto = r.json()["choices"][0]["message"].get("content") or ""
                if texto.strip():
                    return texto, mid
                ultimo_error = f"{mid}: respuesta vacía"
            else:
                ultimo_error = f"{mid}: HTTP {r.status_code} {r.text[:200]}"
                if r.status_code in (400, 401, 403, 404):
                    break  # no tiene caso reintentar el mismo modelo
    raise RuntimeError(ultimo_error)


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
- Cada punto de IM se suma o se resta según el peso de cada carencia. Reducir una carencia sube el IM; por eso el ranking de abajo mide “puntos de IM ganados”.
"""
        )

    st.markdown(f"<span style='color:{C_REAL};font-weight:600'>Datos reales del municipio</span>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    r1.metric("Población (Censo 2020)", f"{int(fila['POB_TOT']):,}", help="Dato real del Censo 2020.")
    r2.metric("Grado de marginación oficial", fila["GM_2020"], help="Dato real publicado por CONAPO.")
    r3.metric("IM oficial (CONAPO)", f"{fila['IM_2020']:.1f}", help="Dato real. Más alto = menos marginación.")

    st.markdown(
        f"<span style='color:{C_EST};font-weight:600'>Estimación del modelo con los valores de tu escenario</span>"
        + (f" <span style='color:{C_SIM}'>(incluye cambios simulados)</span>" if cambio else " <span style='color:#6b7280'>(sin cambios: coincide con la realidad)</span>"),
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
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
    m3.metric("Confianza del modelo", f"{p_sim.max():.0%}", help="Probabilidad que el modelo asigna al grado estimado.")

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
        "Contexto adicional (opcional)",
        placeholder="Ej.: municipio indígena, presupuesto limitado, sin caminos pavimentados…",
        height=80,
    )
    if st.button("Generar recomendaciones", type="primary", icon=":material/auto_awesome:", disabled=not key):
        brechas = {ETIQUETAS[f]: f"{sim[f]:.1f}% (muy bajo: {prom_mb[f]:.1f}%)" for f in FEATURES}
        sens = {r.Variable: round(float(r.Ganancia), 2) for r in imp.itertuples()}
        datos = {
            "municipio": f"{fila['NOM_MUN']}, {estado}",
            "poblacion": int(fila["POB_TOT"]),
            "grado_oficial_CONAPO_2020": fila["GM_2020"],
            "grado_predicho_escenario": g_sim,
            "probabilidades": {g: f"{v:.0%}" for g, v in zip(ORDEN, p_sim)},
            "indice_estimado_IM": round(im_sim, 1),
            "nota_indice": "IM más alto = menor marginación",
            "escenario_modificado_por_el_usuario": cambio,
            "indicadores_escenario_vs_municipios_Muy_bajo": brechas,
            "puntos_de_IM_ganados_al_reducir_50pct_cada_carencia": sens,
        }
        sistema = (
            "Eres un asesor experto en política pública y desarrollo social en México. "
            "Respondes en español, con claridad y sin tecnicismos innecesarios. "
            "Basa tus recomendaciones SOLO en los indicadores que se te dan (educación, vivienda, ingreso, "
            "dispersión poblacional). No inventes cifras ni programas inexistentes; si mencionas un tipo de "
            "programa, nómbralo de forma genérica (p. ej. 'programas de agua potable rural')."
        )
        usuario = (
            "Analiza este municipio mexicano y genera, en formato Markdown y en máximo ~400 palabras:\n"
            "1. **Diagnóstico** (2-3 frases: qué lo mantiene en ese grado de marginación).\n"
            "2. **Tres acciones prioritarias**, cada una con el indicador que ataca y por qué rinde más "
            "(apóyate en la ganancia de puntos de IM).\n"
            "3. **Impacto social esperado** en la población (personas, servicios, oportunidades).\n"
            "4. **Riesgos y límites** (qué no captura este análisis: salud, violencia, ingreso real, etc.).\n\n"
            f"Datos:\n```json\n{json.dumps(datos, ensure_ascii=False, indent=2)}\n```\n"
            + (f"\nContexto del usuario: {contexto}\n" if contexto.strip() else "")
        )
        try:
            with st.spinner("Consultando a Groq…"):
                texto, usado = groq_generar(key, sistema, usuario)
            st.session_state["ia_resultado"] = (f"{cve}", texto, usado, tuple(sim.values()))
        except Exception as e:
            st.session_state.pop("ia_resultado", None)
            st.error(f"No se pudo generar la respuesta: {e}")

    res = st.session_state.get("ia_resultado")
    if res and res[0] == f"{cve}":
        if res[3] != tuple(sim.values()):
            st.warning("Moviste los controles después de generar este texto. Vuelve a generar para que refleje el escenario actual.")
        st.markdown(res[1])
        st.caption(f"Modelo de Groq usado (detectado automáticamente): `{res[2]}`")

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

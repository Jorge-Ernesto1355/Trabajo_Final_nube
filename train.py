"""Entrenamiento del modelo de marginación municipal (CONAPO 2020).

Uso:  python train.py
Salida: modelo.pkl, data/municipios_limpio.csv, metricas.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "data.csv"
CLEAN = ROOT / "data" / "municipios_limpio.csv"

ORDEN = ["Muy bajo", "Bajo", "Medio", "Alto", "Muy alto"]
FEATURES = ["ANALF", "SBASC", "OVSDE", "OVSEE", "OVSAE", "OVPT", "VHAC", "PL_5000", "PO2SM"]
TARGET = "GM_2020"


def arreglar_texto(s: str) -> str:
    """Repara texto UTF-8 que se leyó como latin-1 ('MichoacÃ¡n' -> 'Michoacán')."""
    for enc in ("latin-1", "cp1252"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def limpiar(path: Path = RAW) -> pd.DataFrame:
    """Limpieza con pandas: nombres, tipos, duplicados, nulos, rangos y etiquetas."""
    df = pd.read_csv(path)
    df.columns = [c.strip().replace(".", "_") for c in df.columns]
    n0 = len(df)

    df = df.drop_duplicates(subset="CVE_MUN")
    for col in FEATURES + ["POB_TOT", "IM_2020", "IMN_2020"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET, "POB_TOT"])

    # Los indicadores son porcentajes: deben estar entre 0 y 100.
    df = df[(df[FEATURES] >= 0).all(axis=1) & (df[FEATURES] <= 100).all(axis=1)]

    for col in ["NOM_ENT", "NOM_MUN", TARGET]:
        df[col] = df[col].astype(str).str.strip().map(arreglar_texto)
    df = df[df[TARGET].isin(ORDEN)]
    df["CVE_MUN"] = df["CVE_MUN"].astype(int)
    df["POB_TOT"] = df["POB_TOT"].astype(int)
    df = df.reset_index(drop=True)
    print(f"Limpieza: {n0} -> {len(df)} filas")
    return df


def candidatos():
    return {
        "Regresión logística": make_pipeline(
            StandardScaler(), LogisticRegression(C=10, max_iter=3000)
        ),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def main():
    df = limpiar()
    df.to_csv(CLEAN, index=False)

    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    resultados = {}
    modelos = candidatos()
    for nombre, m in modelos.items():
        cv_acc = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
        m.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, m.predict(X_te))
        resultados[nombre] = {"cv_accuracy": round(cv_acc, 4), "test_accuracy": round(acc, 4)}
        print(f"{nombre:22s} CV={cv_acc:.3f}  test={acc:.3f}")

    # Se elige por validación cruzada (no por el test) para no sobreajustar al test.
    mejor = max(resultados, key=lambda k: resultados[k]["cv_accuracy"])
    modelo = modelos[mejor]
    pred = modelo.predict(X_te)
    acc = accuracy_score(y_te, pred)
    cm = confusion_matrix(y_te, pred, labels=ORDEN)
    print(f"\nModelo elegido: {mejor}  |  accuracy test = {acc:.3f}")

    # Importancia de variables por permutación (válida para cualquier modelo).
    from sklearn.inspection import permutation_importance

    imp = permutation_importance(modelo, X_te, y_te, n_repeats=10, random_state=42)
    importancias = dict(zip(FEATURES, imp.importances_mean.round(4).tolist()))

    # Índice continuo: IM_2020 es (casi exactamente) lineal en los 9 indicadores.
    im_model = LinearRegression().fit(X, df["IM_2020"])
    r2_im = float(im_model.score(X, df["IM_2020"]))
    # Cortes del índice entre grados (punto medio entre el máximo de un grado y el mínimo del siguiente).
    g = df.groupby(TARGET)["IM_2020"].agg(["min", "max"])
    cortes = {
        ORDEN[i + 1]: float((g.loc[ORDEN[i], "min"] + g.loc[ORDEN[i + 1], "max"]) / 2)
        for i in range(len(ORDEN) - 1)
    }  # clave = grado superior en marginación; el IM es menor a medida que la marginación sube
    print(f"IM_2020 ~ lineal(9 indicadores): R2 = {r2_im:.4f}; cortes = {cortes}")

    joblib.dump(
        {
            "im_model": im_model,
            "cortes_im": cortes,
            "model": modelo,
            "features": FEATURES,
            "classes": list(modelo.classes_),
            "orden": ORDEN,
            "nombre": mejor,
            "accuracy": float(acc),
        },
        ROOT / "modelo.pkl",
    )
    (ROOT / "metricas.json").write_text(
        json.dumps(
            {
                "modelo": mejor,
                "accuracy_test": round(float(acc), 4),
                "n_train": len(X_tr),
                "n_test": len(X_te),
                "comparacion": resultados,
                "matriz_confusion": {"orden": ORDEN, "valores": cm.tolist()},
                "importancias": importancias,
                "r2_im_lineal": round(r2_im, 4),
                "cortes_im": cortes,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    assert acc >= 0.80, "El modelo no alcanza el 80% de accuracy"
    print("Guardados: modelo.pkl, metricas.json, data/municipios_limpio.csv")


if __name__ == "__main__":
    main()

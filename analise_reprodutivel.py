#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análise reprodutível do TCC: detecção de fraudes na rede Ethereum.

Gera, a partir do CSV da base de dados:
  - Tabela 2: métricas no conjunto de teste (70/30 estratificado), 3 casas decimais, com AUC-PR
  - Tabela 3: matriz de confusão por modelo
  - Tabela 4: validação cruzada estratificada de 10 folds (média ± desvio-padrão)
  - Tabela 5: Wilcoxon (XGBoost × demais) sobre o F1 por fold, com correção de Holm
  - Tempo de inferência (ms/amostra) com aquecimento e repetições

Cuidados metodológicos:
  - Imputação (mediana), StandardScaler e SMOTE são ajustados SOMENTE no treino
    (dentro de cada fold na CV).
  - A semente aleatória e os hiperparâmetros ficam registrados em resultados/config.json.
  - A LSTM recebe entrada (n, timesteps, features). Com timesteps = 1 ela não explora
    estrutura sequencial e funciona como linha de base neural.

USO
  pip install numpy pandas scikit-learn imbalanced-learn xgboost scipy tensorflow
  python analise_reprodutivel.py --csv 1.csv --label FLAG --drop Address "Unnamed: 0" Index --seed 42 --folds 10 --repeats 20
  python analise_reprodutivel.py --csv 1.csv --label FLAG --drop Address "Unnamed: 0" Index --skip-lstm   # sem TensorFlow
  (colunas listadas em --drop que não existirem no arquivo são ignoradas)
"""
import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- modelos
def make_model(name, seed, n_features):
    """Cada modelo expõe fit(X, y) e predict_proba(X)[:, 1]."""
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             eval_metric="logloss", random_state=seed, n_jobs=-1)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                             early_stopping=True, random_state=seed)
    if name == "LSTM":
        return KerasLSTM(n_features, seed)
    raise ValueError(name)


class KerasLSTM:
    """LSTM com entrada (n, TIMESTEPS, features). TIMESTEPS = 1: sem sequência real."""
    TIMESTEPS = 1

    def __init__(self, n_features, seed, epochs=20, batch_size=64):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        self.tf, self.epochs, self.batch_size = tf, epochs, batch_size
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.TIMESTEPS, n_features)),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")

    def _r(self, X):
        return np.asarray(X, dtype="float32").reshape(len(X), self.TIMESTEPS, -1)

    def fit(self, X, y):
        self.model.fit(self._r(X), np.asarray(y), epochs=self.epochs,
                       batch_size=self.batch_size, verbose=0)
        return self

    def predict_proba(self, X):
        p = self.model.predict(self._r(X), verbose=0, batch_size=1024).ravel()
        return np.column_stack([1 - p, p])


# ----------------------------------------------------------------------------- utilidades
def prep_train_test(Xtr, ytr, Xte, seed):
    """Imputação (mediana), scaler e SMOTE ajustados apenas no treino."""
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    Xtr_b, ytr_b = SMOTE(random_state=seed).fit_resample(Xtr_s, ytr)
    return Xtr_b, ytr_b, Xte_s


def metrics(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Precisão": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1-score": f1_score(y, pred),
        "AUC-ROC": roc_auc_score(y, proba),
        "AUC-PR": average_precision_score(y, proba),
        "VP": int(tp), "FN": int(fn), "FP": int(fp), "VN": int(tn),
    }


def holm(pvals):
    """Correção de Holm (step-down). Retorna p ajustados na ordem original."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = np.empty(m), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def time_inference(model, X, repeats, warmup=3):
    """Tempo médio por amostra (ms), inferência em LOTE sobre o conjunto de teste, com aquecimento."""
    for _ in range(warmup):
        model.predict_proba(X[:256])
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(X)
        ts.append((time.perf_counter() - t0) / len(X) * 1000)
    return float(np.mean(ts)), float(np.std(ts))


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label", required=True, help="coluna do rótulo (0 = legítimo, 1 = fraude)")
    ap.add_argument("--drop", nargs="*", default=[], help="colunas a remover (ex.: Address, índice)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=20, help="repetições da medição de tempo")
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--out", default="resultados")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    df = df.drop(columns=[c for c in a.drop if c in df.columns])
    n0 = len(df)
    df = df.drop_duplicates()
    y_all = df[a.label].astype(int)
    X_all = df.drop(columns=[a.label]).select_dtypes(include=[np.number])
    print(f"Registros lidos: {n0}; após remover duplicados: {len(df)}; variáveis numéricas: {X_all.shape[1]}")
    print("Distribuição original:", y_all.value_counts().to_dict())
    print("Valores ausentes (imputados dentro de cada treino):", int(X_all.isna().sum().sum()))

    X, y = X_all.values, y_all.values
    names = ["Random Forest", "XGBoost", "MLP"] + ([] if a.skip_lstm else ["LSTM"])

    # ---------------- hold-out 70/30 estratificado
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=a.seed)
    Xtr_b, ytr_b, Xte_s = prep_train_test(Xtr, ytr, Xte, a.seed)
    print(f"Treino bruto {np.bincount(ytr)}, treino após SMOTE {np.bincount(ytr_b)}, teste {np.bincount(yte)}")
    t2, t3 = [], []
    for n in names:
        m = make_model(n, a.seed, X.shape[1]).fit(Xtr_b, ytr_b)
        proba = m.predict_proba(Xte_s)[:, 1]
        r = metrics(yte, proba, a.threshold)
        mean_ms, sd_ms = time_inference(m, Xte_s, a.repeats)
        t2.append({"Modelo": n, **{k: r[k] for k in ["Precisão", "Recall", "F1-score", "AUC-ROC", "AUC-PR"]},
                   "Tempo (ms/amostra)": mean_ms, "DP tempo": sd_ms})
        t3.append({"Modelo": n, **{k: r[k] for k in ["VP", "FN", "FP", "VN"]}})
        print(f"[teste] {n}: F1={r['F1-score']:.3f}  AUC-PR={r['AUC-PR']:.3f}  {mean_ms:.4f} ms/amostra")
    pd.DataFrame(t2).round(3).to_csv(f"{a.out}/tabela2_teste.csv", index=False)
    pd.DataFrame(t3).to_csv(f"{a.out}/tabela3_matriz_confusao.csv", index=False)

    # ---------------- validação cruzada estratificada
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    per_fold = {n: [] for n in names}
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        Xtr_b, ytr_b, Xte_s = prep_train_test(X[tr], y[tr], X[te], a.seed)
        for n in names:
            m = make_model(n, a.seed, X.shape[1]).fit(Xtr_b, ytr_b)
            per_fold[n].append(metrics(y[te], m.predict_proba(Xte_s)[:, 1], a.threshold))
        print(f"[cv] fold {k}/{a.folds} concluído")
    rows = []
    for n in names:
        d = pd.DataFrame(per_fold[n])
        d.insert(0, "fold", range(1, a.folds + 1))
        d.to_csv(f"{a.out}/cv_por_fold_{n.replace(' ', '_')}.csv", index=False)
        rows.append({"Modelo": n, **{f"{k} (média)": d[k].mean() for k in ["F1-score", "AUC-PR", "AUC-ROC"]},
                     **{f"{k} (DP)": d[k].std(ddof=1) for k in ["F1-score", "AUC-PR", "AUC-ROC"]}})
    pd.DataFrame(rows).round(3).to_csv(f"{a.out}/tabela4_cv.csv", index=False)

    # ---------------- Wilcoxon (XGBoost × demais) sobre o F1 por fold + Holm
    base = np.array([f["F1-score"] for f in per_fold["XGBoost"]])
    comps, ps, stats = [], [], []
    for n in names:
        if n == "XGBoost":
            continue
        other = np.array([f["F1-score"] for f in per_fold[n]])
        diff = base - other
        if np.allclose(diff, 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = wilcoxon(base, other)
        comps.append(f"XGBoost × {n}"); stats.append(stat); ps.append(p)
    adj = holm(np.array(ps))
    t5 = pd.DataFrame({"Comparação": comps, "Estatística W": stats, "p": ps,
                       "p ajustado (Holm)": adj, "Significativo (α=0,05)": adj < 0.05})
    t5.to_csv(f"{a.out}/tabela5_wilcoxon_holm.csv", index=False)
    print("\n", t5.round(4).to_string(index=False))

    with open(f"{a.out}/config.json", "w", encoding="utf-8") as f:
        json.dump({"seed": a.seed, "threshold": a.threshold, "folds": a.folds,
                   "python": platform.python_version(), "plataforma": platform.platform(),
                   "lstm_timesteps": None if a.skip_lstm else KerasLSTM.TIMESTEPS,
                   "modelos": names}, f, ensure_ascii=False, indent=2)
    print(f"\nPronto. Tabelas salvas em ./{a.out}/")


if __name__ == "__main__":
    main()
    
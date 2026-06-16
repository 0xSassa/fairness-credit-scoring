"""
Fairness nei modelli ad albero applicati al credit scoring (German Credit).

Il modello non vede ne' sesso ne' eta' (fairness through unawareness), ma le
altre variabili contengono proxy dell'eta': alla soglia di decisione ottima
per i costi 5:1 i giovani (<25) risultano fortemente penalizzati. I divari
vengono quantificati con il bootstrap, mitigati con soglie per gruppo scelte
sul train e verificate sul test, e discussi alla luce dei risultati di
impossibilita'. Il sesso e' usato solo come confronto illustrativo perche'
la sua codifica in questo dataset e' inaffidabile (Groemping, 2019).

Le figure vengono salvate in figures/.
"""

# ----------------------------------------------------------------------
# 1. Setup, caricamento dati ed estrazione dell'attributo protetto
# ----------------------------------------------------------------------

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_openml

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def salva_figura(nome: str) -> None:
    """Salva la figura corrente in figures/ e la chiude."""
    percorso = FIG_DIR / nome
    plt.tight_layout()
    plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  figura salvata: {percorso}")


print("Caricamento del dataset German Credit (credit-g da OpenML)...")
dataset = fetch_openml("credit-g", version=1, as_frame=True)
X = dataset.data.copy()
y = dataset.target.copy()

print("\n--- Dimensioni ---")
print(f"Righe (richiedenti): {X.shape[0]}  |  Colonne (variabili): {X.shape[1]}")

print("\n--- Distribuzione del bersaglio ---")
print(y.value_counts())
print(y.value_counts(normalize=True).round(3))

print("\n--- Valori mancanti per colonna ---")
mancanti = X.isna().sum()
print("Nessun valore mancante." if mancanti.sum() == 0
      else mancanti[mancanti > 0])

print("\n--- Tipi di variabile ---")
n_num = X.select_dtypes(include="number").shape[1]
n_cat = X.shape[1] - n_num
print(f"Numeriche: {n_num}  |  Categoriche: {n_cat}")

# Il sesso non ha una colonna propria: va ricavato da personal_status,
# che mescola sesso e stato civile.
print("\n--- personal_status ---")
print(X["personal_status"].value_counts())


def estrai_sesso(valore: str) -> str:
    """Ricava il sesso (male/female) da personal_status."""
    return "female" if valore.startswith("female") else "male"


X["sex"] = X["personal_status"].apply(estrai_sesso)

print("\n--- Attributo estratto: sex ---")
print(X["sex"].value_counts())
print(X["sex"].value_counts(normalize=True).round(3))

# Caveat: Groemping (2019) ha mostrato che la codifica Statlog di
# personal_status e' errata ('female div/dep/mar' mescola donne non single
# e uomini single), quindi il sesso non e' ricostruibile in modo affidabile.
# Attributo protetto primario dell'analisi: l'eta'. Il sesso resta solo
# come confronto illustrativo.
print("\nNota: codifica del sesso inaffidabile (Groemping 2019); "
      "attributo protetto primario: eta'.")


# ----------------------------------------------------------------------
# 2. EDA: il bias nei dati storici
# ----------------------------------------------------------------------

df = X.copy()
df["target"] = y.values
df["bad"] = (df["target"] == "bad").astype(int)
df["fascia_eta"] = np.where(df["age"] < 25, "<25", ">=25")

print("\n=== 2. EDA ===")

# Figura 1: distribuzione del bersaglio
plt.figure(figsize=(5, 4))
ax = sns.countplot(x="target", data=df, order=["good", "bad"],
                   palette=["#4c72b0", "#c44e52"], hue="target", legend=False)
ax.set_title("Distribuzione del rischio di credito")
ax.set_xlabel("Classe"); ax.set_ylabel("Numero di richiedenti")
for p in ax.patches:
    ax.annotate(int(p.get_height()),
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
salva_figura("01_distribuzione_target.png")

tasso_per_sesso = df.groupby("sex")["bad"].agg(["mean", "count"])
tasso_per_sesso = tasso_per_sesso.rename(columns={"mean": "tasso_bad",
                                                  "count": "n"})
print("\n--- Tasso di credito 'cattivo' per sesso ---")
print(tasso_per_sesso.round(3))
tasso_m = tasso_per_sesso.loc["male", "tasso_bad"]
tasso_f = tasso_per_sesso.loc["female", "tasso_bad"]
print(f"\nDonne classificate 'cattive': {tasso_f:.1%}")
print(f"Uomini classificati 'cattivi': {tasso_m:.1%}")
print(f"Divario (donne - uomini): {tasso_f - tasso_m:+.1%}")

# Figura 2: tasso di 'bad' per sesso
plt.figure(figsize=(5, 4))
ax = sns.barplot(x=tasso_per_sesso.index, y=tasso_per_sesso["tasso_bad"],
                 palette=["#c44e52", "#4c72b0"], hue=tasso_per_sesso.index,
                 legend=False)
ax.set_title("Tasso di credito 'cattivo' per sesso (nei dati storici)")
ax.set_xlabel("Sesso"); ax.set_ylabel("Quota di credito 'cattivo'")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1%}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
salva_figura("02_tasso_bad_per_sesso.png")

# Test chi-quadro di indipendenza tra sesso ed esito
from scipy.stats import chi2_contingency

tabella = pd.crosstab(df["sex"], df["target"])
chi2, pval, _, _ = chi2_contingency(tabella)
print("\n--- Test chi-quadro: sesso vs esito ---")
print(tabella)
print(f"chi2 = {chi2:.2f},  p-value = {pval:.4f}")
print("Associazione significativa (p < 0.05)." if pval < 0.05
      else "Nessuna associazione significativa.")

# Stessa analisi per la fascia d'eta'
tasso_per_eta = df.groupby("fascia_eta")["bad"].agg(["mean", "count"])
tasso_per_eta = tasso_per_eta.rename(columns={"mean": "tasso_bad",
                                              "count": "n"})
print("\n--- Tasso di credito 'cattivo' per fascia d'eta' ---")
print(tasso_per_eta.round(3))

plt.figure(figsize=(5, 4))
ax = sns.barplot(x=tasso_per_eta.index, y=tasso_per_eta["tasso_bad"],
                 palette=["#c44e52", "#4c72b0"], hue=tasso_per_eta.index,
                 legend=False)
ax.set_title("Tasso di credito 'cattivo' per fascia d'eta' (dati storici)")
ax.set_xlabel("Fascia d'eta'"); ax.set_ylabel("Quota di credito 'cattivo'")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1%}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
salva_figura("02b_tasso_bad_per_eta.png")

tabella_eta = pd.crosstab(df["fascia_eta"], df["target"])
chi2_eta, pval_eta, _, _ = chi2_contingency(tabella_eta)
print("\n--- Test chi-quadro: fascia d'eta' vs esito ---")
print(tabella_eta)
print(f"chi2 = {chi2_eta:.2f},  p-value = {pval_eta:.4f}")
print("Associazione significativa (p < 0.05)." if pval_eta < 0.05
      else "Nessuna associazione significativa.")

# Figura 3: variabili numeriche chiave per esito
variabili_num = ["duration", "credit_amount", "age"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for asse, var in zip(axes, variabili_num):
    sns.boxplot(x="target", y=var, data=df, order=["good", "bad"],
                palette=["#4c72b0", "#c44e52"], hue="target", legend=False,
                ax=asse)
    asse.set_title(f"{var} per esito")
    asse.set_xlabel("Esito")
fig.suptitle("Variabili numeriche chiave: buoni vs cattivi pagatori")
salva_figura("03_numeriche_per_esito.png")


# ----------------------------------------------------------------------
# 3. Preparazione dei dati
# ----------------------------------------------------------------------
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

print("\n=== 3. Preparazione ===")

# Il modello non vede sesso ed eta' (fairness through unawareness):
# tolgo 'sex' e 'personal_status', 'age' e 'fascia_eta'. Le due variabili
# protette restano da parte solo per l'audit.
colonne_da_escludere = ["personal_status", "sex", "age", "fascia_eta",
                        "target", "bad"]
X_model = df.drop(columns=colonne_da_escludere)
sex = df["sex"]
fascia_eta = df["fascia_eta"]
y_bin = (df["target"] == "good").astype(int)  # 1 = good (esito favorevole)

print(f"Variabili usate dal modello: {X_model.shape[1]} "
      f"(escluse: {colonne_da_escludere})")
print("Classe positiva = 'good' (credito concesso = esito favorevole).")

feature_num = X_model.select_dtypes(include="number").columns.tolist()
feature_cat = X_model.select_dtypes(exclude="number").columns.tolist()
print(f"Numeriche ({len(feature_num)}): {feature_num}")
print(f"Categoriche ({len(feature_cat)}): {feature_cat}")

# One-hot per le categoriche; le numeriche restano invariate
# (gli alberi non richiedono standardizzazione).
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", drop=None), feature_cat),
        ("num", "passthrough", feature_num),
    ]
)

# Split 70/30 stratificato su esito x fascia d'eta', cosi' le proporzioni
# di good/bad e di giovani restano uguali in train e test.
chiave_strat = df["target"].astype(str) + "_" + df["fascia_eta"]

(X_train, X_test, y_train, y_test, sex_train, sex_test,
 fascia_train, fascia_test) = train_test_split(
    X_model, y_bin, sex, fascia_eta,
    test_size=0.30, random_state=RANDOM_STATE, stratify=chiave_strat,
)

print(f"\nTrain: {X_train.shape[0]} righe  |  Test: {X_test.shape[0]} righe")
print("\n--- Bilanciamento mantenuto nello split (proporzioni) ---")
print("Esito (good)   - train: {:.3f} | test: {:.3f}".format(
    y_train.mean(), y_test.mean()))
print("Giovani (<25)  - train: {:.3f} | test: {:.3f}".format(
    (fascia_train == "<25").mean(), (fascia_test == "<25").mean()))
print("Donne (female) - train: {:.3f} | test: {:.3f}".format(
    (sex_train == "female").mean(), (sex_test == "female").mean()))

n_feature_dopo = preprocessor.fit_transform(X_train).shape[1]
print(f"\nVariabili dopo one-hot encoding: {n_feature_dopo} "
      f"(da {X_model.shape[1]} originali)")


# ----------------------------------------------------------------------
# 4. Modelli ad albero
# ----------------------------------------------------------------------
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

print("\n=== 4. Modelli ad albero ===")


# Preprocessore + modello in un'unica pipeline: il one-hot viene imparato
# solo sul train (niente leakage). clone() per non condividere lo stesso
# preprocessore tra pipeline diverse.
def crea_pipeline(modello):
    return Pipeline([("prep", clone(preprocessor)), ("clf", modello)])


modelli = {
    "Albero (max_depth=4)": DecisionTreeClassifier(
        max_depth=4, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE),
}

print("\n--- Accuratezza train vs test ---")
print(f"{'Modello':<24}{'train':>8}{'test':>8}")
for nome, modello in modelli.items():
    pipe = crea_pipeline(modello).fit(X_train, y_train)
    acc_tr = accuracy_score(y_train, pipe.predict(X_train))
    acc_te = accuracy_score(y_test, pipe.predict(X_test))
    print(f"{nome:<24}{acc_tr:>8.3f}{acc_te:>8.3f}")

# Albero senza potatura: overfitting (alta varianza)
albero_pieno = crea_pipeline(
    DecisionTreeClassifier(random_state=RANDOM_STATE)).fit(X_train, y_train)
print("\n--- Albero senza potatura ---")
print(f"Albero pieno  -> train: {accuracy_score(y_train, albero_pieno.predict(X_train)):.3f}"
      f" | test: {accuracy_score(y_test, albero_pieno.predict(X_test)):.3f}")

# Figura 4: albero poco profondo, addestrato a max_depth=3 per leggibilita'
albero_viz = crea_pipeline(
    DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
).fit(X_train, y_train)
nomi_feature = albero_viz.named_steps["prep"].get_feature_names_out()

plt.figure(figsize=(20, 9))
plot_tree(
    albero_viz.named_steps["clf"],
    feature_names=nomi_feature,
    class_names=["bad", "good"],   # classe 0 = bad, 1 = good
    filled=True, rounded=True, fontsize=9, impurity=True, proportion=True,
)
plt.title("Albero di decisione (profondita' 3) - leggibile come un diagramma di flusso")
salva_figura("04_albero_decisione.png")


# ----------------------------------------------------------------------
# 5. Cross-validation e tuning
# ----------------------------------------------------------------------
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                      cross_val_predict, GridSearchCV)

print("\n=== 5. Cross-validation e tuning ===")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# CV dei tre modelli base: accuratezza + ROC AUC (piu' informativa con
# classi sbilanciate)
auc_per_fold = {}
print(f"\n{'Modello':<24}{'Accuracy (CV)':>18}{'ROC AUC (CV)':>18}")
for nome, modello in modelli.items():
    res = cross_validate(crea_pipeline(modello), X_train, y_train, cv=cv,
                         scoring=["accuracy", "roc_auc"])
    auc_per_fold[nome] = res["test_roc_auc"]
    print(f"{nome:<24}"
          f"{res['test_accuracy'].mean():>10.3f} +/- {res['test_accuracy'].std():.3f}"
          f"{res['test_roc_auc'].mean():>10.3f} +/- {res['test_roc_auc'].std():.3f}")

# Figura 5: distribuzione delle AUC sui fold
df_auc_long = pd.DataFrame(auc_per_fold).melt(var_name="Modello",
                                              value_name="AUC")
plt.figure(figsize=(7, 4.5))
ax = sns.boxplot(data=df_auc_long, x="Modello", y="AUC",
                 hue="Modello", palette="Set2", legend=False)
sns.stripplot(data=df_auc_long, x="Modello", y="AUC", color=".25", size=6)
ax.set_title("ROC AUC in cross-validation (5 fold) per modello")
ax.set_ylabel("ROC AUC"); ax.set_xlabel("")
ax.tick_params(axis="x", rotation=10)
salva_figura("05_cv_auc_modelli.png")

# Tuning albero: potatura cost-complexity
griglia_albero = {"clf__ccp_alpha": [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]}
gs_albero = GridSearchCV(
    crea_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
    griglia_albero, scoring="roc_auc", cv=cv)
gs_albero.fit(X_train, y_train)
print("\n--- Tuning albero (potatura) ---")
print(f"Miglior ccp_alpha: {gs_albero.best_params_['clf__ccp_alpha']}")
print(f"ROC AUC (CV): {gs_albero.best_score_:.3f}")

# Tuning Random Forest
griglia_rf = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_leaf": [1, 5],
}
gs_rf = GridSearchCV(
    crea_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
    griglia_rf, scoring="roc_auc", cv=cv, n_jobs=-1)
gs_rf.fit(X_train, y_train)
print("\n--- Tuning Random Forest ---")
print(f"Migliori parametri: {gs_rf.best_params_}")
print(f"ROC AUC (CV): {gs_rf.best_score_:.3f}")

# Tuning Gradient Boosting
griglia_gb = {
    "clf__n_estimators": [100, 300],
    "clf__learning_rate": [0.05, 0.1],
    "clf__max_depth": [2, 3],
}
gs_gb = GridSearchCV(
    crea_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
    griglia_gb, scoring="roc_auc", cv=cv, n_jobs=-1)
gs_gb.fit(X_train, y_train)
print("\n--- Tuning Gradient Boosting ---")
print(f"Migliori parametri: {gs_gb.best_params_}")
print(f"ROC AUC (CV): {gs_gb.best_score_:.3f}")

# Modello finale: il migliore per AUC in CV tra i tre tunati
candidati = {
    "Albero potato": (gs_albero.best_estimator_, gs_albero.best_score_),
    "Random Forest": (gs_rf.best_estimator_, gs_rf.best_score_),
    "Gradient Boosting": (gs_gb.best_estimator_, gs_gb.best_score_),
}
nome_finale = max(candidati, key=lambda k: candidati[k][1])
pipe_finale = candidati[nome_finale][0]
auc_cv_finale = candidati[nome_finale][1]
print(f"\n>> Modello finale scelto: {nome_finale} "
      f"(ROC AUC CV = {auc_cv_finale:.3f})")


# ----------------------------------------------------------------------
# 6. Valutazione sul test set e scelta della soglia sui costi
# ----------------------------------------------------------------------
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_auc_score, roc_curve)

print("\n=== 6. Valutazione sul test set ===")

# Il test set viene usato una sola volta, qui.
y_pred = pipe_finale.predict(X_test)
y_proba = pipe_finale.predict_proba(X_test)[:, 1]    # P(good)

acc_test = accuracy_score(y_test, y_pred)
auc_test = roc_auc_score(y_test, y_proba)
print(f"\nAccuratezza (test): {acc_test:.3f}")
print(f"ROC AUC   (test): {auc_test:.3f}   (CV: {auc_cv_finale:.3f})")
print(f"Baseline 'sempre good': {y_test.mean():.3f}")

print("\n--- Classification report (0 = bad, 1 = good) ---")
print(classification_report(y_test, y_pred, target_names=["bad", "good"],
                            digits=3))

# Figura 6: matrice di confusione
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["bad", "good"])
fig, ax = plt.subplots(figsize=(5, 4.5))
disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title(f"Matrice di confusione (test) - {nome_finale}")
ax.set_xlabel("Previsto"); ax.set_ylabel("Reale")
salva_figura("06_matrice_confusione.png")

# Figura 7: curva ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(5.5, 5))
plt.plot(fpr, tpr, color="#c44e52", lw=2,
         label=f"{nome_finale} (AUC = {auc_test:.3f})")
plt.plot([0, 1], [0, 1], "--", color="grey", label="Modello casuale (AUC = 0.5)")
plt.xlabel("Tasso di falsi positivi (1 - specificita')")
plt.ylabel("Tasso di veri positivi (sensibilita')")
plt.title("Curva ROC sul test set")
plt.legend(loc="lower right")
salva_figura("07_curva_roc.png")

# Matrice dei costi ufficiale del German Credit:
# FP (bad previsto good) = 5, FN (good previsto bad) = 1.
COSTO_FP, COSTO_FN = 5, 1


def costo_5_1(proba, y_vero, soglia):
    """Costo totale (5*FP + FN) prevedendo good se P(good) >= soglia."""
    pred = (proba >= soglia).astype(int)
    fp_ = int(((pred == 1) & (y_vero == 0)).sum())
    fn_ = int(((pred == 0) & (y_vero == 1)).sum())
    return COSTO_FP * fp_ + COSTO_FN * fn_


tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
costo_default = COSTO_FP * fp + COSTO_FN * fn
print("\n--- Analisi dei costi (matrice 5:1) ---")
print(f"Alla soglia di default 0.5 (sul test): {fp} FP, {fn} FN -> costo {costo_default}")

# Cercare la soglia minimizzando il costo sul test sarebbe leakage:
# la cerco sulle probabilita' out-of-fold del train (cross_val_predict)
# e poi la applico al test.
proba_oof = cross_val_predict(clone(pipe_finale), X_train, y_train, cv=cv,
                              method="predict_proba")[:, 1]
soglie = np.linspace(0.05, 0.95, 181)
costi_oof = np.array([costo_5_1(proba_oof, y_train.values, s) for s in soglie])
soglia_ottima = soglie[costi_oof.argmin()]
print(f"\nSoglia ottima (CV out-of-fold sul train): {soglia_ottima:.3f}")

# Con probabilita' calibrate, la soglia di Bayes per costi 5:1 e' 5/6 = 0.833:
# la vicinanza della soglia empirica e' un controllo di calibrazione.
print(f"(soglia di Bayes teorica per costi 5:1 = "
      f"{COSTO_FP / (COSTO_FP + COSTO_FN):.3f})")

costo_ottimo_test = costo_5_1(y_proba, y_test.values, soglia_ottima)
print(f"Costo sul TEST: default 0.5 -> {costo_default} ; "
      f"soglia {soglia_ottima:.2f} -> {costo_ottimo_test}")

# Figura 8: costo vs soglia sulle probabilita' out-of-fold
plt.figure(figsize=(7, 4.5))
plt.plot(soglie, costi_oof, color="#4c72b0", lw=2)
plt.axvline(0.5, ls="--", color="grey", label="soglia default 0.5")
plt.axvline(soglia_ottima, ls="--", color="#c44e52",
            label=f"soglia ottima {soglia_ottima:.2f} (out-of-fold)")
plt.xlabel("Soglia su P(good)")
plt.ylabel("Costo (5*FP + FN) sul train out-of-fold")
plt.title("Scelta della soglia in cross-validation (senza toccare il test)")
plt.legend()
salva_figura("08_costo_vs_soglia.png")


# ----------------------------------------------------------------------
# 7. Audit di equita' per gruppo
# ----------------------------------------------------------------------
# Nota: i giovani hanno davvero un tasso 'bad' piu' alto nei dati
# (40.9% vs 28.1%): la disparita' del modello in parte riflette i dati.
# La domanda e' quali disparita' sono accettabili e secondo quale criterio.

print("\n=== 7. Equita' (fairness) ===")

# Verifica dei proxy: se le feature non contenessero informazione
# sull'eta', un modello cieco non potrebbe trattare i giovani in modo
# sistematicamente diverso. Provo a predire 'eta' < 25' dalle sole
# feature del modello.
from sklearn.model_selection import cross_val_score

giovane_train = (fascia_train == "<25").astype(int)
pipe_proxy = crea_pipeline(RandomForestClassifier(n_estimators=300,
                                                  random_state=RANDOM_STATE))
auc_proxy = cross_val_score(pipe_proxy, X_train, giovane_train, cv=cv,
                            scoring="roc_auc")
print("\n--- Proxy: predire 'eta'<25' dalle sole feature del modello ---")
print(f"ROC AUC (5-fold CV): {auc_proxy.mean():.3f} +/- {auc_proxy.std():.3f}")
print("(0.5 = eta' non ricostruibile)")
corr_eta = df[feature_num].corrwith(df["age"]).abs().sort_values(ascending=False)
print("Correlazione assoluta con l'eta' (top 3 variabili numeriche):")
print(corr_eta.head(3).round(3))

# Tabella di audit: probabilita' prevista + attributi protetti
audit = pd.DataFrame({
    "y_true": y_test.values,
    "p_good": y_proba,
    "sex": sex_test.values,
    "fascia_eta": fascia_test.values,
})


def metriche_per_gruppo(tab: pd.DataFrame, gruppo: str,
                        soglia: float) -> pd.DataFrame:
    """Per ogni livello di `gruppo`: selection rate, TPR, FPR e PPV
    alla soglia data (predici 'good' se P(good) >= soglia). 1 = good."""
    righe = {}
    for liv in sorted(tab[gruppo].unique()):
        s = tab[tab[gruppo] == liv]
        yp = (s["p_good"].values >= soglia).astype(int)
        yt = s["y_true"].values
        pos, neg, sel = (yt == 1), (yt == 0), (yp == 1)
        righe[liv] = {
            "n": len(s),
            "selection_rate": yp.mean(),
            "TPR": yp[pos].mean() if pos.sum() else np.nan,
            "FPR": yp[neg].mean() if neg.sum() else np.nan,
            "PPV": yt[sel].mean() if sel.sum() else np.nan,
        }
    return pd.DataFrame(righe).T


# Per ogni attributo: (gruppo svantaggiato, gruppo avvantaggiato)
GRUPPI = {"fascia_eta": ("<25", ">=25"), "sex": ("female", "male")}


def divari(tab: pd.DataFrame, gruppo: str, soglia: float):
    """Disparate impact ratio (svantaggiato/avvantaggiato) e divario di TPR."""
    sv, va = GRUPPI[gruppo]
    t = metriche_per_gruppo(tab, gruppo, soglia)
    di = t.loc[sv, "selection_rate"] / t.loc[va, "selection_rate"]
    eo = t.loc[sv, "TPR"] - t.loc[va, "TPR"]
    return di, eo


# Regola dei 4/5 (DI >= 0.80): nasce dalle Uniform Guidelines EEOC
# (USA, 1978) per le selezioni del personale; non e' legge sul credito.
# Qui e' usata come benchmark convenzionale.

# Metriche a due soglie: default 0.5 e ottima sui costi
for soglia, etichetta in [(0.5, "default 0.5"),
                          (soglia_ottima, f"ottima costi {soglia_ottima:.2f}")]:
    print(f"\n=== Soglia {etichetta} ===")
    for gruppo in ["fascia_eta", "sex"]:
        sv, va = GRUPPI[gruppo]
        print(f"\n--- {gruppo} (svantaggiato: {sv}) ---")
        if gruppo == "sex":
            print("    [etichetta del sesso inaffidabile - risultati illustrativi]")
        print(metriche_per_gruppo(audit, gruppo, soglia).round(3))
        di, eo = divari(audit, gruppo, soglia)
        print(f"Disparate impact ({sv}/{va}): {di:.3f} "
              f"({'viola' if di < 0.8 else 'rispetta'} la regola dei 4/5)")
        print(f"Equal opportunity (TPR {sv} - {va}): {eo:+.3f}")

# Figura 9: disparate impact in funzione della soglia
griglia_soglie = np.linspace(0.05, 0.95, 181)
di_eta = np.array([divari(audit, "fascia_eta", s)[0] for s in griglia_soglie])
di_sex = np.array([divari(audit, "sex", s)[0] for s in griglia_soglie])

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axhspan(0.0, 0.8, color="#c44e52", alpha=0.07)
ax.axhline(0.8, ls=":", color="black", lw=1.6)
ax.axhline(1.0, color="grey", lw=0.8, alpha=0.7)
ax.plot(griglia_soglie, di_eta, lw=3, color="#c44e52", label="Eta' (<25 / >=25)")
ax.plot(griglia_soglie, di_sex, lw=3, color="#4c72b0",
        label="Sesso (F / M, etichetta inaffidabile)")
ax.axvline(0.5, ls="--", color="#8a8a8a", lw=1.4)
ax.axvline(soglia_ottima, ls="--", color="#2e7d32", lw=2)
ax.text(0.5, 1.15, "soglia\ndefault 0.5", ha="center", va="top",
        fontsize=10, color="#555")
ax.text(soglia_ottima, 1.15, f"soglia ottima\ncosti {soglia_ottima:.2f}",
        ha="center", va="top", fontsize=10, color="#2e7d32", fontweight="bold")
ax.text(0.94, 0.83, "regola dei 4/5 (0.80)", ha="right", va="bottom", fontsize=10)
ax.text(0.62, 0.12, "zona di discriminazione", ha="center", va="center",
        fontsize=12, color="#c44e52", fontweight="bold")
ax.set_xlim(0.05, 0.95)
ax.set_ylim(0.0, 1.22)
ax.set_xlabel("Soglia di decisione su P(good)", fontsize=12)
ax.set_ylabel("Disparate impact\n(svantaggiato / vantaggiato)", fontsize=12)
ax.set_title("L'equita' dipende dalla soglia: alzandola, l'eta' scende sotto i 4/5",
             fontsize=13, pad=22)
ax.legend(fontsize=11, loc="lower left", framealpha=0.95)
ax.tick_params(labelsize=11)
salva_figura("09_disparate_impact_vs_soglia.png")

# Figura 10: TPR per eta' alla soglia ottima
tab_eta_ott = metriche_per_gruppo(audit, "fascia_eta", soglia_ottima)
plt.figure(figsize=(5, 4))
ax = sns.barplot(x=tab_eta_ott.index.astype(str), y=tab_eta_ott["TPR"],
                 hue=tab_eta_ott.index.astype(str),
                 palette=["#c44e52", "#4c72b0"], legend=False)
ax.set_title(f"Equal opportunity: TPR per eta' (soglia {soglia_ottima:.2f})")
ax.set_xlabel("Fascia d'eta'")
ax.set_ylabel("TPR: buoni pagatori riconosciuti")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1%}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
salva_figura("10_tpr_eta_soglia_ottima.png")


# ----------------------------------------------------------------------
# 8. Bootstrap: incertezza dei divari
# ----------------------------------------------------------------------
# I gruppi del test sono piccoli (44 giovani): i divari puntuali vanno
# corredati di intervalli di confidenza.

print("\n=== 8. Bootstrap: incertezza dei divari ===")

B_BOOT = 2000


def bootstrap_divari(tab: pd.DataFrame, attributo: str, soglie_gruppo: dict,
                     B: int = B_BOOT, seed: int = RANDOM_STATE) -> dict:
    """Distribuzioni bootstrap (e IC 95%) di DI, TPR gap e FPR gap per una
    politica di soglie per gruppo, ricampionando le righe di `tab`."""
    rng = np.random.default_rng(seed)
    sv_, va_ = GRUPPI[attributo]
    p = tab["p_good"].values
    yt = tab["y_true"].values
    e_sv = (tab[attributo] == sv_).values
    pred = np.where(e_sv, p >= soglie_gruppo[sv_], p >= soglie_gruppo[va_])
    n = len(tab)
    di_b, tpr_b, fpr_b = [], [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        pr, y_, s_ = pred[i], yt[i], e_sv[i]
        sr_sv = pr[s_].mean() if s_.any() else np.nan
        sr_va = pr[~s_].mean() if (~s_).any() else np.nan
        di_b.append(sr_sv / sr_va if (sr_va and not np.isnan(sr_va)) else np.nan)
        g1, g0 = s_ & (y_ == 1), s_ & (y_ == 0)
        a1, a0 = ~s_ & (y_ == 1), ~s_ & (y_ == 0)
        tpr_b.append(pr[g1].mean() - pr[a1].mean()
                     if g1.any() and a1.any() else np.nan)
        fpr_b.append(pr[g0].mean() - pr[a0].mean()
                     if g0.any() and a0.any() else np.nan)

    def ic95(v):
        return (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))

    di_b, tpr_b, fpr_b = map(np.asarray, (di_b, tpr_b, fpr_b))
    return {"di": di_b, "di_ic": ic95(di_b),
            "tpr_gap": tpr_b, "tpr_ic": ic95(tpr_b),
            "fpr_gap": fpr_b, "fpr_ic": ic95(fpr_b)}


# IC dei divari alla soglia unica ottima
sv, va = GRUPPI["fascia_eta"]
boot_unica = bootstrap_divari(audit, "fascia_eta",
                              {sv: soglia_ottima, va: soglia_ottima})
di_punt, eo_punt = divari(audit, "fascia_eta", soglia_ottima)
di_lo, di_hi = boot_unica["di_ic"]
eo_lo, eo_hi = boot_unica["tpr_ic"]
print(f"\nAlla soglia unica {soglia_ottima:.2f} (test, {B_BOOT} repliche):")
print(f"Disparate impact <25/>=25: {di_punt:.3f}  IC95% [{di_lo:.3f}, {di_hi:.3f}]")
print("  intervallo interamente sotto 0.80" if di_hi < 0.80
      else "  intervallo a cavallo di 0.80")
print(f"TPR gap <25 - >=25: {eo_punt:+.3f}  IC95% [{eo_lo:+.3f}, {eo_hi:+.3f}]")
print("  l'intervallo esclude lo 0" if eo_hi < 0
      else "  l'intervallo include lo 0")

# Figura 14: distribuzione bootstrap del disparate impact
plt.figure(figsize=(7, 4.5))
plt.hist(boot_unica["di"][~np.isnan(boot_unica["di"])], bins=40,
         color="#4c72b0", alpha=0.85)
plt.axvline(0.80, ls=":", color="black", lw=1.6, label="regola dei 4/5 (0.80)")
plt.axvline(di_punt, color="#c44e52", lw=2, label=f"stima puntuale ({di_punt:.2f})")
plt.axvline(di_lo, ls="--", color="#c44e52", lw=1.2)
plt.axvline(di_hi, ls="--", color="#c44e52", lw=1.2,
            label=f"IC 95% [{di_lo:.2f}, {di_hi:.2f}]")
plt.xlabel(f"Disparate impact <25 / >=25 alla soglia {soglia_ottima:.2f}")
plt.ylabel("Frequenza (repliche bootstrap)")
plt.title("Bootstrap: il divario per eta' non e' rumore campionario")
plt.legend()
salva_figura("14_bootstrap_di.png")


# ----------------------------------------------------------------------
# 9. Mitigazione: soglie di decisione per gruppo (post-processing)
# ----------------------------------------------------------------------
# Soglia invariata per gli adulti; per i giovani la soglia piu' alta che
# porta DI >= 0.80 sul train out-of-fold (il test serve solo da verifica).
# Nota: soglie diverse per gruppo protetto costituiscono disparate
# treatment (nel credito USA, ECOA, sarebbero illegali): qui servono a
# quantificare il prezzo dell'equita', non come raccomandazione operativa.

print("\n=== 9. Mitigazione (soglie per gruppo) ===")

# Tabella di audit del train con le probabilita' out-of-fold
audit_oof = pd.DataFrame({
    "y_true": y_train.values,
    "p_good": proba_oof,
    "sex": sex_train.values,
    "fascia_eta": fascia_train.values,
})


def predizioni_per_soglie(tab: pd.DataFrame, attributo: str,
                          soglie_gruppo: dict) -> np.ndarray:
    """Predizioni 0/1 applicando una soglia diversa a ciascun gruppo."""
    pred = np.zeros(len(tab), dtype=int)
    for liv, s in soglie_gruppo.items():
        mask = (tab[attributo] == liv).values
        pred[mask] = (tab.loc[mask, "p_good"].values >= s).astype(int)
    return pred


def valuta_politica(tab: pd.DataFrame, attributo: str,
                    soglie_gruppo: dict) -> dict:
    """Costo (5:1), accuratezza e metriche di equita' per una politica
    di soglie per gruppo valutata sulle righe di `tab`."""
    pred = predizioni_per_soglie(tab, attributo, soglie_gruppo)
    yt = tab["y_true"].values
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    sv_, va_ = GRUPPI[attributo]
    sr, tpr, fpr, ppv = {}, {}, {}, {}
    for liv in (sv_, va_):
        m = (tab[attributo] == liv).values
        p, t = pred[m], yt[m]
        sr[liv] = p.mean()
        tpr[liv] = p[t == 1].mean() if (t == 1).sum() else np.nan
        fpr[liv] = p[t == 0].mean() if (t == 0).sum() else np.nan
        ppv[liv] = t[p == 1].mean() if (p == 1).sum() else np.nan
    return {
        "costo": COSTO_FP * fp + COSTO_FN * fn,
        "acc": (pred == yt).mean(),
        "di": sr[sv_] / sr[va_],
        "tpr_gap": tpr[sv_] - tpr[va_],
        "fpr_gap": fpr[sv_] - fpr[va_],
        "ppv_gap": ppv[sv_] - ppv[va_],
        "sr": sr, "tpr": tpr, "fpr": fpr, "ppv": ppv, "fp": fp, "fn": fn,
    }


# Politica B: vincolo DI >= 0.80 sul train out-of-fold
griglia_giovani = np.linspace(0.05, soglia_ottima, 200)
soglia_giovani = soglia_ottima             # fallback
for s in sorted(griglia_giovani, reverse=True):
    if valuta_politica(audit_oof, "fascia_eta",
                       {sv: s, va: soglia_ottima})["di"] >= 0.80:
        soglia_giovani = s
        break
di_oof_B = valuta_politica(audit_oof, "fascia_eta",
                           {sv: soglia_giovani, va: soglia_ottima})["di"]

# Politica B+: vincolo piu' prudente DI >= 1.0 sul train out-of-fold
# (un vincolo soddisfatto al pelo in-sample puo' non reggere fuori campione)
soglia_giovani_m = soglia_ottima           # fallback
for s in sorted(griglia_giovani, reverse=True):
    if valuta_politica(audit_oof, "fascia_eta",
                       {sv: s, va: soglia_ottima})["di"] >= 1.0:
        soglia_giovani_m = s
        break
di_oof_Bm = valuta_politica(audit_oof, "fascia_eta",
                            {sv: soglia_giovani_m, va: soglia_ottima})["di"]

# Verifica sul test
pol_A = valuta_politica(audit, "fascia_eta",
                        {sv: soglia_ottima, va: soglia_ottima})
pol_B = valuta_politica(audit, "fascia_eta",
                        {sv: soglia_giovani, va: soglia_ottima})
pol_Bm = valuta_politica(audit, "fascia_eta",
                         {sv: soglia_giovani_m, va: soglia_ottima})

print(f"\nSoglia gruppo avvantaggiato (>=25): {soglia_ottima:.3f} (invariata)")
print(f"Soglia giovani, politica B  (DI>=0.80 su OOF): {soglia_giovani:.3f} "
      f"-> DI OOF {di_oof_B:.3f}")
print(f"Soglia giovani, politica B+ (DI>=1.00 su OOF): {soglia_giovani_m:.3f} "
      f"-> DI OOF {di_oof_Bm:.3f}")

print("\n--- Confronto politiche sul TEST (attributo: eta') ---")
print(f"{'metrica':<28}{'A: unica':>12}{'B: 4/5':>12}{'B+: margine':>12}")
print(f"{'disparate impact (<25/>=25)':<28}{pol_A['di']:>12.3f}"
      f"{pol_B['di']:>12.3f}{pol_Bm['di']:>12.3f}")
print(f"{'TPR gap (<25 - >=25)':<28}{pol_A['tpr_gap']:>+12.3f}"
      f"{pol_B['tpr_gap']:>+12.3f}{pol_Bm['tpr_gap']:>+12.3f}")
print(f"{'selection rate <25':<28}{pol_A['sr'][sv]:>12.3f}"
      f"{pol_B['sr'][sv]:>12.3f}{pol_Bm['sr'][sv]:>12.3f}")
print(f"{'selection rate >=25':<28}{pol_A['sr'][va]:>12.3f}"
      f"{pol_B['sr'][va]:>12.3f}{pol_Bm['sr'][va]:>12.3f}")
print(f"{'costo totale (5*FP+FN)':<28}{pol_A['costo']:>12d}"
      f"{pol_B['costo']:>12d}{pol_Bm['costo']:>12d}")
print(f"{'accuratezza':<28}{pol_A['acc']:>12.3f}"
      f"{pol_B['acc']:>12.3f}{pol_Bm['acc']:>12.3f}")
print("(con costi 5:1 si minimizza il costo, non l'accuratezza: per questo "
      "l'accuratezza scende sotto la baseline 0.70)")

# Il vincolo imposto sul train e' garantito anche sul test? Con 44 giovani
# il selection rate del gruppo e' una stima rumorosa: IC bootstrap.
boot_B = bootstrap_divari(audit, "fascia_eta",
                          {sv: soglia_giovani, va: soglia_ottima})
diB_lo, diB_hi = boot_B["di_ic"]
print(f"\nDI della politica B sul test: {pol_B['di']:.3f}  "
      f"IC95% bootstrap [{diB_lo:.3f}, {diB_hi:.3f}]")
if pol_B["di"] >= 0.80:
    print("Il vincolo DI >= 0.80 regge anche sul test.")
else:
    print("Sul test il DI resta sotto 0.80: un vincolo di fairness scelto sul")
    print("train non e' garantito fuori campione quando il gruppo protetto e'")
    print("piccolo (Gottard et al., 2024).")
print(f"Costo (test): {pol_A['costo']} (A) -> {pol_B['costo']} (B) -> "
      f"{pol_Bm['costo']} (B+)")

# Figura 11: selection rate per eta' sotto le tre politiche (test)
politiche = [(f"A: soglia unica {soglia_ottima:.2f}", pol_A, "#c44e52"),
             ("B: per gruppo (4/5 su OOF)", pol_B, "#dd8452"),
             ("B+: per gruppo (margine)", pol_Bm, "#55a868")]
x = np.arange(2)                 # [giovani, adulti]
larghezza = 0.26
plt.figure(figsize=(7, 4.5))
for k, (lab, pol, col) in enumerate(politiche):
    valori = [pol["sr"][sv], pol["sr"][va]]
    pos = x + (k - 1) * larghezza
    plt.bar(pos, valori, larghezza, label=lab, color=col)
    for xi, v in zip(pos, valori):
        plt.text(xi, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
plt.xticks(x, ["Giovani <25", "Adulti >=25"])
plt.ylabel("Selection rate (quota di crediti concessi)")
plt.title("Mitigazione (verifica sul test): l'accesso migliora,\n"
          "ma con 44 giovani il riequilibrio non e' garantito")
plt.ylim(0, 0.42)
plt.legend(loc="upper left", fontsize=9)
salva_figura("11_mitigazione_selection_rate.png")


# ----------------------------------------------------------------------
# 10. Trade-off costo/equita' e risultati di impossibilita'
# ----------------------------------------------------------------------
# Con base rate diversi tra i gruppi i criteri di equita' non sono
# soddisfacibili insieme: parita' demografica vs equalized odds
# (Barocas, Hardt, Narayanan), predictive parity vs tassi d'errore
# (Chouldechova 2017), calibrazione vs balance (Kleinberg et al. 2017).
# L'analisi di design e' sul train out-of-fold.

print("\n=== 10. Trade-off e impossibilita' ===")

# Famiglia di politiche sul train OOF: adulti fermi a soglia_ottima,
# giovani da soglia_ottima a 0.05
soglie_g = np.linspace(0.05, soglia_ottima, 200)
costo_to, di_to, tprgap_to, fprgap_to, ppvgap_to = [], [], [], [], []
for s in soglie_g:
    p = valuta_politica(audit_oof, "fascia_eta", {sv: s, va: soglia_ottima})
    costo_to.append(p["costo"]); di_to.append(p["di"])
    tprgap_to.append(p["tpr_gap"]); fprgap_to.append(p["fpr_gap"])
    ppvgap_to.append(p["ppv_gap"])
costo_to = np.array(costo_to); di_to = np.array(di_to)
tprgap_to = np.array(tprgap_to); fprgap_to = np.array(fprgap_to)
ppvgap_to = np.array(ppvgap_to)

pol_A_oof = valuta_politica(audit_oof, "fascia_eta",
                            {sv: soglia_ottima, va: soglia_ottima})
pol_B_oof = valuta_politica(audit_oof, "fascia_eta",
                            {sv: soglia_giovani, va: soglia_ottima})

# Figura 12: frontiera costo vs equita'
plt.figure(figsize=(7, 5))
plt.plot(di_to, costo_to, color="#4c72b0", lw=2.2)
plt.axvline(0.80, ls=":", color="black", label="regola dei 4/5 (0.80)")
plt.axvline(1.0, ls="--", color="grey", label="parita' perfetta (1.0)")
plt.scatter([pol_A_oof["di"]], [pol_A_oof["costo"]], color="#c44e52",
            zorder=5, s=70,
            label=f"A: soglia unica (DI={pol_A_oof['di']:.2f}, "
                  f"costo={pol_A_oof['costo']})")
plt.scatter([pol_B_oof["di"]], [pol_B_oof["costo"]], color="#55a868",
            zorder=5, s=70,
            label=f"B: per gruppo (DI={pol_B_oof['di']:.2f}, "
                  f"costo={pol_B_oof['costo']})")
plt.xlabel("Disparate impact <25 / >=25 (piu' a destra = piu' equo)")
plt.ylabel("Costo (5*FP + FN) sul train out-of-fold")
plt.title("Trade-off: l'equita' si paga in costo (design su train OOF)")
plt.legend(fontsize=8, loc="upper left")
salva_figura("12_tradeoff_costo_equita.png")

# Figura 12b: stessa frontiera ma in COSTO MEDIO PER RICHIEDENTE (costo/n),
# cosi' l'asse e' confrontabile tra train OOF (700 oss.) e test (300 oss.)
n_oof = len(audit_oof)
plt.figure(figsize=(7, 5))
plt.plot(di_to, costo_to / n_oof, color="#4c72b0", lw=2.2)
plt.axvline(0.80, ls=":", color="black", label="regola dei 4/5 (0.80)")
plt.axvline(1.0, ls="--", color="grey", label="parita' perfetta (1.0)")
plt.scatter([pol_A_oof["di"]], [pol_A_oof["costo"] / n_oof], color="#c44e52",
            zorder=5, s=80,
            label=f"A: soglia unica (DI={pol_A_oof['di']:.2f}, "
                  f"costo/oss.={pol_A_oof['costo'] / n_oof:.2f})")
plt.scatter([pol_B_oof["di"]], [pol_B_oof["costo"] / n_oof], color="#55a868",
            zorder=5, s=80,
            label=f"B: per gruppo (DI={pol_B_oof['di']:.2f}, "
                  f"costo/oss.={pol_B_oof['costo'] / n_oof:.2f})")
plt.xlabel("Disparate impact <25 / >=25 (piu' a destra = piu' equo)")
plt.ylabel("Costo medio per richiedente: (5*FP + FN) / n")
plt.title("Prezzo dell'equita' in costo per richiedente\n"
          "(scala confrontabile tra train OOF e test)")
plt.legend(fontsize=8, loc="upper left")
salva_figura("12_tradeoff_procapite.png")

# Figura 13: quattro criteri di equita' in funzione della soglia dei giovani
plt.figure(figsize=(7.5, 5))
plt.plot(soglie_g, di_to - 1.0, lw=2, color="#4c72b0",
         label="Parita' demografica:  DI - 1  (equo a 0)")
plt.plot(soglie_g, tprgap_to, lw=2, color="#55a868",
         label="Equal opportunity:  TPR gap  (equo a 0)")
plt.plot(soglie_g, fprgap_to, lw=2, color="#c44e52",
         label="Predictive equality:  FPR gap  (meta' di equalized odds)")
plt.plot(soglie_g, ppvgap_to, lw=2, color="#8172b3",
         label="Predictive parity:  PPV gap  (Chouldechova)")
plt.axhline(0.0, color="black", lw=0.8)
plt.gca().invert_xaxis()
plt.xlabel(f"Soglia applicata ai giovani <25  (gli adulti restano a {soglia_ottima:.2f})")
plt.ylabel("Divario dal criterio di equita' (0 = equo)")
plt.title("Impossibilita': i criteri si soddisfano a soglie diverse (train OOF)")
plt.legend(fontsize=8, loc="lower left")
salva_figura("13_impossibilita_criteri.png")

# Soglia che azzera ciascun criterio
s_dp = soglie_g[np.argmin(np.abs(di_to - 1.0))]
s_eo = soglie_g[np.argmin(np.abs(tprgap_to))]
s_pe = soglie_g[np.argmin(np.abs(fprgap_to))]
s_pp = soglie_g[np.argmin(np.abs(ppvgap_to))]
print("\n--- Soglia dei giovani che azzera ciascun criterio ---")
print(f"Parita' demografica (DI=1):        soglia ~ {s_dp:.3f}")
print(f"Equal opportunity (TPR gap=0):     soglia ~ {s_eo:.3f}")
print(f"Predictive equality (FPR gap=0):   soglia ~ {s_pe:.3f}")
print(f"Predictive parity (PPV gap=0):     soglia ~ {s_pp:.3f}")
print("I criteri si azzerano a soglie diverse: nessuna soglia li soddisfa "
      "tutti insieme.")

# Divari residui sotto la politica B, con gli IC bootstrap gia' calcolati
tpr_lo_B, tpr_hi_B = boot_B["tpr_ic"]
fpr_lo_B, fpr_hi_B = boot_B["fpr_ic"]
print(f"\n--- Politica B sul test (DI={pol_B['di']:.3f}) ---")
print(f"TPR gap = {pol_B['tpr_gap']:+.3f}  IC95% [{tpr_lo_B:+.3f}, {tpr_hi_B:+.3f}]")
print(f"FPR gap = {pol_B['fpr_gap']:+.3f}  IC95% [{fpr_lo_B:+.3f}, {fpr_hi_B:+.3f}]")

print("\nAnalisi completata. Figure in figures/.")

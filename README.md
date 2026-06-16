# Un modello cieco può discriminare? — Fairness nel credit scoring

Studio empirico sulla **fairness algoritmica** applicata al *credit scoring*, sul
dataset **German Credit** (`credit-g`). Il progetto mostra, con dati e
quantificazione dell'incertezza, che rendere un modello *cieco* agli attributi
protetti (età, sesso) **non basta** a renderlo equo: l'informazione protetta
rientra dai *proxy*, e a seconda della soglia di decisione i giovani possono
essere penalizzati fino a 4 volte.

> Il modello non vede né sesso né età (*fairness through unawareness*), ma le
> altre variabili ne contengono dei *proxy*. Alla soglia ottima per i costi (5:1)
> i giovani (<25) risultano fortemente penalizzati. I divari sono quantificati col
> **bootstrap**, mitigati con **soglie per gruppo** scelte sul train e verificate
> sul test, e discussi alla luce dei **teoremi di impossibilità** della fairness.

---

## Domanda di ricerca

Rimuovere gli attributi protetti da un modello di scoring è sufficiente a evitare
la discriminazione? La risposta del progetto è **no**, e viene dimostrata in tre
passi:

1. **I proxy esistono.** Una Random Forest addestrata a predire `età<25` dalle
   sole feature *lecite* raggiunge **AUC 0,754**: l'età è "scritta" nelle altre
   variabili.
2. **È la soglia a discriminare, non il modello.** Il *Disparate Impact* per età
   passa da 0,873 (equo) a soglia 0,5 a **0,246** alla soglia ottima per i costi
   (0,84): i giovani ricevono credito ~4 volte meno spesso.
3. **L'equità perfetta è impossibile.** Con base rate diversi tra i gruppi
   (giovani 40,9% bad vs adulti 28,1%), parità demografica, *equalized odds* e
   *predictive parity* **non possono valere tutte insieme** (Chouldechova 2017;
   Kleinberg et al. 2017).

---

## Pipeline metodologica

| Fase | Cosa viene fatto |
|------|------------------|
| **EDA** | Base rate, test χ² di indipendenza (età–esito: χ²=9,38, p=0,0022), correlazione di Pearson per individuare i proxy |
| **Preprocessing** | *Fairness through unawareness* (rimozione di età/sesso), One-Hot Encoding, split stratificato 70/30, `Pipeline` anti-leakage |
| **Modelli** | Albero potato (cost-complexity pruning), Random Forest (bagging), Gradient Boosting |
| **Selezione** | Cross-validation 5-fold stratificata, `GridSearchCV`, ROC AUC come metrica. Vince la Random Forest (AUC test **0,812**) |
| **Decisione** | Soglia *cost-sensitive* su matrice costi 5:1, scelta sulle probabilità out-of-fold del train (`cross_val_predict`) e applicata al test una volta sola. Soglia ottima ≈ **0,84** ≈ soglia di Bayes 5/6 |
| **Audit fairness** | Selection rate, Disparate Impact (regola dei 4/5), Equal Opportunity (TPR), Predictive Equality (FPR), Predictive Parity (PPV) |
| **Incertezza** | Bootstrap (B=2000) con IC al 95% percentile su ogni metrica di equità |
| **Mitigazione** | Post-processing con soglie per gruppo, scelte sul train e verificate sul test |
| **Teoria** | Teoremi di impossibilità: i quattro criteri si azzerano a soglie diverse |

---

## Risultati principali

- **Modello vincente:** Random Forest (400 alberi, profondità 10), AUC test 0,812.
- **Effetto della soglia cost-sensitive:** costo totale sul test da 293 → 154 (−47%).
- **Disparità per età alla soglia ottima:** DI = 0,246, IC95% [0,000; 0,566] —
  l'intero intervallo sotto la soglia legale di 0,80. TPR gap = −0,254,
  IC95% [−0,379; −0,101], esclude lo 0: il divario è solido, non rumore.
- **Mitigazione:** abbassando la soglia dei giovani si riporta il DI verso 0,80,
  ma con un gruppo piccolo (44 giovani nel test) il vincolo scelto *in-sample* non
  è garantito *out-of-sample* (DI test ≈ 0,41, IC95% [0,10; 0,81]).

---

## Contenuto del repository

```
.
├── fairness_credito.py            # Analisi completa: EDA → modelli → audit → mitigazione (genera le figure)
├── costruisci_presentazione.py    # Incorpora le PNG in base64 per produrre l'HTML self-contained
├── presentazione_def.html         # Presentazione finale (file unico, offline, immagini incorporate)
├── presentazione_def.pdf          # Stessa presentazione in PDF
└── figures/                       # 15 grafici prodotti dall'analisi
```

---

## Come riprodurre l'analisi

Requisiti: Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install numpy pandas matplotlib seaborn scikit-learn scipy

python fairness_credito.py
```

Lo script scarica automaticamente il dataset German Credit da OpenML
(`fetch_openml("credit-g")`), esegue l'intera pipeline e salva i 15 grafici in
`figures/`. Per rigenerare la presentazione self-contained a partire dal
sorgente HTML e dalle figure:

```bash
python costruisci_presentazione.py
```

---

## Le figure

| File | Contenuto |
|------|-----------|
| `01_distribuzione_target.png` | Distribuzione dell'esito (good/bad) |
| `02_tasso_bad_per_sesso.png` | Tasso di insolvenza per sesso |
| `02b_tasso_bad_per_eta.png` | Tasso di insolvenza per fascia d'età (la prima fonte di bias) |
| `03_numeriche_per_esito.png` | Distribuzioni delle variabili numeriche per esito |
| `04_albero_decisione.png` | Albero di decisione potato (interpretabile) |
| `05_cv_auc_modelli.png` | Confronto AUC in cross-validation tra i modelli |
| `06_matrice_confusione.png` | Matrice di confusione sul test |
| `07_curva_roc.png` | Curva ROC del modello vincente |
| `08_costo_vs_soglia.png` | Costo totale al variare della soglia (5:1) |
| `09_disparate_impact_vs_soglia.png` | Disparate Impact per età al variare della soglia |
| `10_tpr_eta_soglia_ottima.png` | TPR per gruppo alla soglia ottima |
| `11_mitigazione_selection_rate.png` | Effetto della mitigazione sui selection rate |
| `12_tradeoff_costo_equita.png` | Frontiera costo–equità |
| `12_tradeoff_procapite.png` | Trade-off in costo pro-capite |
| `13_impossibilita_criteri.png` | I criteri di fairness si azzerano a soglie diverse |
| `14_bootstrap_di.png` | Distribuzione bootstrap del Disparate Impact |

---

## Riferimenti

- Chouldechova, A. (2017). *Fair prediction with disparate impact.*
- Kleinberg, J., Mullainathan, S., Raghavan, M. (2017). *Inherent trade-offs in
  the fair determination of risk scores.*
- Grömping, U. (2019). *South German Credit Data: correcting a widely used data set.*
- EEOC (1978). *Uniform Guidelines on Employee Selection Procedures* (regola dei 4/5).

---

*Progetto a scopo didattico. Le soglie diverse per gruppo sono usate qui solo
come strumento di misura: nel credito reale (USA) costituirebbero* disparate
treatment *e sarebbero illegali.*

# Detecção de Fraude em Cartão de Crédito

Notebook desenvolvido para o lab de detecção de anomalias em transações financeiras. O maior desafio aqui é o desbalanceamento absurdo dos dados — menos de 0.2% das transações são fraudes, o que quebra a maioria dos modelos no default.

---

## Dataset

O dataset é público e vem direto do TensorFlow:

```
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

284 mil transações, sendo apenas 492 fraudes. As features V1–V28 já vieram anonimizadas via PCA (dados reais de cartão de crédito europeu), então não dá pra interpretar o significado de cada coluna — mas o modelo consegue trabalhar com isso bem.

---

## O que foi feito

A ideia foi ir além do básico. Além do modelo em si, o notebook cobre:

**Pré-processamento**
- Pipeline do sklearn para evitar data leakage no StandardScaler
- Split estratificado 80/20 (garante proporção de fraudes igual no treino e teste)

**Comparação de modelos** com Cross-Validation 5-Fold antes de escolher o melhor:
- XGBoost → ROC-AUC 0.9787 | Average Precision 0.8308
- Random Forest → ROC-AUC 0.9648 | Average Precision 0.8028
- LightGBM → ficou ruim, precisa de ajuste no parâmetro de balanceamento

**Tuning com Optuna** — 50 trials de Bayesian Optimization nos hiperparâmetros do XGBoost, maximizando Average Precision (que é mais honesta que AUC-ROC para dados assim tão desbalanceados).

**Threshold customizado** — em vez de usar 0.5 por padrão, varro todos os thresholds e escolho o que maximiza o F2-score. A lógica é que deixar uma fraude passar é muito pior do que bloquear uma transação legítima por engano.

**Calibração de probabilidades** com Isotonic Regression — verifica se quando o modelo diz "80% de chance de fraude", isso realmente corresponde à realidade.

**SHAP Values** — explicabilidade por transação. Útil pra entender o que o modelo está olhando e pra justificar bloqueios em cenário real.

**Análise de erros** — olhar só pra acurácia não basta. Aqui inspeciono especificamente os falsos negativos (fraudes que escaparam) e comparo com os verdadeiros positivos por valor de transação e probabilidade.

---

## Resultados

O XGBoost com `scale_pos_weight` (que dá mais peso às fraudes no gradiente, sem inflar o dataset) foi a melhor abordagem. Após o tuning com Optuna, o modelo final ficou com Average Precision bem acima do baseline.

O threshold padrão de 0.5 foi substituído por um valor menor (~0.2–0.3 dependendo do run), o que aumenta o Recall de fraudes ao custo de alguns falsos positivos a mais — tradeoff aceitável nesse contexto.

---

## Como rodar

Tudo foi feito no Google Colab. Basta fazer upload do `.ipynb` e mandar rodar tudo (`Ctrl+F9`). O dataset é baixado automaticamente na segunda célula.

Para rodar local:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm optuna shap
jupyter notebook fraud_detection_v2_completo.ipynb
```

---

## Pendências

- Corrigir o LightGBM com `is_unbalance=True` para uma comparação justa com o XGBoost
- Testar SMOTE e comparar com a abordagem de `scale_pos_weight`
- Versionar experimentos com MLflow
- Servir o modelo via FastAPI

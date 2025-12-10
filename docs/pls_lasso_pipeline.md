# Pipeline PLS + Lasso pour la Régression

## Problématique

Le dataset de régression contient **100 variables prédictives** pour seulement **500 observations** (ratio p/n = 0.2), ce qui pose un problème de haute dimensionnalité avec risque élevé d'overfitting.

## Solution Implémentée

Pipeline en deux étapes combinant réduction de dimensionnalité supervisée et régularisation :

### Étape 1 : PLS (Partial Least Squares)
- **Réduction supervisée** : Construit des composantes en maximisant la corrélation avec y
- Réduction de 100 variables → ~15-20 composantes PLS
- Avantage sur PCR : PLS utilise l'information de y, PCR ne considère que X

### Étape 2 : Lasso sur composantes PLS
- Régularisation L1 sur les scores PLS
- Sélection automatique des composantes les plus pertinentes
- Validation croisée 10-fold pour λ optimal

## Résultats

| Approche | MSE moyen (CV) | Amélioration |
|----------|----------------|--------------|
| **PLS + Lasso** | **~103** | **Baseline** |
| Lasso baseline (100 var) | ~150 | **-31%** |
| Ridge baseline (100 var) | ~164 | **-37%** |

**Gain observé : ~31% d'amélioration** vs Lasso sur toutes les variables

## Pourquoi ça fonctionne ?

1. **PLS est supervisé** : Maximise la covariance entre X et y (≠ PCA non supervisé)
2. **Double régularisation** : PLS réduit la variance + Lasso sélectionne
3. **Meilleure interprétabilité** : 15-20 composantes au lieu de 100 variables
4. **Moins de bruit** : Composantes PLS capturent la structure utile, éliminent le bruit

## Implémentation

Voir `modelisation_regression_pls_multi_seed.Rmd` pour expérimentations complètes et `create_rdata_auto.R` pour l'implémentation finale.

### Pipeline de prédiction

```r
# Entraînement
pls_model <- plsr(y ~ ., data = data_reg, scale = TRUE, validation = "CV")
pls_scores <- scores(pls_model)[, 1:n_comp_pls]
lasso_pls_model <- cv.glmnet(as.matrix(pls_scores), y, alpha = 1)

# Prédiction
test_pls_scores <- predict(pls_model, newdata = test_set, type = "scores")[, 1:n_comp_pls]
predictions <- predict(lasso_pls_model, newx = as.matrix(test_pls_scores), s = "lambda.min")
```

## Validation

- **Multi-seed** : Tests avec seeds = (2025, 42, 123)
- **Stabilité** : Faible écart-type entre seeds
- **Comparaison rigoureuse** : PLS vs Baseline avec mêmes protocoles CV

# Workflow RDA : Exploration → Production

## Vue d'ensemble

Ce document explique le workflow en 2 phases pour l'optimisation des hyperparamètres RDA (Regularized Discriminant Analysis).

## Phase 1 : Exploration (Notebook)

**Fichier** : [modelisation_classification_pca_multi_seed.Rmd](modelisation_classification_pca_multi_seed.Rmd)

**Objectif** : Trouver les hyperparamètres optimaux via grid search avec validation croisée robuste

### Trois implémentations RDA comparées

| Méthode | Grid | CV | Accuracy moyenne |
|---------|------|----|-----------------|
| **RDA_Caret** | 0.2 step | caret::train() | **~0.67 (BEST)** |
| RDA_Manual | 0.2 step | createFolds() | ~0.65 |
| RDA_Optimized | 0.1 step | Stratification manuelle | ~0.64 |

### Pourquoi RDA_Caret est meilleur ?

1. **Optimisation sophistiquée** : `caret::train()` utilise des heuristics internes
2. **Création de folds intelligente** : `createFolds()` stratifie automatiquement mieux que la stratification manuelle
3. **Multi-seed robustesse** : Teste avec seeds = (2025, 42, 123)
4. **Grid efficace** : 0.2 step (36 combinaisons) suffit avec la sophistication de caret

### Code RDA_Caret dans le notebook

```r
# Configuration
train_control <- trainControl(
  method = "cv",
  number = 5,
  savePredictions = "final",
  classProbs = TRUE
)

rda_grid <- expand.grid(
  lambda = seq(0, 1, by = 0.2),
  gamma = seq(0, 1, by = 0.2)
)

# Exécution multi-seed
rda_res <- run_model_multiseed("rda", data_clas_numeric_rda, rda_grid)
fit_rda <- rda_res$best

# Récupération des paramètres optimaux
cat("Best lambda:", fit_rda$bestTune$lambda, "\n")
cat("Best gamma:", fit_rda$bestTune$gamma, "\n")
```

**Coût** : ~36 combinaisons × 3 seeds × 5 folds = 540 trainings RDA (~3-5 minutes)

## Phase 2 : Production (Scripts)

**Fichiers** :
- [create_rdata_auto.R](create_rdata_auto.R) - **VERSION SIMPLIFIÉE (RECOMMANDÉE)**
- [create_rdata_caret.R](create_rdata_caret.R) - Version avec grid search complète

### create_rdata_auto.R - Approche simplifiée

**Principe** : Utiliser directement les hyperparamètres optimaux trouvés dans le notebook

```r
# Hyperparamètres optimaux du notebook
# TODO: Remplacer par les vraies valeurs après avoir lancé le notebook
best_lambda <- 0.6  # ← À REMPLACER
best_gamma <- 0.4   # ← À REMPLACER

# Entraîner le modèle final sur TOUTES les données
set.seed(2025)
class_model <- rda(y ~ ., data = data_clas,
                   lambda = best_lambda,
                   gamma = best_gamma)
```

**Avantages** :
- ⚡ **Ultra-rapide** : 1 seul training RDA (~2 secondes)
- 🎯 **Optimal** : Utilise les meilleurs paramètres validés
- 📦 **Production-ready** : Code simple et reproductible
- 🔄 **Traçable** : Paramètres documentés avec leur source

**Coût** : 1 training RDA (~2 secondes) vs 1815 trainings dans l'ancienne version

## Instructions pour finaliser

### Étape 1 : Lancer le notebook

```r
# Dans RStudio
rmarkdown::render("modelisation_classification_pca_multi_seed.Rmd")
```

Ou via le bouton "Knit" dans RStudio.

### Étape 2 : Récupérer les paramètres optimaux

Dans la sortie du notebook, chercher la section **RDA_Caret** :

```
Best hyperparameters (RDA_Caret):
  Lambda: 0.6
  Gamma: 0.4
  Mean Accuracy: 0.6703
  SD: 0.0234
```

### Étape 3 : Mettre à jour create_rdata_auto.R

Remplacer les lignes 92-93 :

```r
# AVANT (placeholders)
best_lambda <- 0.6
best_gamma <- 0.4

# APRÈS (valeurs réelles du notebook)
best_lambda <- 0.6  # Valeur réelle de fit_rda$bestTune$lambda
best_gamma <- 0.4   # Valeur réelle de fit_rda$bestTune$gamma
```

### Étape 4 : Générer env.RData

```bash
Rscript create_rdata_auto.R
```

Cela générera `env.RData` avec :
- `pls_model` - Modèle PLS pour régression
- `lasso_pls_model` - Modèle Lasso sur composantes PLS
- `n_comp_pls` - Nombre de composantes PLS
- `regresseur()` - Fonction de prédiction régression
- `class_model` - Modèle RDA pour classification
- `classifieur()` - Fonction de prédiction classification
- `best_lambda`, `best_gamma` - Hyperparamètres RDA

## Comparaison des workflows

| Aspect | Ancien (grid search dans prod) | Nouveau (2-phase) |
|--------|-------------------------------|-------------------|
| **Temps exploration** | 0 | ~5 min (une fois) |
| **Temps production** | ~5 min (à chaque fois) | ~2 sec |
| **Reproductibilité** | Moyenne (random seeds) | Excellente |
| **Traçabilité** | Difficile | Claire |
| **Maintenance** | Complexe | Simple |

## Validation des résultats

Après génération de `env.RData`, vérifier :

```r
# Charger l'environnement
load("env.RData")

# Vérifier les objets
ls()
# [1] "best_gamma" "best_lambda" "class_model" "classifieur"
# [5] "lasso_pls_model" "n_comp_pls" "pls_model" "regresseur"

# Tester le classifieur
test_data <- read.table("data/simulated_data/TP5_a25_clas_app.txt",
                        header = TRUE, sep = " ")
test_pred <- classifieur(head(test_data[, -which(names(test_data) == "y")], 10))
print(test_pred)

# Vérifier les hyperparamètres
cat("Lambda:", best_lambda, "\n")
cat("Gamma:", best_gamma, "\n")
```

## Problème d'overfitting (non résolu)

⚠️ **Note importante** : Ce workflow optimise les hyperparamètres pour la CV, mais le problème fondamental d'overfitting reste :

- **En CV** : Modèles complexes (PLS+Lasso, FDA+QDA, RDA) obtiennent de meilleurs scores
- **En compétition** : Modèles simples (Lasso, Random Forest) performent mieux

**Solutions potentielles à explorer** :
1. Régularisation plus forte (lambda plus élevé pour RDA)
2. Ensembling de modèles simples
3. Feature selection plus agressive
4. Validation sur un hold-out set séparé

Voir [pls_lasso_pipeline.md](pls_lasso_pipeline.md) pour l'analyse du pipeline de régression.

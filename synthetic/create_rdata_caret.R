cat("=== CRÉATION DU FICHIER .RData POUR SOUMISSION (VERSION CARET) ===\n\n")

# Chargement des bibliothèques
library(pls)
library(glmnet)

# Chargement des données
data_path <- "./data/simulated_data/TP5_a25_reg_app.txt"
data_reg <- read.table(data_path, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_reg), "observations\n\n")

# Extraire X et y
X <- data_reg[, -which(names(data_reg) == "y")]
y <- data_reg$y

# === PIPELINE PLS + LASSO ===

# Étape 1: PLS pour réduction de dimensionnalité
cat("Entraînement PLS...\n")
set.seed(2025)
pls_model <- plsr(y ~ ., data = data_reg, scale = TRUE, validation = "CV", segments = 10)

# Trouver nombre optimal de composantes
msep_values <- MSEP(pls_model)$val[1, 1, ]
optimal_ncomp <- which.min(msep_values) - 1
n_comp_pls <- min(optimal_ncomp, 20)

cat("Nombre de composantes PLS:", n_comp_pls, "\n")

# Extraire les scores PLS
pls_scores <- scores(pls_model)[, 1:n_comp_pls]
data_pls <- data.frame(pls_scores, y = y)

# Étape 2: Lasso sur composantes PLS
cat("Entraînement Lasso sur composantes PLS...\n")
X_pls_matrix <- as.matrix(pls_scores)
lasso_pls_model <- cv.glmnet(X_pls_matrix, y, alpha = 1, nfolds = 10)

cat("Lambda optimal:", round(lasso_pls_model$lambda.min, 4), "\n")
cat("MSE CV estimé:", round(min(lasso_pls_model$cvm), 4), "\n\n")

# Le modèle final est le Lasso sur PLS
reg_model <- lasso_pls_model

# Fonction regresseur avec pipeline PLS + Lasso
regresseur <- function(test_set) {
  library(pls)
  library(glmnet)

  # Étape 1: Transformer avec PLS
  test_pls_scores <- predict(pls_model, newdata = test_set, type = "scores")[, 1:n_comp_pls]

  # Étape 2: Prédire avec Lasso
  test_pls_matrix <- as.matrix(test_pls_scores)
  predict(lasso_pls_model, newx = test_pls_matrix, s = "lambda.min")
}

# Test regresseur
cat("Test regresseur...\n")
test_pred <- regresseur(head(data_reg[, -which(names(data_reg) == "y")], 10))
cat("OK -", length(test_pred), "prédictions\n\n")

# ============================================================================
# PARTIE 2 : CLASSIFICATION
# ============================================================================

cat("=== CRÉATION DU FICHIER .RData POUR CLASSIFICATION (VERSION CARET) ===\n\n")

library(klaR)
library(caret)

# Chargement des données
data_path_clas <- "data/simulated_data/TP5_a25_clas_app.txt"
data_clas <- read.table(data_path_clas, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_clas), "observations\n\n")

data_clas$y <- as.factor(data_clas$y)
levels(data_clas$y) <- make.names(levels(data_clas$y))

cat("Distribution des classes:\n")
print(table(data_clas$y))

# === RDA (REGULARIZED DISCRIMINANT ANALYSIS) AVEC CARET TRAIN ===

cat("\nOptimisation des hyperparamètres RDA avec caret::train()...\n")

# Configuration du contrôle de validation croisée
train_control <- trainControl(
  method = "cv",
  number = 10,
  savePredictions = "final",
  classProbs = TRUE
)

# Grille de paramètres
rda_grid <- expand.grid(
  lambda = seq(0, 1, by = 0.1),
  gamma = seq(0, 1, by = 0.1)
)

# Seeds pour robustesse
seeds <- c(2025, 42, 123)

# Fonction multi-seed (comme dans le notebook)
run_model_multiseed <- function(method_name, data, grid = NULL) {
  accs <- c()
  models <- list()

  for (s in seeds) {
    set.seed(s)
    fit <- train(
      y ~ ., data = data,
      method = method_name,
      trControl = train_control,
      metric = "Accuracy",
      tuneGrid = grid
    )
    accs <- c(accs, max(fit$results$Accuracy))
    models[[as.character(s)]] <- fit
  }

  list(
    mean_acc = mean(accs),
    sd_acc = sd(accs),
    models = models,
    best = models[[as.character(seeds[which.max(accs)])]]
  )
}

# Lancer l'optimisation avec multi-seed
cat("Lancement de l'optimisation RDA (", nrow(rda_grid), "combinaisons × 3 seeds)...\n")
rda_res <- run_model_multiseed("rda", data_clas, rda_grid)

# Récupérer les meilleurs paramètres
best_lambda <- rda_res$best$bestTune$lambda
best_gamma <- rda_res$best$bestTune$gamma

cat("\nMeilleurs hyperparamètres trouvés (caret multi-seed):\n")
cat("  Lambda:", best_lambda, "\n")
cat("  Gamma:", best_gamma, "\n")
cat("  Accuracy CV moyenne:", round(rda_res$mean_acc, 4), "\n")
cat("  Écart-type:", round(rda_res$sd_acc, 4), "\n\n")

# Entraîner le modèle RDA final avec les meilleurs paramètres
cat("Entraînement du modèle RDA final...\n")
set.seed(2025)
class_model <- rda(y ~ ., data = data_clas, lambda = best_lambda, gamma = best_gamma)

# Fonction classifieur avec RDA
classifieur <- function(test_set) {
  library(klaR)

  # Prédire avec RDA
  preds <- predict(class_model, newdata = test_set)$class
  as.factor(gsub("^X", "", as.character(preds)))
}

# Test classifieur
cat("\nTest classifieur...\n")
test_pred_clas <- classifieur(head(data_clas[, -which(names(data_clas) == "y")], 10))
cat("OK -", length(test_pred_clas), "prédictions\n\n")

# Sauvegarde
cat("Sauvegarde dans env.RData...\n")
save("pls_model", "lasso_pls_model", "n_comp_pls", "regresseur",
     "class_model", "classifieur",
     "best_lambda", "best_gamma",
     file = "env.RData")
cat("Terminé !\n")

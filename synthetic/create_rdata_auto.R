cat("=== CRÉATION DU FICHIER .RData POUR SOUMISSION ===\n\n")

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

cat("=== CRÉATION DU FICHIER .RData POUR CLASSIFICATION ===\n\n")

library(klaR)

# Chargement des données
data_path_clas <- "./data/simulated_data/TP5_a25_clas_app.txt"
data_clas <- read.table(data_path_clas, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_clas), "observations\n\n")

data_clas$y <- as.factor(data_clas$y)
levels(data_clas$y) <- make.names(levels(data_clas$y))

cat("Distribution des classes:\n")
print(table(data_clas$y))

# === RDA (REGULARIZED DISCRIMINANT ANALYSIS) ===

cat("\nEntraînement du modèle RDA...\n")

# Hyperparamètres optimaux trouvés via grid search dans le notebook
# Source: RDA_Caret (create_rdata_caret.R)
# Accuracy CV moyenne: 0.672, SD: 0.0054
# Choix: λ=0.4 (régularisation équilibrée) pour meilleure généralisation
best_lambda <- 0.4
best_gamma <- 0.5

cat("Hyperparamètres utilisés (du notebook):\n")
cat("  Lambda:", best_lambda, "\n")
cat("  Gamma:", best_gamma, "\n\n")

# Entraîner le modèle RDA final sur TOUTES les données avec les meilleurs paramètres
cat("Entraînement du modèle RDA final sur toutes les données...\n")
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

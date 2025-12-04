cat("=== CRÉATION DU FICHIER .RData POUR SOUMISSION ===\n\n")

# Chargement des bibliothèques
library(pls)
library(glmnet)

# Chargement des données
data_path <- "data/simulated_data/TP5_a25_reg_app.txt"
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

library(MASS)
library(mda)

# Chargement des données
data_path_clas <- "data/simulated_data/TP5_a25_clas_app.txt"
data_clas <- read.table(data_path_clas, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_clas), "observations\n\n")

# Préparation des données
vars_categorical <- c("X46", "X47", "X48", "X49", "X50")
data_clas[vars_categorical] <- lapply(data_clas[vars_categorical], as.factor)
data_clas$y <- as.factor(data_clas$y)
levels(data_clas$y) <- make.names(levels(data_clas$y))

X_fda <- data_clas[, -which(names(data_clas) == "y")]
y_fda <- data_clas$y

cat("Distribution des classes:\n")
print(table(y_fda))

data_fda <- cbind(X_fda, y = y_fda)

# Entraîner FDA
cat("\nEntraînement du modèle FDA (degree=1, nprune=10)...\n")
set.seed(2025)
fda_model <- fda(y ~ ., data = data_fda, degree = 1, nprune = 10)

fda_scores <- predict(fda_model, type = "variates")
data_fda_qda <- data.frame(fda_scores, y = data_fda$y)

cat("Nombre de composantes FDA:", ncol(fda_scores), "\n")

# Entraîner QDA sur les composantes FDA
cat("Entraînement du modèle QDA sur composantes FDA...\n")
qda_model <- qda(y ~ ., data = data_fda_qda)

class_model <- qda_model

# Fonction classifieur
classifieur <- function(test_set) {
  library(MASS)
  library(mda)

  vars_categorical <- c("X46", "X47", "X48", "X49", "X50")
  test_set[vars_categorical] <- lapply(test_set[vars_categorical], as.factor)

  fda_test_scores <- predict(fda_model, newdata = test_set, type = "variates")
  fda_test_df <- as.data.frame(fda_test_scores)
  colnames(fda_test_df) <- colnames(data_fda_qda)[1:(ncol(data_fda_qda)-1)]

  preds <- predict(class_model, newdata = fda_test_df)$class
  as.factor(gsub("^X", "", as.character(preds)))
}

# Test classifieur
cat("\nTest classifieur...\n")
test_pred_clas <- classifieur(head(data_clas[, -which(names(data_clas) == "y")], 10))
cat("OK -", length(test_pred_clas), "prédictions\n\n")

# Sauvegarde
cat("Sauvegarde dans env.RData...\n")
save("reg_model", "regresseur", "class_model", "classifieur", file = "env.RData")
cat("Terminé !\n")

cat("=== CRÉATION DU FICHIER .RData POUR SOUMISSION ===\n\n")

# Chargement des bibliothèques
library(glmnet)

# Chargement des données
data_path <- "data/simulated_data/TP5_a25_reg_app.txt"
data_reg <- read.table(data_path, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_reg), "observations\n\n")

# Préparation des matrices
X <- data_reg[, -which(names(data_reg) == "y")]
X_matrix <- as.matrix(X)
y <- data_reg$y


# Entraîner le modèle Lasso avec validation croisée
reg_model <- cv.glmnet(X_matrix, y, alpha = 1, nfolds = 10)
cat("Lambda optimal:", round(reg_model$lambda.min, 4), "\n")

regresseur <- function(test_set) {
  library(glmnet)
  test_matrix <- as.matrix(test_set)
  predict(reg_model, newx = test_matrix, s = "lambda.min")
}

# Test de la fonction sur quelques lignes
cat("Test de la fonction regresseur...\n")
test_pred <- regresseur(head(data_reg[, -which(names(data_reg) == "y")], 10))
cat("Nombre de prédictions (test):", length(test_pred), "\n\n")

# ============================================================================
# PARTIE 2 : CLASSIFICATION
# ============================================================================

cat("=== CRÉATION DU FICHIER .RData POUR CLASSIFICATION ===\n\n")

# Chargement des bibliothèques
library(randomForest)

# Chargement des données
data_path_clas <- "data/simulated_data/TP5_a25_clas_app.txt"
data_clas <- read.table(data_path_clas, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_clas), "observations\n\n")

# Préparation des données
# vars_categorical <- c("X46", "X47", "X48", "X49", "X50")
# data_clas[vars_categorical] <- lapply(data_clas[vars_categorical], as.factor)
data_clas$y <- as.factor(data_clas$y)

# Séparer features et target
X_clas <- data_clas[, -which(names(data_clas) == "y")]
y_clas <- data_clas$y


cat("Distribution des classes:\n")
print(table(y_clas))

# Entraîner le modèle RF_Optimized avec les meilleurs hyperparamètres
# Trouvés par grid search: mtry=15, nodesize=5, ntree=800
cat("\nEntraînement du modèle Random Forest Optimisé...\n")
cat("Hyperparamètres: mtry=15, nodesize=5, ntree=800 + poids de classe\n\n")

final_data_clas <- cbind(X_clas, y = y_clas)
class_model <- randomForest(
  y ~ .,
  data = final_data_clas,
  ntree = 800,
  mtry = 15,
  nodesize = 5,
)

# Créer la fonction classifieur
classifieur <- function(test_set) {
  library(randomForest)
  # Prédictions
  predict(class_model, newdata = test_set)
}

# Test de la fonction sur quelques lignes
cat("Test de la fonction classifieur...\n")
test_pred_clas <- classifieur(head(data_clas[, -which(names(data_clas) == "y")], 10))
cat("Nombre de prédictions (test):", length(test_pred_clas), "\n")
cat("Prédictions:\n")
print(test_pred_clas)
cat("\n")


# Sauvegarder UNIQUEMENT les modèles et fonctions
save("reg_model", "regresseur", "class_model", "classifieur",
     file = "env.RData")

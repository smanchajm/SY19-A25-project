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

# Entraîner le modèle Lasso avec CV sur TOUTES les données
cat("Entraînement du modèle LASSO avec CV sur TOUTES les données...\n")
cv_lasso <- cv.glmnet(X_matrix, y, alpha = 1, nfolds = 10)

# Utiliser lambda.min (meilleur lambda)
lambda_opt <- cv_lasso$lambda.min
cat("Lambda optimal:", round(lambda_opt, 4), "\n")

# Entraîner le modèle final avec le lambda optimal
reg_model <- glmnet(X_matrix, y, alpha = 1, lambda = lambda_opt)

# Afficher quelques stats
coef_lasso <- coef(reg_model)
n_selected <- sum(coef_lasso != 0) - 1
cat("Variables sélectionnées:", n_selected, "/ 100\n\n")

# Créer la fonction regresseur
regresseur <- function(test_set) {
  library(glmnet)
  test_matrix <- as.matrix(test_set)
  predict(reg_model, newx = test_matrix, s = lambda_opt)
}

# Test de la fonction sur quelques lignes
cat("Test de la fonction regresseur...\n")
test_pred <- regresseur(head(data_reg[, -which(names(data_reg) == "y")], 10))
cat("Nombre de prédictions (test):", length(test_pred), "\n\n")

save("reg_model", "regresseur", file = "regression_submission.RData")
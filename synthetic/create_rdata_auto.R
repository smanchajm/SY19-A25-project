cat("=== CRÉATION DU FICHIER .RData POUR SOUMISSION ===\n\n")

# Chargement des bibliothèques
library(mgcv)

# Chargement des données
data_path <- "./data/simulated_data/TP5_a25_reg_app.txt"
data_reg <- read.table(data_path, header = TRUE, sep = " ", quote = "\"")

cat("Données chargées:", nrow(data_reg), "observations\n\n")

# === MODÈLE GAM (GENERALIZED ADDITIVE MODEL) ===

# Variables sélectionnées (top 61 variables par corrélation avec y)
top_vars <- c(
  "X2",  "X3",  "X6",  "X7",  "X8",  "X11", "X12", "X14", "X16", "X17", "X18", "X19", "X20", "X21", "X22",
  "X25", "X27", "X33", "X34", "X35", "X36", "X37", "X40", "X41", "X42", "X43", "X44", "X45", "X46", "X49",
  "X50", "X51", "X52", "X53", "X56", "X57", "X58", "X59", "X60", "X62", "X71", "X72", "X73", "X74", "X75",
  "X77", "X79", "X80", "X81", "X82", "X84", "X85", "X86", "X90", "X91", "X93", "X94", "X96", "X97", "X98", "X99"
)

cat("Nombre de variables sélectionnées:", length(top_vars), "\n")

# Créer la formule GAM avec splines sur chaque variable
cat("Création de la formule GAM...\n")
gam_formula_str <- paste("y ~", paste(paste0("s(", top_vars, ", k=10)"), collapse = " + "))
gam_formula <- as.formula(gam_formula_str)

# Entraîner le modèle GAM avec bam() (plus rapide que gam())
cat("Entraînement du modèle GAM...\n")
reg_model <- mgcv::bam(
  gam_formula,
  data = data_reg,
  method = "fREML",   # plus rapide que REML standard
  select = TRUE,      # sélection automatique des termes
  gamma = 1.4,        # pénalisation supplémentaire pour éviter overfitting
  discrete = TRUE     # approximation rapide
)

cat("Modèle GAM entraîné avec succès\n")

# Fonction regresseur avec GAM
regresseur <- function(test_set) {
  library(mgcv)

  # Prédire avec le modèle GAM
  as.vector(predict(reg_model, newdata = test_set, type = "response"))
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
best_lambda <- 0.55
best_gamma <- 0.0

cat("Hyperparamètres utilisés (du notebook):\n")
cat("  Lambda:", best_lambda, "\n")
cat("  Gamma:", best_gamma, "\n\n")

# Entraîner le modèle RDA final sur TOUTES les données avec les meilleurs paramètres
cat("Entraînement du modèle RDA final sur toutes les données...\n")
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
save("reg_model", "regresseur", "top_vars",
     "class_model", "classifieur",
     "best_lambda", "best_gamma",
     file = "env.RData")
cat("Terminé !\n")

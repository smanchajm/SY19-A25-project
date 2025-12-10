# =============================================================================
# SCRIPT: Recherche du meilleur modèle pour la prédiction de PCOS
# Auteur: Data Scientist - Analyse automatisée
# Date: Décembre 2025
# Objectif: Trouver le meilleur modèle de classification pour prédire PCOS
# =============================================================================

# === 1. CHARGEMENT DES BIBLIOTHÈQUES ===
cat("=== CHARGEMENT DES BIBLIOTHÈQUES ===\n")
suppressMessages({
  library(caret)
  library(randomForest)
  library(MASS)
  library(e1071)
  library(pROC)
  library(glmnet)
  library(gbm)
  library(kernlab)
  library(dplyr)
  library(ggplot2)
})
cat("✓ Bibliothèques chargées avec succès\n\n")

# === 2. CHARGEMENT DES DONNÉES ===
cat("=== CHARGEMENT DES DONNÉES ===\n")
df <- read.csv("data/data without infertility _final.csv")
cat("Dimensions initiales:", dim(df)[1], "observations x", dim(df)[2], "variables\n\n")

# === 3. NETTOYAGE DES DONNÉES ===
cat("=== NETTOYAGE DES DONNÉES ===\n")

# Renommer la variable cible
if ("PCOS..Y.N." %in% names(df)) {
  names(df)[names(df) == "PCOS..Y.N."] <- "PCOS"
}

# Supprimer les colonnes non-informatives
cols_to_remove <- c("Sl..No", "Patient.File.No.", "X")
df <- df[, !(names(df) %in% cols_to_remove)]
cat("✓ Colonnes non-informatives supprimées\n")

# Convertir AMH en numérique
df$AMH.ng.mL. <- suppressWarnings(as.numeric(as.character(df$AMH.ng.mL.)))

# Supprimer les valeurs manquantes
na_count <- sum(is.na(df))
if (na_count > 0) {
  df <- na.omit(df)
  cat("✓ Suppression de", na_count, "valeurs manquantes\n")
}

# Supprimer les outliers aberrants
outlier_indices <- unique(c(
  which(df$Pulse.rate.bpm. < 40),
  which(df$Cycle.length.days. == 0),
  which(df$FSH.mIU.mL. > 4000),
  which(df$LH.mIU.mL. > 500),
  which(df$FSH.LH > 300),
  which(df$Vit.D3..ng.mL. > 1000),
  which(df$BP._Systolic..mmHg. < 60),
  which(df$BP._Diastolic..mmHg. < 40)
))

if (length(outlier_indices) > 0) {
  df <- df[-outlier_indices, ]
  cat("✓ Suppression de", length(outlier_indices), "outliers aberrants\n")
}

cat("Dimensions après nettoyage:", dim(df)[1], "observations x", dim(df)[2], "variables\n\n")

# === 4. FEATURE ENGINEERING ===
cat("=== FEATURE ENGINEERING ===\n")

# Transformations logarithmiques pour variables hormonales
df$log_FSH <- log1p(df$FSH.mIU.mL.)
df$log_LH <- log1p(df$LH.mIU.mL.)
df$log_AMH <- log1p(df$AMH.ng.mL.)
df$log_TSH <- log1p(df$TSH..mIU.L.)

# Variables dérivées pour les follicules
df$Follicle_Total <- df$Follicle.No...L. + df$Follicle.No...R.
df$Follicle_Asymmetry <- abs(df$Follicle.No...L. - df$Follicle.No...R.)

# Seuil clinique AMH (AMH > 4 ng/mL indicateur PCOS)
df$AMH_High <- as.factor(ifelse(df$AMH.ng.mL. > 4, 1, 0))

# Catégorisation BMI (OMS)
df$BMI_Category <- cut(df$BMI,
                       breaks = c(-Inf, 18.5, 25, 30, Inf),
                       labels = c("Underweight", "Normal", "Overweight", "Obese"))

# Interactions
df$BMI_AMH_interaction <- df$BMI * df$AMH.ng.mL.
df$Follicle_AMH_interaction <- df$Follicle_Total * df$AMH.ng.mL.

cat("✓ Feature engineering terminé:", ncol(df), "variables\n\n")

# === 5. PRÉPARATION POUR LA MODÉLISATION ===
cat("=== PRÉPARATION POUR LA MODÉLISATION ===\n")

# Convertir la cible en facteur
df$PCOS <- factor(df$PCOS, levels = c(0, 1), labels = c("No", "Yes"))

# Distribution de la cible
cat("Distribution de la variable cible:\n")
print(table(df$PCOS))
cat("\n")

# Convertir les variables catégorielles en facteurs
categorical_vars <- grep("Y\\.N\\.$", names(df), value = TRUE)
df[categorical_vars] <- lapply(df[categorical_vars], as.factor)
df$Blood.Group <- as.factor(df$Blood.Group)
df$Cycle.R.I. <- as.factor(df$Cycle.R.I.)

# Créer une version numérique pour certains modèles
df_numeric <- df
for (v in names(df_numeric)) {
  if (v != "PCOS" && is.factor(df_numeric[[v]])) {
    # Convertir les facteurs en codes numériques (1, 2, 3, ...)
    df_numeric[[v]] <- as.numeric(df_numeric[[v]])
  }
}

# Supprimer NA générés par la conversion
df_numeric <- na.omit(df_numeric)

cat("Dimensions après conversion numérique:", dim(df_numeric)[1], "observations\n")

# === 6. SPLIT TRAIN/TEST (80/20) ===
cat("=== SPLIT TRAIN/TEST ===\n")
set.seed(2025)

trainIndex <- createDataPartition(df_numeric$PCOS, p = 0.8, list = FALSE)
train_data <- df_numeric[trainIndex, ]
test_data <- df_numeric[-trainIndex, ]

cat("Train:", nrow(train_data), "observations\n")
cat("Test:", nrow(test_data), "observations\n")
cat("Distribution Train:", round(prop.table(table(train_data$PCOS)) * 100, 1), "%\n")
cat("Distribution Test:", round(prop.table(table(test_data$PCOS)) * 100, 1), "%\n\n")

# === 7. CONFIGURATION DE LA VALIDATION CROISÉE ===
cat("=== CONFIGURATION VALIDATION CROISÉE ===\n")

cv_control <- trainControl(
  method = "cv",
  number = 5,
  savePredictions = "final",
  classProbs = TRUE,
  summaryFunction = function(data, lev = NULL, model = NULL) {
    cm <- confusionMatrix(data$pred, data$obs, positive = "Yes")
    balanced_acc <- cm$byClass["Balanced Accuracy"]
    sensitivity <- cm$byClass["Sensitivity"]
    specificity <- cm$byClass["Specificity"]
    roc_obj <- roc(data$obs, data$Yes, levels = rev(levels(data$obs)), quiet = TRUE)
    auc_val <- as.numeric(auc(roc_obj))
    precision <- cm$byClass["Pos Pred Value"]
    f1 <- 2 * (precision * sensitivity) / (precision + sensitivity)
    accuracy <- cm$overall["Accuracy"]
    c(
      BalancedAccuracy = balanced_acc,
      Sensitivity = sensitivity,
      Specificity = specificity,
      AUC = auc_val,
      F1 = f1,
      Accuracy = accuracy
    )
  },
  verboseIter = FALSE,
  allowParallel = TRUE
)

cat("✓ Validation croisée 5-fold configurée\n")
cat("Métrique principale: Balanced Accuracy\n\n")

# === 8. ENTRAÎNEMENT DES MODÈLES ===
cat("=== ENTRAÎNEMENT DES MODÈLES ===\n")
cat("(Cela peut prendre quelques minutes...)\n\n")

models <- list()
model_names <- c()

# 1. Régression Logistique
cat("1/10 - Régression Logistique... ")
set.seed(2025)
models$logistic <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "glm", trControl = cv_control, metric = "BalancedAccuracy")
}, error = function(e) NULL)
model_names <- c(model_names, "Logistic Regression")
cat("✓\n")

# 2. Random Forest
cat("2/10 - Random Forest... ")
set.seed(2025)
models$rf <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "rf", trControl = cv_control, metric = "BalancedAccuracy",
        tuneGrid = expand.grid(mtry = c(3, 5, 7)), ntree = 300)
}, error = function(e) NULL)
model_names <- c(model_names, "Random Forest")
cat("✓\n")

# 3. LDA
cat("3/10 - LDA... ")
set.seed(2025)
models$lda <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "lda", trControl = cv_control, metric = "BalancedAccuracy")
}, error = function(e) NULL)
model_names <- c(model_names, "LDA")
cat("✓\n")

# 4. Ridge Logistic Regression
cat("4/10 - Ridge Logistic... ")
set.seed(2025)
models$ridge <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "glmnet", trControl = cv_control, metric = "BalancedAccuracy",
        tuneGrid = expand.grid(alpha = 0, lambda = 10^seq(-3, 1, length = 20)))
}, error = function(e) NULL)
model_names <- c(model_names, "Ridge Logistic")
cat("✓\n")

# 5. Lasso Logistic Regression
cat("5/10 - Lasso Logistic... ")
set.seed(2025)
models$lasso <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "glmnet", trControl = cv_control, metric = "BalancedAccuracy",
        tuneGrid = expand.grid(alpha = 1, lambda = 10^seq(-3, 1, length = 20)))
}, error = function(e) NULL)
model_names <- c(model_names, "Lasso Logistic")
cat("✓\n")

# 6. Elastic Net
cat("6/10 - Elastic Net... ")
set.seed(2025)
models$en <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "glmnet", trControl = cv_control, metric = "BalancedAccuracy",
        tuneLength = 15)
}, error = function(e) NULL)
model_names <- c(model_names, "Elastic Net")
cat("✓\n")

# 7. SVM Linear
cat("7/10 - SVM Linear... ")
set.seed(2025)
models$svm_linear <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "svmLinear", trControl = cv_control, metric = "BalancedAccuracy",
        preProcess = c("center", "scale"))
}, error = function(e) NULL)
model_names <- c(model_names, "SVM Linear")
cat("✓\n")

# 8. SVM RBF
cat("8/10 - SVM RBF... ")
set.seed(2025)
models$svm_rbf <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "svmRadial", trControl = cv_control, metric = "BalancedAccuracy",
        preProcess = c("center", "scale"), tuneLength = 8)
}, error = function(e) NULL)
model_names <- c(model_names, "SVM RBF")
cat("✓\n")

# 9. GBM (Gradient Boosting)
cat("9/10 - GBM... ")
set.seed(2025)
models$gbm <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "gbm", trControl = cv_control, metric = "BalancedAccuracy",
        verbose = FALSE, tuneLength = 8)
}, error = function(e) NULL)
model_names <- c(model_names, "GBM")
cat("✓\n")

# 10. KNN
cat("10/10 - KNN... ")
set.seed(2025)
models$knn <- tryCatch({
  train(PCOS ~ ., data = train_data, method = "knn", trControl = cv_control, metric = "BalancedAccuracy",
        preProcess = c("center", "scale"), tuneLength = 15)
}, error = function(e) NULL)
model_names <- c(model_names, "KNN")
cat("✓\n\n")

# === 9. ÉVALUATION SUR LE JEU DE TEST ===
cat("=== ÉVALUATION SUR LE JEU DE TEST ===\n\n")

evaluate_model <- function(model, test_data, model_name) {
  if (is.null(model)) {
    return(data.frame(
      Model = model_name,
      BalancedAccuracy = NA,
      Sensitivity = NA,
      Specificity = NA,
      AUC = NA,
      F1 = NA,
      Accuracy = NA
    ))
  }
  
  preds <- predict(model, newdata = test_data)
  proba <- try(predict(model, newdata = test_data, type = "prob"), silent = TRUE)
  
  if (!inherits(proba, "try-error") && "Yes" %in% colnames(proba)) {
    auc_val <- as.numeric(pROC::auc(test_data$PCOS, proba[, "Yes"]))
  } else {
    auc_val <- NA
  }
  
  cm <- confusionMatrix(preds, test_data$PCOS, positive = "Yes")
  
  data.frame(
    Model = model_name,
    BalancedAccuracy = round(unname(cm$byClass["Balanced Accuracy"]), 4),
    Sensitivity = round(unname(cm$byClass["Sensitivity"]), 4),
    Specificity = round(unname(cm$byClass["Specificity"]), 4),
    AUC = round(auc_val, 4),
    F1 = round(unname(cm$byClass["F1"]), 4),
    Accuracy = round(unname(cm$overall["Accuracy"]), 4)
  )
}

# Évaluer tous les modèles
results <- data.frame()
for (i in seq_along(models)) {
  model_name <- model_names[i]
  model <- models[[i]]
  result <- evaluate_model(model, test_data, model_name)
  results <- rbind(results, result)
}

# Trier par Balanced Accuracy décroissante
results <- results[order(-results$BalancedAccuracy), ]
rownames(results) <- NULL

# === 10. RÉSULTATS ===
cat("╔══════════════════════════════════════════════════════════════════════════════╗\n")
cat("║                    RÉSULTATS DE LA COMPARAISON DES MODÈLES                   ║\n")
cat("╠══════════════════════════════════════════════════════════════════════════════╣\n")
print(results, row.names = FALSE)
cat("╚══════════════════════════════════════════════════════════════════════════════╝\n\n")

# === 11. MEILLEUR MODÈLE ===
best_model_name <- results$Model[1]
best_ba <- results$BalancedAccuracy[1]
best_model <- models[[which(model_names == best_model_name)]]

cat("════════════════════════════════════════════════════════════════════════════════\n")
cat("                           MEILLEUR MODÈLE IDENTIFIÉ                            \n")
cat("════════════════════════════════════════════════════════════════════════════════\n")
cat("\n🏆 MODÈLE:", best_model_name, "\n")
cat("   Balanced Accuracy:", best_ba, "\n")
cat("   Sensitivity:", results$Sensitivity[1], "\n")
cat("   Specificity:", results$Specificity[1], "\n")
cat("   AUC:", results$AUC[1], "\n")
cat("   F1-Score:", results$F1[1], "\n")
cat("   Accuracy:", results$Accuracy[1], "\n\n")

# Hyperparamètres du meilleur modèle
if (!is.null(best_model$bestTune)) {
  cat("Hyperparamètres optimaux:\n")
  print(best_model$bestTune)
  cat("\n")
}

# === 12. ANALYSE DU MEILLEUR MODÈLE ===
cat("════════════════════════════════════════════════════════════════════════════════\n")
cat("                        ANALYSE DU MEILLEUR MODÈLE                              \n")
cat("════════════════════════════════════════════════════════════════════════════════\n\n")

# Matrice de confusion sur le test set
cat("MATRICE DE CONFUSION (Test Set):\n")
preds_best <- predict(best_model, newdata = test_data)
cm_best <- confusionMatrix(preds_best, test_data$PCOS, positive = "Yes")
print(cm_best$table)
cat("\n")

# Feature Importance (si disponible)
if (best_model_name %in% c("Random Forest", "GBM")) {
  cat("TOP 10 VARIABLES IMPORTANTES:\n")
  importance_df <- varImp(best_model)
  importance_table <- as.data.frame(importance_df$importance)
  importance_table$Variable <- rownames(importance_table)
  importance_table <- importance_table[order(-importance_table$Overall), ]
  print(head(importance_table[, c("Variable", "Overall")], 10), row.names = FALSE)
  cat("\n")
} else if (best_model_name %in% c("Lasso Logistic", "Ridge Logistic", "Elastic Net")) {
  cat("COEFFICIENTS DU MODÈLE (variables sélectionnées):\n")
  coefs <- coef(best_model$finalModel, s = best_model$bestTune$lambda)
  coefs_df <- data.frame(Variable = rownames(as.matrix(coefs)), Coefficient = as.numeric(as.matrix(coefs)))
  coefs_df <- coefs_df[coefs_df$Coefficient != 0 & coefs_df$Variable != "(Intercept)", ]
  coefs_df <- coefs_df[order(-abs(coefs_df$Coefficient)), ]
  print(head(coefs_df, 15), row.names = FALSE)
  cat("\n")
}

# === 13. RECOMMANDATION ===
cat("════════════════════════════════════════════════════════════════════════════════\n")
cat("                             RECOMMANDATION                                     \n")
cat("════════════════════════════════════════════════════════════════════════════════\n\n")
cat("Le meilleur modèle pour prédire le PCOS est:", best_model_name, "\n\n")
cat("Ce modèle atteint une Balanced Accuracy de", best_ba, "sur le jeu de test,\n")
cat("(moyenne de sensibilité", round(results$Sensitivity[1] * 100, 1), "% et spécificité", round(results$Specificity[1] * 100, 1), "%)\n\n")

if (results$Sensitivity[1] > 0.8) {
  cat("✓ Bonne sensibilité (", results$Sensitivity[1], "): détecte bien les cas PCOS\n")
} else {
  cat("⚠ Sensibilité modérée (", results$Sensitivity[1], "): pourrait manquer certains cas PCOS\n")
}

if (results$Specificity[1] > 0.8) {
  cat("✓ Bonne spécificité (", results$Specificity[1], "): peu de faux positifs\n")
} else {
  cat("⚠ Spécificité modérée (", results$Specificity[1], "): quelques faux positifs possibles\n")
}

cat("\n")
cat("════════════════════════════════════════════════════════════════════════════════\n")
cat("                        FIN DE L'ANALYSE                                        \n")
cat("════════════════════════════════════════════════════════════════════════════════\n")

# Sauvegarder les résultats
write.csv(results, "resultats_comparaison_modeles.csv", row.names = FALSE)
cat("\n✓ Résultats sauvegardés dans 'resultats_comparaison_modeles.csv'\n")

# Sauvegarder le meilleur modèle
saveRDS(best_model, "meilleur_modele_pcos.rds")
cat("✓ Meilleur modèle sauvegardé dans 'meilleur_modele_pcos.rds'\n")

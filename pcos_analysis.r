# filepath: d:\Utilisateur\Documents\School\UTC\UV\GI05_AOS3\SY19\projet\SY19-A25-project\draft\pcos_analysis.r
# --- 1. Chargement des données ---
pcos <- read.csv(file = "./data/data without infertility _final.csv", 
                 header = TRUE, sep = ",", row.names = NULL)

cat("Dimensions initiales :", dim(pcos), "\n")

# --- 2. Correction de la structure (Colonnes & Types) ---

# Suppression de la colonne fantôme 'X'
pcos$X <- NULL

# Suppression des colonnes non-informatives
non_informative_cols <- c("Sl..No", "Patient.File.No.")
pcos <- pcos[ , !(names(pcos) %in% non_informative_cols)]

# Correction du type AMH (Character -> Numeric)
# Les valeurs invalides (ex: "a") deviennent NA
pcos$AMH.ng.mL. <- suppressWarnings(as.numeric(as.character(pcos$AMH.ng.mL.)))

# Conversion des colonnes catégorielles (finissant par Y.N.) en facteurs
categorical_vars <- grep("Y\\.N\\.$", names(pcos), value = TRUE)
pcos[categorical_vars] <- lapply(pcos[categorical_vars], as.factor)

# Among the integer variables, get the unique values counts
integer_vars <- sapply(pcos, is.integer)
unique_counts <- sapply(pcos[ , integer_vars], function(x) length(unique(x)))
cat("\nNombre de valeurs uniques pour les variables entières :\n")
print(unique_counts)
# Based on the nature and on the number of unique values, convert `Blood.Group` and `Cycle.R.I` to factors
pcos$Blood.Group <- as.factor(pcos$Blood.Group)
pcos$Cycle.R.I. <- as.factor(pcos$Cycle.R.I.)

# --- 3. Nettoyage des données (Lignes) ---

# Gestion des valeurs manquantes (NA)
# Cela inclut les NA générés par la conversion d'AMH
na_rows <- sum(!complete.cases(pcos))
if (na_rows > 0) {
  cat("Suppression de", na_rows, "lignes contenant des valeurs manquantes.\n")
  pcos <- pcos[complete.cases(pcos), ]
}

# Vérification des doublons
dup_rows <- sum(duplicated(pcos))
if (dup_rows > 0) {
  cat("Attention :", dup_rows, "lignes dupliquées détectées.\n")
  # pcos <- pcos[!duplicated(pcos), ] # Décommenter pour supprimer
}

# --- 4. Inspection Finale ---
cat("\nDimensions finales :", dim(pcos), "\n")
str(pcos)


# --------------------------- Visualisations ---------------------------

# # Boxplots des variables numériques
# pdf("figures/pcos/boxplots_variables.pdf")
# par(mfrow = c(3, 3))
# numeric_vars <- sapply(pcos, is.numeric)
# for (var in names(pcos)[numeric_vars]) {
#   boxplot(pcos[[var]], main = paste("Boxplot de", var), ylab = var, col = "lightgreen")
# }
# dev.off()
## Valeurs aberrantes détectées dans plusieurs variables numériques.

# Traitement des valeurs aberrantes au cas par cas, par observation visuelle et par règle métier (médical).

problematic_indices <- c()

# Individus à marquer:
# - Pulse.rate.bpm. < 40
# - Cycle.length.days. = 0
# - FSH.mIU.mL. > 4000
# - LH.mIU.mL. > 500
# - FSH.LH > 500
# - TSH.mIU.L. > 50 and AMH.ng.mL. > 50 (valeur à ~65 : pas sûr si c'est problématique)
# - Vit.D3.ng.mL. > 1000
# - RBS.mg.dl. > 200 (pas sûr)
# - BP._Systolic..mmHg. < 60
# - BP._Diastolic..mmHg. < 40

problematic_indices <- unique(c(
  problematic_indices,
  which(pcos$Pulse.rate.bpm. < 40),
  which(pcos$Cycle.length.days. == 0),
  which(pcos$FSH.mIU.mL. > 4000),
  which(pcos$LH.mIU.mL. > 500),
  which(pcos$FSH.LH > 300),
  # which(pcos$TSH.mIU.L. > 50 & pcos$AMH.ng.mL. > 50),
  which(pcos$Vit.D3..ng.mL. > 1000),
  # which(pcos$PRL.ng.mL. > 40),
  # which(pcos$RBS.mg.dl. > 200),
  which(pcos$BP._Systolic..mmHg. < 60),
  which(pcos$BP._Diastolic..mmHg. < 40)
))

# Suppression des observations problématiques
if (length(problematic_indices) > 0) {
  cat("Suppression de", length(problematic_indices), "observations avec valeurs aberrantes.\n")
  pcos <- pcos[-problematic_indices, ]
}


# Boxplots des variables numériques
pdf("figures/pcos/boxplots_variables.pdf")
par(mfrow = c(3, 3))
numeric_vars <- sapply(pcos, is.numeric)
for (var in names(pcos)[numeric_vars]) {
  boxplot(pcos[[var]], main = paste("Boxplot de", var), ylab = var, col = "lightgreen")
}
dev.off()

# PRG.ng.mL: very high value for a pregnant patient.

# Distributions des variables numériques
pdf("figures/pcos/histogrammes_variables.pdf")
par(mfrow = c(3, 3))
numeric_vars <- sapply(pcos, is.numeric)
for (var in names(pcos)[numeric_vars]) {
  hist(pcos[[var]], main = paste("Histogramme de", var), xlab = var, col = "lightblue", border = "black")
}
dev.off()

# Countplot des variables catégorielles
pdf("figures/pcos/countplots_variables.pdf")
par(mfrow = c(3, 3))
categorical_vars <- sapply(pcos, is.factor)
for (var in names(pcos)[categorical_vars]) {
  plot(pcos[[var]], main = paste("Countplot de", var), xlab = var, col = "lightcoral")
}
dev.off()

# Corrélation entre variables numériques
library(corrplot)
numeric_data <- pcos[ , sapply(pcos, is.numeric)]
cor_matrix <- cor(numeric_data)
pdf("figures/pcos/correlation_matrix.pdf", width = 10, height = 8)
corrplot(cor_matrix, method = "color", type = "upper", tl.col = "black", tl.srt = 45, 
         title = "Matrice de Corrélation des Variables Numériques", mar = c(0,0,1,0))
dev.off()

# Countplot des variables catégorielles avec hue PCOS
library(ggplot2)
pdf("figures/pcos/countplots_categorical_with_pcos.pdf")
categorical_vars <- names(pcos)[sapply(pcos, is.factor)]
for (var in categorical_vars) {
  p <- ggplot(pcos, aes_string(x = var, fill = "PCOS..Y.N.")) +
    geom_bar(position = "stack") +
    labs(title = paste("Countplot de", var, "par PCOS"), x = var, y = "Count") +
    theme_minimal()
  print(p)
}
dev.off()

# Variables qualitatives expliquant PCOS:
# - Weight.gain.Y.N.
# - hair.growth.Y.N.
# - Skin.darkening..Y.N.
# - Hair.loss.Y.N. (dans une moindre mesure)
# - Pimples.Y.N.
# - Cycle.R.I.
# - Fast.food..Y.N.
# - Reg.Exercise.Y.N.

# Corrélation entre variables numériques et PCOS
library(reshape2)
numeric_data$PCOS..Y.N. <- as.numeric(pcos$PCOS..Y.N.) - 1
melted_cor <- melt(cor(numeric_data))

pdf("figures/pcos/correlation_with_pcos.pdf", width = 8, height = 6)

# MODIFICATION : On filtre pour ne garder que les corrélations AVEC PCOS (Var2), 
# mais on exclut la corrélation de PCOS avec elle-même (Var1)
plot_data <- melted_cor[melted_cor$Var2 == "PCOS..Y.N." & melted_cor$Var1 != "PCOS..Y.N.", ]

ggplot(data = plot_data, aes(x = reorder(Var1, value), y = value)) + # J'ai ajouté reorder() pour trier les barres, c'est plus lisible
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Corrélation des Variables Numériques avec PCOS", x = "Variables", y = "Corrélation") +
  theme_minimal()
dev.off()

# PCA dans le premier plan 
pca <- prcomp(numeric_data[ , names(numeric_data) != "PCOS..Y.N."], center = TRUE, scale. = TRUE)
pca_data <- data.frame(pca$x, PCOS = pcos$PCOS..Y.N.)
pdf("figures/pcos/pca_plot.pdf")
ggplot(pca_data, aes(x = PC1, y = PC2, color = PCOS)) +
  geom_point(alpha = 0.7) +
  labs(title = "PCA des Variables Numériques", x = "PC1", y = "PC2") +
  theme_minimal()
dev.off()

# FDA
library(MASS)
fda_model <- lda(PCOS..Y.N. ~ ., data = pcos)
fda_data <- data.frame(predict(fda_model)$x, PCOS = pcos$PCOS..Y.N.)
pdf("figures/pcos/fda_plot.pdf")
ggplot(fda_data, aes(x = LD1, color = PCOS)) +
  geom_density() +
  labs(title = "FDA des Variables Numériques (1D représenté par des densités)", x = "LD1", y = "Densité") +
  theme_minimal()
dev.off()
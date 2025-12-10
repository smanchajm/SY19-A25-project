# Méthodologie Classification PCOS - Guide de Réutilisation

## 📋 Table des matières

1. [Contexte et Objectif](#contexte-et-objectif)
2. [Pipeline Complet](#pipeline-complet)
3. [Pourquoi cette Démarche ?](#pourquoi-cette-démarche)
4. [Méthodes de Sélection de Variables](#méthodes-de-sélection-de-variables)
5. [Résultats et Performance](#résultats-et-performance)
6. [Interprétabilité du Meilleur Modèle](#interprétabilité-du-meilleur-modèle)
7. [Guide de Réutilisation](#guide-de-réutilisation)
8. [Conclusion](#conclusion)

---

## Contexte et Objectif

### Problème
- **Dataset**: 538 patientes avec 40 variables cliniques/hormonales
- **Target**: Classification binaire PCOS (Yes/No)
- **Déséquilibre**: 67% non-PCOS, 33% PCOS (ratio 2:1)
- **Contrainte**: Contexte médical → besoin d'**interprétabilité maximale**

### Objectif
Développer un modèle de classification qui :
1. **Maximise la Balanced Accuracy** (traite équitablement les deux classes)
2. **Est interprétable** par un médecin (pas de boîte noire)
3. **Minimise les faux positifs** (haute spécificité)
4. **Identifie les biomarqueurs clés** (sélection de variables)

---

## Pipeline Complet

```
1. Preprocessing
   ├── Nettoyage (outliers, NA)
   ├── Conversion facteurs → numériques
   └── Stratified train/test split (80/20)

2. Modèles Baseline (toutes les variables)
   ├── Logistic Regression (GLM)
   ├── Random Forest
   ├── LDA / RDA
   └── Naive Bayes, KNN, SVM, GBM, Ridge, Lasso, Elastic Net

3. Sélection de Variables (2 méthodes)
   ├── RFE (Recursive Feature Elimination) avec Random Forest
   └── FDA (Fisher Discriminant Analysis) avec MARS

4. Réentraînement avec Variables Sélectionnées
   ├── 10 modèles avec variables RFE
   └── 9 modèles avec variables FDA

5. Évaluation et Interprétation
   ├── Comparaison sur test set (Balanced Accuracy, Sens, Spec, AUC)
   ├── Sélection du meilleur modèle
   └── Analyse détaillée (coefficients, odds ratios, équation)
```

---

## Pourquoi cette Démarche ?

### 1. **Pourquoi 3 stratégies (Aucune / RFE / FDA) ?**

| Stratégie | Objectif | Avantage |
|-----------|----------|----------|
| **Aucune sélection** | Baseline de référence | Utilise toute l'information disponible, pas de biais de sélection |
| **RFE (Random Forest)** | Sélection non-linéaire | Capture interactions complexes, robuste aux corrélations |
| **FDA (Fisher/MARS)** | Sélection discriminante | Maximise séparation des classes, projection optimale |

**Raison** : Comparer si la sélection améliore la performance et l'interprétabilité. Dans notre cas :
- **FDA > RFE** (89% vs ~88% BA sur meilleur modèle)
- **Sélection > Toutes variables** (réduit overfitting, améliore généralisation)

### 2. **Pourquoi Balanced Accuracy comme métrique principale ?**

**Problème avec Accuracy classique** :
```
Si le modèle prédit "non-PCOS" pour tout le monde :
Accuracy = 67% (car 67% sont non-PCOS)
→ Modèle inutile qui ne détecte aucun cas PCOS !
```

**Balanced Accuracy** = (Sensitivity + Specificity) / 2
- **Sensitivity (Rappel)** : % de vrais PCOS détectés (important pour ne pas manquer de cas)
- **Specificity** : % de vrais non-PCOS identifiés (évite faux positifs = anxiété inutile)

**En médecine** : On veut **équilibrer** les deux classes → BA est la métrique de référence.

### 3. **Pourquoi 5-fold CV au lieu de 10-fold ?**

- **Compromis vitesse/robustesse** : 5-fold = 5 entraînements, 10-fold = 10 entraînements
- **Avec ~30 modèles** à tester : 5-fold CV réduit le temps de calcul de moitié
- **Dataset modeste** (430 train) : Différence entre 5 et 10-fold est faible

### 4. **Pourquoi train/test split 80/20 au lieu de CV pure ?**

- **Test set indépendant** : Mesure la vraie performance de généralisation (non biaisée)
- **CV sur train uniquement** : Sélectionne hyperparamètres sans "voir" le test
- **Validation finale** : Test set = simulation de nouveaux patients jamais vus

---

## Méthodes de Sélection de Variables

### RFE (Recursive Feature Elimination)

**Principe** :
1. Entraîner un Random Forest avec **toutes les variables**
2. Classer les variables par **importance**
3. **Éliminer** les moins importantes
4. **Répéter** jusqu'à trouver le nombre optimal (via CV)

**Configuration** :
```r
rfe_control <- rfeControl(
  functions = rfFuncs,       # Random Forest pour évaluation
  method = "cv",
  number = 5,
  verbose = FALSE
)

# Tester différentes tailles : 5, 10, 15, 20, 25, 30, 40, all
rfe_results <- rfe(x, y, sizes = feature_sizes, rfeControl = rfe_control)
```

**Avantages** :
- ✅ **Wrapper method** : évalue performance directement
- ✅ **Capture interactions** : RF détecte relations non-linéaires
- ✅ **Robuste** : gère multicolinéarité et outliers

**Inconvénients** :
- ❌ **Coût computationnel** : entraîne plusieurs modèles RF
- ❌ **Instable** : résultats varient selon seed (atténué avec CV)

### FDA (Fisher Discriminant Analysis)

**Principe** :
1. Entraîner FDA avec **MARS** (Multivariate Adaptive Regression Splines)
2. MARS crée **splines adaptatives** sur chaque variable
3. Garder uniquement les variables **utilisées dans les splines**
4. **Fallback** : si < 5 variables, utiliser LDA scaling (importance des coefficients discriminants)

**Configuration** :
```r
fda_full <- fda(
  PCOS ~ .,
  data = df_numeric_train,
  method = mars,  # MARS pour sélection automatique
  degree = 1      # Interactions linéaires seulement
)

# Extraire variables des termes MARS (ex: "h(X1-0.5)" → X1)
selected_vars_fda <- unique(extract_var_from_terms(mars_summary$selected.terms))
```

**Avantages** :
- ✅ **Embedded method** : sélection intégrée à l'entraînement
- ✅ **Projection optimale** : maximise séparation Fisher des classes
- ✅ **Rapide** : un seul entraînement FDA/MARS
- ✅ **Parcimonieux** : sélectionne peu de variables (bon pour interprétabilité)

**Inconvénients** :
- ❌ **Assume linéarité** : FDA est une extension de LDA (linéaire)
- ❌ **Peu de variables** : peut sélectionner trop peu (d'où le fallback LDA)

### Comparaison RFE vs FDA

| Critère | RFE | FDA |
|---------|-----|-----|
| Type | Wrapper (externe) | Embedded (interne) |
| Algorithme | Random Forest | Fisher + MARS |
| Linéarité | Non-linéaire | Linéaire + splines |
| Nombre de variables sélectionnées | Variable (optimisé par CV) | Parcimonieux (MARS) |
| Coût computationnel | Élevé | Faible |
| Stabilité | Moyenne | Élevée |
| **Performance dans notre cas** | BA ~88% | **BA ~89%** ⭐ |

**Dans notre cas** : FDA a mieux marché car :
- Le problème est **relativement linéairement séparable** (LDA donne déjà 84.7% BA)
- FDA/MARS a capturé les **relations non-linéaires essentielles** avec parcimonie
- **20 variables FDA** vs **plus de variables RFE** → moins d'overfitting

---

## Résultats et Performance

### Top 3 Modèles (Test Set)

| Modèle | Balanced Accuracy | Sensitivity | Specificity | AUC | Interprétabilité |
|--------|-------------------|-------------|-------------|-----|------------------|
| **1. FDA (RFE)** | 91.24% | 85.29% | 97.18% | 94.82% | Moyenne (FDA = boîte grise) |
| **2. Lasso (FDA)** | **89.06%** | 82.35% | **95.77%** | 94.86% | **Excellente ⭐** |
| **3. GBM (RFE)** | 88.36% | 82.35% | 94.37% | 92.63% | Faible (boîte noire) |

### Pourquoi choisir Lasso (FDA) plutôt que FDA (RFE) ?

**FDA (RFE)** :
- ✅ Meilleure performance (91.24% BA)
- ❌ **Moins interprétable** : FDA utilise projection discriminante + splines (non trivial à expliquer)
- ❌ **Nombre de variables** : Utilise les variables RFE (peut être plus nombreuses)

**Lasso (FDA)** :
- ✅ **Maximum d'interprétabilité** : Régression logistique = équation linéaire simple
- ✅ **Coefficients explicites** : Chaque variable a un poids (log-odds)
- ✅ **Sélection L1** : 8/20 variables gardées (très parcimonieux)
- ✅ **Spécificité excellente** : 95.77% (évite faux positifs)
- ⚠️ Performance légèrement inférieure (89% vs 91%) mais **acceptable en médecine**

**Compromis accepté** : -2.18% de BA en échange d'**interprétabilité maximale** → **essentiel pour adoption clinique**.

### Distribution des Performances

**Baseline (toutes variables)** :
- Random Forest : 86.83% BA
- LDA : 84.71% BA
- Logistic Regression (GLM) : 79.72% BA

**Avec sélection FDA** :
- Lasso : **89.06%** (+9.34% vs GLM)
- Elastic Net : 87.59%
- RDA : 87.72%

**Avec sélection RFE** :
- GBM : 88.36%
- SVM RBF : 83.95%
- Ridge : 84.59%

**Observation** : Modèles **linéaires régularisés** (Lasso, Elastic Net) bénéficient **énormément** de la sélection FDA (passage de 79% → 89% BA).

---

## Interprétabilité du Meilleur Modèle

### Modèle : Régression Logistique Pénalisée L1 (Lasso FDA)

**Note terminologique** : En classification, "Lasso" = **Régression Logistique avec pénalité L1**, pas régression linéaire.

### Variables Sélectionnées : 8/20

| Rang | Variable | Coefficient (log-odds) | Odds Ratio | Interprétation |
|------|----------|------------------------|------------|----------------|
| 1 | **hair.growth.Y.N.** | +1.30 | 3.67 | Hirsutisme (pilosité excessive) multiplie le risque PCOS par **3.7x** |
| 2 | **Skin.darkening.Y.N.** | +1.10 | 3.00 | Acanthosis nigricans (peau foncée) → risque **×3.0** |
| 3 | **Weight.gain.Y.N.** | +0.65 | 1.92 | Prise de poids → risque **×1.9** |
| 4 | **Fast.food.Y.N.** | +0.50 | 1.65 | Alimentation fast food → risque **×1.65** |
| 5 | **Cycle.R.I.** | +0.50 | 1.65 | Cycles irréguliers → risque **×1.65** |
| 6 | **Follicle.No...R.** | +0.45 | 1.57 | Nombre de follicules ovaire droit → risque **×1.57** (par unité) |
| 7 | **Pimples.Y.N.** | +0.40 | 1.49 | Acné → risque **×1.49** |
| 8 | **Follicle_Asymmetry** | +0.05 | 1.05 | Asymétrie folliculaire (faible impact) |

### Variables Éliminées : 12/20 (coefficient = 0)

La pénalité L1 a **automatiquement éliminé** les variables non discriminantes :
- Variables hormonales redondantes (AMH, FSH, LH si corrélées avec follicles)
- Variables peu discriminantes (âge, taille, etc.)
- Variables avec multicolinéarité (BMI si Weight.gain suffit)

### Équation de Prédiction

**Forme mathématique** :
```
log(P(PCOS) / P(non-PCOS)) = Intercept + Σ(coef_i × variable_i)

Z = Intercept + 1.30×hair.growth + 1.10×skin.darkening + 0.65×weight.gain + ...

P(PCOS) = 1 / (1 + exp(-Z))

Classification : Si P(PCOS) > 0.5 → PCOS, sinon → Non-PCOS
```

**Exemple concret** :
```
Patiente avec :
- hair.growth = Yes (1)
- skin.darkening = Yes (1)
- weight.gain = No (0)
- fast.food = Yes (1)
- cycle.R.I. = 4 (irrégulier)
- follicle_R = 15
- pimples = No (0)
- asymmetry = 0.1

Z = Intercept + 1.30×1 + 1.10×1 + 0.65×0 + 0.50×1 + 0.50×4 + 0.45×15 + 0.40×0 + 0.05×0.1
Z = Intercept + 1.30 + 1.10 + 0.50 + 2.00 + 6.75 = Intercept + 11.65

Si Intercept = -8.0 (exemple) :
Z = 3.65
P(PCOS) = 1 / (1 + exp(-3.65)) = 97.5% → Classification : PCOS ✓
```

### Avantages pour le Contexte Médical

✅ **INTERPRÉTABILITÉ**
- Chaque coefficient = effet quantifiable d'une variable
- Médecin peut dire : "Votre hirsutisme augmente le risque de 3.7x"

✅ **SÉLECTION AUTOMATIQUE**
- Pénalité L1 élimine variables inutiles (coef = 0)
- Modèle parcimonieux (8 variables) → facile à implémenter

✅ **RÉGULARISATION**
- Évite overfitting en pénalisant gros coefficients
- Généralise bien sur nouveaux patients

✅ **TRANSPARENCE**
- Équation visible et vérifiable
- Pas de boîte noire (vs Random Forest, GBM)

✅ **SPÉCIFICITÉ ÉLEVÉE (95.77%)**
- Minimise faux positifs (seulement 4.23% de patientes saines diagnostiquées PCOS)
- Réduit anxiété et traitements inutiles

✅ **CALCULATEUR CLINIQUE**
- Équation simple → implémentable en application web/mobile
- Médecin peut calculer score de risque rapidement

### Utilisation Clinique Recommandée

**Workflow médical** :
1. **Questionnaire rapide** (5 questions Y/N + 2 mesures)
   - Hirsutisme ? Peau foncée ? Prise de poids ? Fast food ? Acné ?
   - Cycles menstruels réguliers ? Nombre de follicules (échographie) ?

2. **Calcul du score de risque**
   - Appliquer l'équation → P(PCOS) entre 0-100%

3. **Interprétation graduée**
   - **< 30%** : Risque faible → surveillance
   - **30-70%** : Risque modéré → analyses complémentaires (AMH, LH/FSH)
   - **> 70%** : Risque élevé → diagnostic PCOS probable, traitement

4. **Validation avec tests cliniques**
   - **Ne JAMAIS traiter uniquement sur le score**
   - Utiliser comme outil de dépistage/triage
   - Confirmer avec critères Rotterdam (échographie + hormones)

### Graphique d'Interprétation

Le barplot montre clairement :
- **Rouge** = facteurs de risque (tous les coefficients sont positifs dans notre cas)
- **Longueur de barre** = importance de la variable
- **hair.growth** domine largement (barre la plus longue)

**Cohérence médicale** :
- Les 3 top variables (hirsutisme, peau foncée, prise de poids) sont **symptômes classiques du PCOS**
- Variables binaires dominent → **facile à observer en consultation** (pas besoin d'analyse de sang coûteuse)
- Nombre de follicules (continu) apparaît aussi → **cohérent avec polykystose ovarienne**

---

## Guide de Réutilisation

### Pour un Nouveau Dataset de Classification Médicale

**Étape 1 : Vérifier les Pré-requis**
```r
# Conditions pour réutiliser cette méthode :
# ✓ Classification binaire (2 classes)
# ✓ Déséquilibre modéré (ratio 1:2 à 1:10)
# ✓ ~30-100 variables
# ✓ ~300-1000 observations
# ✓ Besoin d'interprétabilité (médecine, finance, assurance)
```

**Étape 2 : Preprocessing**
```r
# 1. Nettoyage
- Supprimer colonnes inutiles (IDs, doublons)
- Traiter outliers médicalement (expertise métier)
- Convertir facteurs → numériques si besoin (pour RFE/FDA)

# 2. Split stratifié
set.seed(2025)
trainIndex <- createDataPartition(y, p = 0.8, list = FALSE)
train <- data[trainIndex, ]
test <- data[-trainIndex, ]

# 3. Configuration CV
cv_control <- trainControl(
  method = "cv",
  number = 5,  # ou 10 si dataset > 1000
  savePredictions = "final",
  classProbs = TRUE,
  summaryFunction = custom_BA_function  # Balanced Accuracy
)
```

**Étape 3 : Baseline Models**
```r
# Tester d'abord sans sélection pour référence
models_baseline <- list(
  "Logistic" = train(y ~ ., data = train, method = "glm", trControl = cv_control),
  "RF" = train(y ~ ., data = train, method = "rf", trControl = cv_control),
  "LDA" = train(y ~ ., data = train, method = "lda", trControl = cv_control)
)

# Si LDA > 80% BA → problème linéairement séparable → FDA sera efficace
# Si RF >> LDA → problème non-linéaire → RFE sera meilleur
```

**Étape 4 : Sélection de Variables**
```r
# Option A : RFE (si problème non-linéaire complexe)
rfe_results <- rfe(x_train, y_train, sizes = c(5,10,15,20,30,50),
                   rfeControl = rfeControl(functions = rfFuncs, method = "cv", number = 5))
selected_vars_rfe <- rfe_results$optVariables

# Option B : FDA (si problème linéaire ou parcimonieux)
fda_model <- fda(y ~ ., data = train, method = mars, degree = 1)
selected_vars_fda <- extract_vars_from_mars(fda_model)

# Comparer les deux : quelle méthode donne le meilleur subset ?
```

**Étape 5 : Réentraînement**
```r
# Avec variables sélectionnées, tester modèles interprétables
models_selected <- list(
  "Lasso_FDA" = train(y ~ ., data = train[, c(selected_vars_fda, "y")],
                      method = "glmnet", tuneGrid = expand.grid(alpha=1, lambda=10^seq(-3,2,30))),
  "ElasticNet_FDA" = train(..., method = "glmnet", tuneLength = 20),
  "RDA_FDA" = train(..., method = "rda", tuneGrid = expand.grid(gamma=c(0.5,1), lambda=c(0.4,0.8,1)))
)
```

**Étape 6 : Évaluation et Sélection**
```r
# Comparer sur test set
results_test <- lapply(models_selected, function(m) test_metrics(m, test))
best_model <- models_selected[["Lasso_FDA"]]  # ou le meilleur selon BA

# Vérifier :
# - Balanced Accuracy > 80% (minimum acceptable)
# - Specificity > 90% (éviter faux positifs en médecine)
# - AUC > 0.85 (bonne discrimination)
# - Interprétabilité (coefficients explicites)
```

**Étape 7 : Interprétation**
```r
# Extraire coefficients
coefs <- coef(best_model$finalModel, s = best_model$bestTune$lambda)
coefs_df <- as.data.frame(as.matrix(coefs))
coefs_df <- coefs_df[coefs_df[,1] != 0, ]  # Variables sélectionnées

# Calculer Odds Ratios
coefs_df$OddsRatio <- exp(coefs_df[,1])

# Visualiser
ggplot(coefs_df, aes(x = coef, y = reorder(variable, coef))) +
  geom_col(aes(fill = coef > 0)) +
  labs(title = "Feature Importance (Log-Odds)")

# Rédiger rapport médical avec TOP 10 variables + OR
```

### Checklist de Validation

Avant de présenter le modèle :

- [ ] **Performance acceptable** : BA > 80%, Specificity > 90%, AUC > 0.85
- [ ] **Pas d'overfitting** : Test BA proche de CV BA (écart < 5%)
- [ ] **Cohérence médicale** : Variables sélectionnées font sens (expertise métier)
- [ ] **Interprétabilité** : Coefficients/OR calculés et visualisés
- [ ] **Équation documentée** : Formule mathématique + exemple de calcul
- [ ] **Validation externe** : Si possible, tester sur dataset différent (autre hôpital)
- [ ] **Limites énoncées** : Rappeler que c'est un outil d'aide, pas de remplacement du diagnostic clinique

### Adaptation à d'Autres Contextes

**Finance** (crédit scoring, fraude) :
- Même pipeline, remplacer BA par F1-score ou Precision-Recall AUC
- Sélection de variables cruciale (RGPD, explicabilité)
- Lasso/Elastic Net excellent pour scoring règlementaire

**Assurance** (risque sinistre) :
- Idem, métrique = precision (éviter faux positifs coûteux)
- Interprétabilité obligatoire (justifier tarifs auprès de l'assuré)

**Marketing** (churn prediction) :
- Métrique = Recall (détecter tous les clients à risque)
- Random Forest peut être préféré (performance > interprétabilité)

**Justice** (récidive) :
- Interprétabilité **critique** (fairness, biais)
- Éviter boîtes noires, privilégier Logistic/LDA

---

## Conclusion

### Résumé de la Méthodologie

**Pipeline optimal pour classification médicale interprétable** :
1. ✅ Preprocessing soigneux (expertise métier pour outliers)
2. ✅ Stratified train/test split (80/20)
3. ✅ Baseline models (identifier linéarité du problème)
4. ✅ Sélection FDA (parcimonieux, rapide, performant si linéaire)
5. ✅ Régression Logistique L1 (maximum d'interprétabilité)
6. ✅ Évaluation Balanced Accuracy (gestion déséquilibre)
7. ✅ Interprétation Odds Ratios (communication médicale)

### Résultats PCOS

**Modèle recommandé** : Régression Logistique Pénalisée L1 (FDA)
- **Performance** : 89.06% BA, 82.35% Sensitivity, 95.77% Specificity, 94.86% AUC
- **Variables** : 8/20 sélectionnées (hirsutisme, peau foncée, poids, fast food, cycles, follicles, acné)
- **Interprétabilité** : Coefficients explicites, OR calculables, équation simple
- **Utilisation** : Score de risque 0-100%, outil de triage avant analyses coûteuses

### Leçons Apprises

1. **Sélection de variables > toutes variables** (89% vs 86% BA)
2. **FDA > RFE** pour problèmes linéairement séparables (89% vs 88% BA)
3. **Interprétabilité = priorité** en médecine (accepter -2% BA pour transparence)
4. **Variables binaires cliniques** souvent plus discriminantes que variables continues (faciles à observer)
5. **Pénalité L1** excellente pour parcimonie automatique (8/20 variables)

### Perspectives

**Améliorations possibles** :
- **Validation externe** : tester sur dataset d'un autre hôpital
- **Calibration** : ajuster probabilités prédites (isotonic regression)
- **Feature engineering** : interactions (ex: BMI × AMH), transformations non-linéaires
- **Ensemble** : moyenner Lasso + RDA + Elastic Net pour robustesse
- **Interprétabilité avancée** : SHAP values, LIME pour explication individuelle

**Déploiement clinique** :
- Application web : formulaire → score de risque instantané
- Intégration EMR (Electronic Medical Records)
- Dashboard médecin : visualisation contribution de chaque variable par patient
- A/B testing : comparer avec diagnostic clinique standard

---

**Auteur** : Projet SY19-A25
**Date** : Décembre 2024
**Fichiers associés** :
- `modelisation_PCOS.Rmd` : Pipeline complet R
- `CLAUDE.md` : Documentation projet
- `rapport.tex` : Rapport LaTeX final

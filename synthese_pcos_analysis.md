
# Interprétation et Recommandations - Analyse PCOS

## Synthèse de l'Analyse Exploratoire

### Qualité des Données

Le dataset PCOS se révèle de **très bonne qualité** après nettoyage :
- Seulement 3 valeurs manquantes (0.5%) et 10 outliers aberrants (1.9%) supprimés
- Aucun doublon détecté
- 538 observations finales avec 40 variables de base + 10 variables dérivées
- Distribution des classes : 67% non-PCOS, 33% PCOS (déséquilibre modéré, gérable sans upsampling)

### Caractéristiques du Dataset

**1. Séparabilité des classes**

L'analyse FDA montre une **séparation claire** des deux classes sur l'axe discriminant LD1, même si un chevauchement existe. Cela indique que :
- Les méthodes d'analyse discriminante (LDA, FDA, RDA) sont **prometteuses**
- Une frontière linéaire capture déjà une partie importante de la structure
- Des approches non-linéaires pourraient améliorer la séparation dans les zones de chevauchement

**2. Variables prédictives dominantes**

Trois groupes de variables se dégagent clairement :

**Marqueurs reproductifs** (corrélation 0.50-0.60) :
- Nombre de follicules ovariens (L/R) : indicateur direct du syndrome
- AMH (Anti-Müllerian Hormone) : marqueur hormonal clé du PCOS
- Ces variables capturent l'essence physiologique du syndrome

**Marqueurs métaboliques** (corrélation 0.30-0.40) :
- Poids, IMC, tour de taille : le PCOS est souvent associé au surpoids
- Corrélations modérées mais cliniquement significatives

**Symptômes visibles** (associations qualitatives fortes) :
- Prise de poids, croissance pilaire, obscurcissement cutané
- Acné, perte de cheveux, irrégularités menstruelles
- Ces variables capturent la dimension clinique observée

**3. Absence de multicolinéarité sévère**

Les variables hormonales et métaboliques sont **relativement indépendantes**, à l'exception des corrélations attendues (poids ↔ IMC, follicules L ↔ R).

**4. Distributions asymétriques**

Les variables hormonales (FSH, LH, AMH, TSH) présentent des **distributions right-skewed typiques** des mesures biologiques. Les transformations log appliquées :
- Améliorent la normalité des distributions
- Réduisent l'impact des valeurs extrêmes
- Facilitent la modélisation pour les méthodes paramétriques


## Recommandations pour la Modélisation

### Direction Prioritaire : Méthodes d'Analyse Discriminante

**Pourquoi ?**
1. **Séparation linéaire confirmée** : Le plot FDA montre que les classes sont discriminables sur un axe linéaire
2. **Interprétabilité médicale** : Les coefficients discriminants peuvent être interprétés en termes cliniques
3. **Robustesse avec classes déséquilibrées** : Les méthodes discriminantes (LDA, QDA, RDA) gèrent naturellement le déséquilibre via les probabilités a priori
4. **Dimensionnalité modérée** : 40-50 variables pour 538 observations (ratio p/n acceptable pour ces méthodes)

**Approche recommandée : RDA (Regularized Discriminant Analysis)**

RDA est le choix optimal pour ce dataset car :
- **Compromis LDA/QDA** : Combine frontière linéaire (LDA) et flexibilité locale (QDA) via le paramètre λ
- **Régularisation** : Le paramètre γ stabilise les estimations de covariance, crucial avec 177 cas PCOS
- **Adaptabilité** : S'ajuste automatiquement au degré optimal de complexité via validation croisée
- **Gestion du déséquilibre** : Priors stratifiés intégrés sans nécessiter de resampling


### Stratégie de Validation

**Métriques à privilégier** :
- **Balanced Accuracy** (métrique primaire) : moyenne de sensibilité et spécificité
- **F1-Score** : équilibre précision/rappel pour la classe PCOS
- **Sensibilité (Recall)** : capacité à détecter les cas PCOS (critique en médical)
- **Spécificité** : éviter les faux positifs (anxiété inutile)
- **ROC-AUC** : performance globale de discrimination

### Variables à Utiliser

**Core set (obligatoire)** :
- Marqueurs folliculaires : `Follicle_Total`, `Follicle.No...L.`, `Follicle.No...R.`
- Marqueurs hormonaux transformés : `log_AMH`, `log_FSH`, `log_LH`, `FSH.LH`
- Marqueurs métaboliques : `BMI`, `Waist.Hip.Ratio`
- Symptômes cliniques : `Weight.gain.Y.N.`, `Hair.growth.Y.N.`, `Skin.darkening.Y.N.`

**Extended set (avec feature engineering)** :
- Interactions : `BMI_AMH_interaction`, `Follicle_AMH_interaction`
- Seuils cliniques : `AMH_High`, `BMI_Category`

**Variables secondaires** :
- Cycle menstruel : `Cycle.length.days.`, `Cycle.R.I.`
- Autres symptômes : `Pimples.Y.N.`, `Hair.loss.Y.N.`

### Pipeline de Modélisation Recommandé

**Phase 1 : Baseline**
1. Logistic Regression simple (toutes variables)
2. Random Forest avec paramètres par défaut + class_weight
3. LDA standard²
→ Objectif : Établir performance de référence (~75-78% balanced accuracy attendue)

**Phase 2 : Optimisation RDA**
1. Grid search sur λ ∈ [0, 1] et γ ∈ [0, 1] (pas de 0.1)
2. Stratified 10-fold CV avec multi-seed
3. Sélection du modèle optimal (meilleure balanced accuracy moyenne)
→ Objectif : Modèle de production (~78-82% balanced accuracy attendue)

**Phase 3 : Validation et Comparaison**
1. Comparer RDA optimal vs Random Forest vs Logistic Ridge
2. Analyser les matrices de confusion (sensibilité vs spécificité)
3. Feature importance (coefficients RDA, importance RF)
→ Objectif : Valider la robustesse et l'interprétabilité

### Risques à Anticiper

**1. Sur-apprentissage potentiel**
- **Symptôme** : Écart important entre accuracy CV train et test
- **Solution** : Privilégier RDA avec γ élevé (plus de régularisation)

**2. Déséquilibre résiduel**
- **Symptôme** : Sensibilité faible (<70%) malgré bonne accuracy globale
- **Solution** : Ajuster seuil de décision (au lieu de 0.5, utiliser seuil optimal via courbe ROC)

**3. Variables non informatives**
- **Symptôme** : Certaines variables (Blood.Group, Pregnant.Y.N.) peuvent ajouter du bruit
- **Solution** : Comparer performance avec/sans ces variables (ablation study)
# Résultats de la Comparaison des Modèles pour la Prédiction de PCOS

## 🏆 Meilleur Modèle: GBM (Gradient Boosting Machine)

| Métrique | Valeur |
|----------|--------|
| **Balanced Accuracy** | 88.36% |
| **Sensitivity** | 82.35% |
| **Specificity** | 94.37% |
| **AUC** | 0.9424 |
| **F1-Score** | 0.8485 |
| **Accuracy** | 90.48% |

---

## 📊 Tableau Complet des Résultats (10 Modèles)

| Rang | Modèle | Balanced Accuracy | Sensitivity | Specificity | AUC | F1-Score | Accuracy |
|:----:|--------|:-----------------:|:-----------:|:-----------:|:---:|:--------:|:--------:|
| 🥇 1 | **GBM** | **88.36%** | 82.35% | 94.37% | 0.9424 | 0.8485 | 90.48% |
| 🥈 2 | Lasso Logistic | 87.59% | 79.41% | 95.77% | 0.9495 | 0.8438 | 90.48% |
| 🥉 3 | LDA | 85.42% | 76.47% | 94.37% | 0.9416 | 0.8125 | 88.57% |
| 4 | Elastic Net | 85.36% | 73.53% | 97.18% | 0.9511 | 0.8197 | 89.52% |
| 5 | Random Forest | 84.65% | 73.53% | 95.77% | 0.9577 | 0.8065 | 88.57% |
| 6 | Ridge Logistic | 84.59% | 70.59% | 98.59% | 0.9457 | 0.8136 | 89.52% |
| 7 | SVM RBF | 83.95% | 73.53% | 94.37% | 0.9254 | 0.7937 | 87.62% |
| 8 | SVM Linear | 83.12% | 67.65% | 98.59% | 0.9134 | 0.7931 | 88.57% |
| 9 | Logistic Regression | 80.43% | 73.53% | 87.32% | 0.9089 | 0.7353 | 82.86% |
| 10 | KNN | 78.83% | 64.71% | 92.96% | 0.8606 | 0.7213 | 83.81% |

---

## 🔬 Variables les Plus Importantes (GBM)

| Rang | Variable | Importance |
|:----:|----------|:----------:|
| 1 | `Follicle_Total` (nombre total de follicules) | 100.0% |
| 2 | `Follicle.No...R.` (follicules côté droit) | 34.1% |
| 3 | `hair.growth.Y.N.` (croissance de poils) | 25.1% |
| 4 | `Skin.darkening..Y.N.` (obscurcissement cutané) | 17.4% |
| 5 | `Weight.gain.Y.N.` (prise de poids) | 12.3% |
| 6 | `BMI_AMH_interaction` | 12.2% |
| 7 | `Fast.food..Y.N.` (consommation fast-food) | 7.9% |
| 8 | `Follicle_Asymmetry` (asymétrie folliculaire) | 7.2% |
| 9 | `Follicle_AMH_interaction` | 7.2% |
| 10 | `FSH.LH` (ratio FSH/LH) | 6.7% |

---

## 📈 Interprétation des Métriques

- **Balanced Accuracy**: Moyenne de sensibilité et spécificité (métrique principale utilisée)
- **Sensitivity**: % des cas PCOS correctement identifiés (vrais positifs / total positifs)
- **Specificity**: % des cas non-PCOS correctement identifiés (vrais négatifs / total négatifs)
- **AUC**: Aire sous la courbe ROC (capacité de discrimination globale)
- **F1-Score**: Moyenne harmonique de précision et recall
- **Accuracy**: % de prédictions correctes (toutes classes confondues)

---

## 💻 Exécution du Script

```r
# Pour reproduire les résultats:
Rscript best_model_pcos.R

# Fichiers générés:
# - resultats_comparaison_modeles.csv : tableau des performances
# - meilleur_modele_pcos.rds : modèle GBM sauvegardé
```

---

## 📁 Dataset Utilisé

- **Fichier**: `data/data without infertility _final.csv`
- **Observations**: 528 (après nettoyage)
- **Variables**: 50 (après feature engineering)
- **Split**: 80% train / 20% test
- **Validation**: 5-fold cross-validation stratifiée

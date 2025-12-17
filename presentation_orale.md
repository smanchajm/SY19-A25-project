## Choix des Métriques (30 sec)

Avant de parler de modélisation, un point important : le choix des métriques. Avec un déséquilibre 67-33% entre les classes, l'accuracy classique est trompeuse - on pourrait avoir 67% juste en prédisant toujours "pas de PCOS".

Du coup, on a choisi la balanced accuracy comme métrique principale. C'est la moyenne entre sensibilité et spécificité, donc ça traite les deux classes de façon équitable.

Et dans le contexte médical, la spécificité est critique : un faux positif, c'est un traitement inutile et du stress pour la patiente. Donc on voulait absolument minimiser ça.

## Stratégie de Modélisation (45 sec)

On a adopté une approche en trois phases pour gérer la dimensionnalité.

Phase 1 : on a testé plusieurs modèles baseline sur les 50 variables - LDA, RDA, régression logistique L1 et L2, SVM, Random Forest.

Phase 2 : on a fait une première sélection avec le LDA scaling qui nous a ramené à 20 variables.

Phase 3 : on a appliqué un Lasso sur ces 20 variables, et là c'est intéressant, le Lasso nous a donné seulement 8 variables avec des coefficients non-nuls.


## Résultats (45 sec)

Le modèle final - régression logistique Lasso sur les 20 variables LDA - donne 89.1% de balanced accuracy. La spécificité est très élevée, 95.8%, ce qui est crucial pour éviter les faux positifs et les traitements inutiles.

Ce qui est cool, c'est que les 8 variables sélectionnées par le Lasso sont cohérentes avec les critères diagnostiques de Rotterdam : on retrouve l'oligoanovulation avec les cycles irréguliers, l'hyperandrogénie avec l'hirsutisme et l'acné, et la morphologie polykystique avec les follicules. Donc le modèle capture vraiment les manifestations cliniques clés.

Les coefficients nous disent que l'hirsutisme est le prédicteur le plus fort avec un coefficient de 1.5, ce qui multiplie le risque PCOS par environ 4.5. Ensuite on a le skin darkening, la prise de poids, la malbouffe, les irrégularités du cycle.

## Conclusion (15 sec)

Voilà, donc en résumé : on a un modèle parcimonieux avec seulement 8 variables facilement mesurables, une très bonne performance, et surtout un modèle interprétable qui a du sens cliniquement. Ça facilite son adoption en pratique médicale.
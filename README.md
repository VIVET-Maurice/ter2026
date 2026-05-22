# Projet TER : Implémentation de Couche Réseau de Neurones en SystemVerilog

Ce dépôt contient les travaux réalisés autour de la conception matérielle d'une couche linéaire (réseau de neurones) en SystemVerilog, en intégrant les poids directement dans la logique. Le dépôt étudie en particulier différentes précisions de quantification (intéger 4, 8 et 16 bits).

Le projet est divisé en deux versions majeures correspondantes à deux étapes du développement :

##  Structure du dépôt

### 1. `ter_v14.1_full_8bits_poids_intégré_test_all_bits/`
Il s'agit d'une version de test globale.
- **`config.sv`** : Fichier de configuration paramétrique.
- **`couche_lin_s_full_poids_integre.sv`** : Le module SystemVerilog principal décrivant l'architecture matérielle de la couche linéaire où les poids ont été intégrés.
- **`tb_couche_lin_s_full_test_n_entree.sv`** : Le testbench (banc de test) permettant de vérifier le bon fonctionnement et comportement de la couche.
- **`Makefile`** : Script permettant d'automatiser la compilation et la simulation du design.
- **`process_data.py`** : Script Python utilisé pour préparer les données d'entrée du testbench ou traiter les sorties de la simulation.
- **`data/`** : Annuaire des données de résultats triés selon la quantification (`results_int4`, `results_int8`, `results_int16`).

### 2. `ter_v17_full_8 bits_opti_better/`
Il s'agit de la version la plus récente et optimisée, basée sur du 8 bits.
Elle contient une structure similaire à la v14.1 :
- **Absence de `config.sv`** (les paramètres sont probablement intégrés ou gérés différemment).
- **Mêmes déclinaisons logicielles** (Tests bench, Source module, Makefile, Script Python de process).
- **`transcript`** : Fichier de log généré par le simulateur matériel (ex: ModelSim / QuestaSim) qui trace la dernière exécution.

## 🚀 Comment prendre en main le projet ?

1. **Simulation matérielle** : 
   Chaque dossier possède un `Makefile`. Si vous disposez des outils de simulation compatibles installés (ex: ModelSim), placez-vous dans le dossier de la version souhaitée et utilisez la commande :
   ```bash
   make

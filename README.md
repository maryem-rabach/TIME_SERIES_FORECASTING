# Prévision de séries temporelles — ANN,LSTM, RNN & modèles classiques

Comparaison de différentes approches de prévision sur une série temporelle
(`serie154R.csv`) : réseaux de neurones récurrents (LSTM, SimpleRNN) en Python,
et modèles statistiques classiques (ETS, Prophet, NNETAR) en R.

## Contenu du projet

### Modèles Python (réseaux de neurones)
- `LSTM_MULTISTEP.py` / `RNN_MULTISTEP.py` — prédiction itérative (multistep)
- `LSTM_MULTIOUTPUT.py` / `RNN_MULTIOUTPUT.py` — prédiction multi-output (5 pas d'un coup)
- `ANN_MULTIOUTPUT.py` — réseau dense multi-output
-- `ANN_MULTISTEP.py` — réseau dense multi-step
### Modèles R (méthodes classiques)
- `Ets.R` — lissage exponentiel
- `Prophet.R` — modèle Prophet
- `Nnetar.R` — réseau de neurones autorégressif
- `Optimisation_croisee.R` — validation croisée

## Méthodologie
- Normalisation Min-Max calculée sur le train uniquement
- Fenêtrage glissant (T = 5)
- Évaluation sur les 5 dernières observations (MAPE, RMSE)

## Installation

```bash
# Créer et activer l'environnement
conda create --name time-series python=3.11
conda activate time-series

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

```bash
python lstm_multistep.py
```

## Résultats
Les graphiques générés (courbes de perte, prévisions) sont sauvegardés en `.png`.

## Auteur
Maryem RABACH

# Prévision de séries temporelles — ANN,LSTM, RNN & modèles classiques

Comparaison de différentes approches de prévision sur une série temporelle
(`serie154R.csv`) : réseaux de neurones récurrents (LSTM, SimpleRNN) en Python,
et modèles statistiques classiques (ETS, Prophet, NNETAR) en R.

## Contenu du projet

### Modèles Python (réseaux de neurones)
- `lstm_multistep.py` / `rnn_multistep.py` — prédiction itérative (multistep)
- `lstm_multioutput.py` / `rnn_multioutput.py` — prédiction multi-output (5 pas d'un coup)
- `ann_multioutput.py` — réseau dense multi-output
-- `ann_multistep.py` — réseau dense multi-step
### Modèles R (méthodes classiques)
- `ets.R` — lissage exponentiel
- `prophet.R` — modèle Prophet
- `nnetar.R` — réseau de neurones autorégressif
- `optimisation_croisee.R` — validation croisée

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

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model
from sklearn.metrics import mean_absolute_percentage_error

# ─── Reproductibilité ─────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 : Chargement des données
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('serie154R.csv')
df = df.sort_values('t').reset_index(drop=True)

print("=" * 50)
print("DONNÉES")
print("=" * 50)
print(df.to_string(index=False))
print(f"\nTotal observations : {len(df)}")
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 : Séparation Train / Test
# ══════════════════════════════════════════════════════════════════════════════
Ntest  = 5
Ntrain = len(df) - Ntest   # = 40

print(f"\nTrain : t=1  à t={Ntrain}  ({Ntrain} observations)")
print(f"Test  : t={Ntrain+1} à t={len(df)}   ({Ntest}  observations)")
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 : Normalisation Min-Max
# ══════════════════════════════════════════════════════════════════════════════
y_min = df['y'].iloc[:Ntrain].min()
y_max = df['y'].iloc[:Ntrain].max()

def normalize(v):
    return (v - y_min) / (y_max - y_min)

def denormalize(v):
    return v * (y_max - y_min) + y_min

series_norm = normalize(df['y'].to_numpy())
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 : Fenêtrage T = 1  (identique au code 1-step)
# ══════════════════════════════════════════════════════════════════════════════
T = 5

# ✅ Fenêtre glissante de taille T
X_all, Y_all = [], []
for i in range(len(series_norm) - T):
    X_all.append(series_norm[i:i+T])  # T valeurs
    Y_all.append(series_norm[i+T])     # valeur suivante

X_all = np.array(X_all)  # shape: (n, T) = (n, 10)
Y_all = np.array(Y_all)  # shape: (n,)

Ntrain = int(len(X_all) * 0.8)  # ou ta valeur de Ntrain

Xtrain, Ytrain = X_all[:Ntrain], Y_all[:Ntrain]
Xtest,  Ytest  = X_all[Ntrain:], Y_all[Ntrain:]

print(f"\nFenêtrage T={T} :")
print(f"  Xtrain : {Xtrain.shape} | Ytrain : {Ytrain.shape}")
print(f"  Xtest  : {Xtest.shape}  | Ytest  : {Ytest.shape}")
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : Architecture ANN 1-step  (identique au code 1-step)
# ══════════════════════════════════════════════════════════════════════════════
# Le modèle reste un modèle 1-step classique avec Dense(1) en sortie.
# C'est la boucle multistep (étape 7) qui fait la différence.

i = Input(shape=(T,))
x = Dense(16, activation='relu')(i)
x = Dense(1)(x)                      # ← toujours 1 seule sortie

model = Model(i, x)
model.compile(loss='mse', optimizer='adam')

print("\n" + "=" * 50)
print("ARCHITECTURE ANN")
print("=" * 50)
model.summary()
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 : Entraînement
# ══════════════════════════════════════════════════════════════════════════════
print("\nEntraînement en cours...")
history = model.fit(
    Xtrain, Ytrain,
    epochs=500,
    validation_data=(Xtest, Ytest),
    verbose=0
)

print(f"Loss finale train      : {history.history['loss'][-1]:.6f}")
print(f"Loss finale validation : {history.history['val_loss'][-1]:.6f}")
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 7 : Courbe de perte
# ══════════════════════════════════════════════════════════════════════════════
plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'],     label='Train Loss', color='steelblue')
plt.plot(history.history['val_loss'], label='Val Loss',   color='tomato')
plt.title("Évolution de la MSE pendant l'entraînement")
plt.xlabel('Époque')
plt.ylabel('MSE (normalisé)')
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 8 : Prédiction 1-step sur le train
# ═════════════════════════════════════════════════════════════════════════════
Ptrain = denormalize(model.predict(Xtrain).flatten())
y_true_train = denormalize(Ytrain)
t_train_pred = df['t'].iloc[T:Ntrain+T].values  # ✅ commence à T pas à 1
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 9 : Prédiction MULTISTEP ITÉRATIF sur le test
# ══════════════════════════════════════════════════════════════════════════════
multistep_predictions = []

# Première fenêtre = dernières T valeurs connues du train
last_x = Xtest[0].copy()    # shape : (T,) = (10,)  ✅

print("\n" + "=" * 50)
print("PRÉDICTION MULTISTEP ITÉRATIF")
print("=" * 50)

while len(multistep_predictions) < Ntest:

    # 1. Prédire la prochaine valeur
    p = model.predict(last_x.reshape(1, T), verbose=0)[0][0]  # ✅ shape (1, T)

    # 2. Stocker la prédiction
    multistep_predictions.append(p)

    step = len(multistep_predictions)
    print(f"  Étape {step} : dernière entrée={denormalize(last_x[-1]):.2f}"  # ✅ last_x[-1]
          f"  →  ŷ(t={Ntrain+T+step})={denormalize(p):.2f}")  # ✅ +T

    # 3. Décaler la fenêtre et ajouter la prédiction
    last_x = np.roll(last_x, -1)
    last_x[-1] = p  # ✅

# Dénormalisation
multistep_predictions = np.array(multistep_predictions)
Ptest_multistep = denormalize(multistep_predictions)

# ✅ Indices corrects (après T)
y_true_test = df['y'].iloc[Ntrain+T : Ntrain+T+Ntest].values
t_test      = df['t'].iloc[Ntrain+T : Ntrain+T+Ntest].values
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 10 : Visualisation
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 10))

# ── Vue complète ──────────────────────────────────────────────────────────────
ax1 = axes[0]
ax1.plot(df['t'], df['y'], 'o-', color='steelblue',
         label='Valeurs réelles', markersize=5, linewidth=1.5)
ax1.plot(t_train_pred, Ptrain, 's--', color='orange',
         label='Prédiction 1-step (train)', markersize=4, linewidth=1.5)
ax1.plot(t_test, Ptest_multistep, 'D-', color='red',
         label='Prédiction multistep itératif (test)', markersize=8, linewidth=2.5)
ax1.axvline(x=Ntrain + 0.5, color='gray', linestyle=':', linewidth=1.5,
            label='Limite train / test')
ax1.set_title('ANN – Multistep itératif (logique du prof)', fontsize=13)
ax1.set_xlabel('Année (t)')
ax1.set_ylabel('y')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Zoom test ─────────────────────────────────────────────────────────────────
ax2 = axes[1]
ax2.plot(t_test, y_true_test, 'o-', color='steelblue',
         label='Valeurs réelles', markersize=9, linewidth=2)
ax2.plot(t_test, Ptest_multistep, 'D--', color='red',
         label='Prédiction multistep itératif', markersize=9, linewidth=2.5)

for t_val, real, pred in zip(t_test, y_true_test, Ptest_multistep):
    ax2.annotate(f'{real:.2f}', (t_val, real),
                 textcoords='offset points', xytext=(0, 10),
                 ha='center', color='steelblue', fontsize=10, fontweight='bold')
    ax2.annotate(f'{pred:.2f}', (t_val, pred),
                 textcoords='offset points', xytext=(0, -16),
                 ha='center', color='red', fontsize=10)

ax2.set_title('Zoom – Test : prédiction itérative pas à pas', fontsize=13)
ax2.set_xlabel('Année (t)')
ax2.set_ylabel('y')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ann_multistep_iteratif.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 11 : Métriques et tableau de résultats
# ══════════════════════════════════════════════════════════════════════════════
mape_test = mean_absolute_percentage_error(y_true_test, Ptest_multistep) * 100
rmse_test = np.sqrt(np.mean((y_true_test - Ptest_multistep) ** 2))
mape_train = mean_absolute_percentage_error(y_true_train, Ptrain) * 100

print("MÉTRIQUES – PÉRIODE DE TEST")
print("=" * 50)
print(f"  MAPE Train : {mape_train:.2f} %")
print(f"  MAPE : {mape_test:.2f} %")
print(f"  RMSE : {rmse_test:.4f}")

print("\n" + "=" * 50)
print("RÉSULTATS DÉTAILLÉS – PÉRIODE DE TEST")
print("=" * 50)

# Construire le tableau montrant quelle entrée a été utilisée à chaque étape
entrees = [df['y'].iloc[Ntrain-1]] + list(Ptest_multistep[:-1])  # y(40), ŷ(41)...ŷ(44)

results = pd.DataFrame({
    'Entrée utilisée' : np.round(entrees,          2),
    't prédit'        : t_test,
    'y_réel'          : np.round(y_true_test,       2),
    'ŷ_prédit'        : np.round(Ptest_multistep,   2),
    'erreur_abs'      : np.round(np.abs(y_true_test - Ptest_multistep), 2),
    'erreur_%'        : np.round(np.abs(y_true_test - Ptest_multistep)
                                 / y_true_test * 100, 2)
})
print(results.to_string(index=False))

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
# ÉTAPE 2 : Paramètres principaux
# ══════════════════════════════════════════════════════════════════════════════
Tx    = 10      # taille de la fenêtre d'entrée (lags)
Ntest = 5       # nombre de pas à prédire (= Ty = taille de la sortie)
Ty    = Ntest   # le modèle prédit Ty valeurs d'un coup

print(f"\nTx (fenêtre entrée) : {Tx}")
print(f"Ty (sorties)        : {Ty}")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 : Normalisation Min-Max (sur train uniquement)
# ══════════════════════════════════════════════════════════════════════════════
Ntrain_raw = len(df) - Ntest   # séparation temporelle brute

y_min = df['y'].iloc[:Ntrain_raw].min()
y_max = df['y'].iloc[:Ntrain_raw].max()

def normalize(v):
    return (v - y_min) / (y_max - y_min)

def denormalize(v):
    return v * (y_max - y_min) + y_min

series_norm = normalize(df['y'].to_numpy())

print(f"\ny_min (train) : {y_min:.4f}")
print(f"y_max (train) : {y_max:.4f}")



# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 : Construction du dataset MULTI-OUTPUT supervisé
#           X[i] = series[i : i+Tx]       → Tx entrées
#           Y[i] = series[i+Tx : i+Tx+Ty] → Ty sorties
# ══════════════════════════════════════════════════════════════════════════════
X_all, Y_all = [], []

for t in range(len(series_norm) - Tx - Ty + 1):
    x = series_norm[t : t + Tx]
    y = series_norm[t + Tx : t + Tx + Ty]
    X_all.append(x)
    Y_all.append(y)

X_all = np.array(X_all).reshape(-1, Tx)   # shape : (N, Tx)
Y_all = np.array(Y_all).reshape(-1, Ty)   # shape : (N, Ty)
N     = len(X_all)

print(f"\nX.shape {X_all.shape}   Y.shape {Y_all.shape}")

# ── Séparation train / test (le dernier exemple → test) ──────────────────────
Xtrain_m, Ytrain_m = X_all[:-1], Y_all[:-1]
Xtest_m,  Ytest_m  = X_all[-1:], Y_all[-1:]

print(f"\nXtrain_m : {Xtrain_m.shape} | Ytrain_m : {Ytrain_m.shape}")
print(f"Xtest_m  : {Xtest_m.shape}  | Ytest_m  : {Ytest_m.shape}")



# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : Architecture ANN Multi-Output
#           Entrée  : Tx neurones
#           Cachée  : 32 neurones, ReLU
#           Sortie  : Ty neurones (une valeur par pas futur)
# ══════════════════════════════════════════════════════════════════════════════
i = Input(shape=(Tx,))
x = Dense(16, activation='relu')(i)
x = Dense(Ty)(x)           # ← Ty sorties simultanées (pas d'activation)

model = Model(i, x)
model.compile(loss='mse', optimizer='adam')

print("\n" + "=" * 50)
print("ARCHITECTURE ANN MULTI-OUTPUT")
print("=" * 50)
model.summary()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 : Entraînement
# ══════════════════════════════════════════════════════════════════════════════
print("\nEntraînement en cours...")
history = model.fit(
    Xtrain_m, Ytrain_m,
    epochs=500,
    validation_data=(Xtest_m, Ytest_m),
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
plt.title("Évolution de la MSE pendant l'entraînement (Multi-Output)")
plt.xlabel('Époque')
plt.ylabel('MSE (normalisé)')
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve_multioutput.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 8 : Prédiction sur le TRAIN (1-shot multi-output)
# ══════════════════════════════════════════════════════════════════════════════
# Pour chaque exemple train, le modèle prédit Ty pas en une seule passe.
# On récupère uniquement le premier pas prédit pour la visualisation train.
Ptrain_all = denormalize(model.predict(Xtrain_m))     # shape : (N_train, Ty)
Ptrain_1step = Ptrain_all[:, 0]                        # premier pas seulement
y_true_train = denormalize(Ytrain_m[:, 0])

# Indices temporels correspondants
t_train_pred = df['t'].iloc[Tx : Tx + len(Xtrain_m)].values

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 9 : Prédiction MULTI-OUTPUT sur le TEST (un seul appel)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 50)
print("PRÉDICTION MULTI-OUTPUT (TEST)")
print("=" * 50)

# Une seule prédiction → Ty valeurs futures en même temps
pred_norm = model.predict(Xtest_m, verbose=0)    # shape : (1, Ty)
Ptest_multioutput = denormalize(pred_norm.flatten())  # shape : (Ty,)

# Valeurs réelles et indices temporels du test
y_true_test = df['y'].iloc[Ntrain_raw : Ntrain_raw + Ntest].values
t_test       = df['t'].iloc[Ntrain_raw : Ntrain_raw + Ntest].values

for step, (t_val, pred) in enumerate(zip(t_test, Ptest_multioutput), 1):
    print(f"  Pas {step} : ŷ(t={t_val}) = {pred:.4f}")
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 10 : Visualisation
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 10))

# ── Vue complète ──────────────────────────────────────────────────────────────
ax1 = axes[0]
ax1.plot(df['t'], df['y'], 'o-', color='steelblue',
         label='Valeurs réelles', markersize=5, linewidth=1.5)
ax1.plot(t_train_pred, Ptrain_1step, 's--', color='orange',
         label='Prédiction 1er pas (train)', markersize=4, linewidth=1.5)
ax1.plot(t_test, Ptest_multioutput, 'D-', color='red',
         label='Prédiction multi-output (test)', markersize=8, linewidth=2.5)
ax1.axvline(x=Ntrain_raw + 0.5, color='gray', linestyle=':', linewidth=1.5,
            label='Limite train / test')
ax1.set_title('ANN Multi-Output – Prédiction directe (Ty sorties simultanées)', fontsize=13)
ax1.set_xlabel('Année (t)')
ax1.set_ylabel('y')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Zoom test ─────────────────────────────────────────────────────────────────
ax2 = axes[1]
ax2.plot(t_test, y_true_test, 'o-', color='steelblue',
         label='Valeurs réelles', markersize=9, linewidth=2)
ax2.plot(t_test, Ptest_multioutput, 'D--', color='red',
         label='Prédiction multi-output', markersize=9, linewidth=2.5)

for t_val, real, pred in zip(t_test, y_true_test, Ptest_multioutput):
    ax2.annotate(f'{real:.2f}', (t_val, real),
                 textcoords='offset points', xytext=(0, 10),
                 ha='center', color='steelblue', fontsize=10, fontweight='bold')
    ax2.annotate(f'{pred:.2f}', (t_val, pred),
                 textcoords='offset points', xytext=(0, -16),
                 ha='center', color='red', fontsize=10)

ax2.set_title(f'Zoom – Test : prédiction directe des {Ty} pas futurs', fontsize=13)
ax2.set_xlabel('Année (t)')
ax2.set_ylabel('y')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ann_multioutput.png', dpi=150)
plt.show()
# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 11 : Métriques et tableau de résultats
# ══════════════════════════════════════════════════════════════════════════════
mape_test  = mean_absolute_percentage_error(y_true_test, Ptest_multioutput) * 100
rmse_test  = np.sqrt(np.mean((y_true_test - Ptest_multioutput) ** 2))
mape_train = mean_absolute_percentage_error(y_true_train, Ptrain_1step) * 100

print("\n" + "=" * 50)
print("MÉTRIQUES")
print("=" * 50)
print(f"  MAPE Train (1er pas) : {mape_train:.2f} %")
print(f"  MAPE Test            : {mape_test:.2f} %")
print(f"  RMSE Test            : {rmse_test:.4f}")

print("\n" + "=" * 50)
print("RÉSULTATS DÉTAILLÉS – PÉRIODE DE TEST")
print("=" * 50)

results = pd.DataFrame({
    't prédit'   : t_test,
    'y_réel'     : np.round(y_true_test,         2),
    'ŷ_prédit'   : np.round(Ptest_multioutput,   2),
    'erreur_abs' : np.round(np.abs(y_true_test - Ptest_multioutput), 2),
    'erreur_%'   : np.round(np.abs(y_true_test - Ptest_multioutput)
                            / y_true_test * 100, 2)
})
print(results.to_string(index=False))
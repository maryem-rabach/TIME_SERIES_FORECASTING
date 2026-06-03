import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, GlobalMaxPooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import mean_absolute_percentage_error

# ── Reproductibilité ────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 : Chargement des données
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv('serie154R.csv')
df = df.sort_values('t').reset_index(drop=True)

print("=" * 55)
print("DONNÉES")
print("=" * 55)
print(df.to_string(index=False))
print(f"\nTotal observations : {len(df)}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 : Séparation Train / Test
# ══════════════════════════════════════════════════════════════════════════════
Ntest  = 5
Ntrain = len(df) - Ntest

print(f"\nTrain : t=1  à t={Ntrain}  ({Ntrain} observations)")
print(f"Test  : t={Ntrain+1} à t={len(df)}  ({Ntest}  observations)")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 : Normalisation Min-Max (calculée sur le train uniquement)
# ══════════════════════════════════════════════════════════════════════════════
y_min = df['y'].iloc[:Ntrain].min()
y_max = df['y'].iloc[:Ntrain].max()

def normalize(v):
    return (v - y_min) / (y_max - y_min)

def denormalize(v):
    return v * (y_max - y_min) + y_min

series_norm = normalize(df['y'].to_numpy())

print(f"\nNormalisation Min-Max :")
print(f"  y_min (train) = {y_min:.2f}")
print(f"  y_max (train) = {y_max:.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 : Fenêtrage MULTI-OUTPUT
#
#   Différence clé vs itératif :
#   → Y est un vecteur de Ty=5 valeurs (les 5 prochains pas)
#   → Le modèle prédit tout d'un coup avec Dense(Ty)
# ══════════════════════════════════════════════════════════════════════════════
Tx = 5      # taille de la fenêtre d'entrée
Ty = Ntest  # = 5 → nombre de pas à prédire en sortie

X_all, Y_all = [], []
for i in range(len(series_norm) - Tx - Ty + 1):
    X_all.append(series_norm[i    : i+Tx])
    Y_all.append(series_norm[i+Tx : i+Tx+Ty])

X_all = np.array(X_all).reshape(-1, Tx, 1)   # (N, Tx, 1)
Y_all = np.array(Y_all)                        # (N, Ty) = (N, 5)

print(f"\nFenêtrage multi-output Tx={Tx}, Ty={Ty} :")
print(f"  X_all.shape = {X_all.shape}")
print(f"  Y_all.shape = {Y_all.shape}")

# ── Split : dernière fenêtre → test (prédit exactement les 5 derniers pas)
Xtrain_m = X_all[:-1]
Ytrain_m = Y_all[:-1]
Xtest_m  = X_all[-1:]    # shape (1, Tx, 1)
Ytest_m  = Y_all[-1:]    # shape (1, Ty)

print(f"\n  Xtrain_m : {Xtrain_m.shape} | Ytrain_m : {Ytrain_m.shape}")
print(f"  Xtest_m  : {Xtest_m.shape}  | Ytest_m  : {Ytest_m.shape}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : Construction du modèle
#
#   LSTM(24, return_sequences=True)      →  mémoire longue terme
#   return_sequences=True  : renvoie toute la séquence à GlobalMaxPooling
#   GlobalMaxPooling1D     : résume la séquence en un vecteur
#   Dense(Ty)              : prédit Ty=5 pas d'un coup
# ══════════════════════════════════════════════════════════════════════════════
def build_lstm_multioutput():
    i_layer = Input(shape=(Tx, 1))
    x = LSTM(24, return_sequences=True)(i_layer)
    x = GlobalMaxPooling1D()(x)
    x = Dense(Ty)(x)
    model = Model(i_layer, x)
    model.compile(loss='mse', optimizer='adam')
    return model

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 : Entraînement avec ModelCheckpoint
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("ENTRAÎNEMENT — LSTM MULTI-OUTPUT")
print("=" * 55)

model_lstm = build_lstm_multioutput()
model_lstm.summary()

cp_lstm = ModelCheckpoint(
    'best_lstm_multioutput.keras',
    monitor='val_loss',
    save_best_only=True,
    verbose=0
)

history_lstm = model_lstm.fit(
    Xtrain_m, Ytrain_m,
    epochs=300,
    validation_data=(Xtest_m, Ytest_m),
    callbacks=[cp_lstm],
    verbose=0
)
print(f"Loss train      : {history_lstm.history['loss'][-1]:.6f}")
print(f"Loss validation : {history_lstm.history['val_loss'][-1]:.6f}")

# ── Courbe de perte
plt.figure(figsize=(7, 4))
plt.plot(history_lstm.history['loss'],     label='Train Loss', color='steelblue')
plt.plot(history_lstm.history['val_loss'], label='Val Loss',   color='tomato')
plt.title("LSTM Multi-Output — MSE")
plt.xlabel('Époque')
plt.ylabel('MSE (normalisé)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curve_lstm_multioutput.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 7 : Chargement du meilleur modèle + prédictions
# ══════════════════════════════════════════════════════════════════════════════
best_lstm = tf.keras.models.load_model('best_lstm_multioutput.keras')

# ── Prédictions train (1er pas de chaque fenêtre → équivalent 1-step)
Ptrain_lstm_raw = best_lstm.predict(Xtrain_m)      # (N_train, Ty)
Ptrain_lstm  = denormalize(Ptrain_lstm_raw[:, 0])  # 1er pas de chaque fenêtre

y_true_train = denormalize(Ytrain_m[:, 0])
t_train_pred = df['t'].iloc[Tx : Tx + len(Ptrain_lstm)].values

# ── Prédictions test (Ty=5 pas d'un coup)
Ptest_lstm_raw = best_lstm.predict(Xtest_m)        # (1, 5)
Ptest_lstm = denormalize(Ptest_lstm_raw[0])        # shape (5,)

y_true_test = df['y'].iloc[Ntrain : Ntrain + Ntest].values
t_test      = df['t'].iloc[Ntrain : Ntrain + Ntest].values

print(f"\nFormes prédictions test :")
print(f"  LSTM : {Ptest_lstm_raw.shape}")

print("\n" + "=" * 55)
print("PRÉDICTIONS MULTI-OUTPUT — DÉTAIL")
print("=" * 55)
for step in range(Ntest):
    print(f"  t={Ntrain+step+1} | Réel={y_true_test[step]:.2f} "
          f"| LSTM={Ptest_lstm[step]:.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 8 : Visualisation
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 11))

# ── Vue complète
ax1 = axes[0]
ax1.plot(df['t'], df['y'], 'o-', color='steelblue',
         label='Valeurs réelles', markersize=5, linewidth=1.5)
ax1.plot(t_train_pred, Ptrain_lstm, 's--', color='orange',
         label='LSTM 1-step (train)', markersize=3, linewidth=1.2)
ax1.plot(t_test, Ptest_lstm, 'D-', color='red',
         label='LSTM multi-output (test)', markersize=8, linewidth=2.5)
ax1.axvline(x=Ntrain + 0.5, color='gray', linestyle=':', linewidth=1.5,
            label='Limite train / test')
ax1.set_title('LSTM — Vue complète (multi-output)', fontsize=13)
ax1.set_xlabel('t (années)')
ax1.set_ylabel('y')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Zoom test
ax2 = axes[1]
ax2.plot(t_test, y_true_test, 'o-', color='steelblue',
         label='Valeurs réelles', markersize=9, linewidth=2)
ax2.plot(t_test, Ptest_lstm, 'D--', color='red',
         label='LSTM multi-output', markersize=9, linewidth=2.5)

for t_val, real, pred_l in zip(t_test, y_true_test, Ptest_lstm):
    ax2.annotate(f'{real:.1f}',   (t_val, real),
                 textcoords='offset points', xytext=(0, 12),
                 ha='center', color='steelblue', fontsize=9, fontweight='bold')
    ax2.annotate(f'{pred_l:.1f}', (t_val, pred_l),
                 textcoords='offset points', xytext=(0, -16),
                 ha='center', color='red', fontsize=9)

ax2.set_title("Zoom — Test : LSTM (multi-output, 5 pas d'un coup)", fontsize=13)
ax2.set_xlabel('t (années)')
ax2.set_ylabel('y')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_multioutput_forecast.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 9 : Métriques et tableau
# ══════════════════════════════════════════════════════════════════════════════
mape_train_lstm = mean_absolute_percentage_error(y_true_train, Ptrain_lstm) * 100
mape_test_lstm  = mean_absolute_percentage_error(y_true_test, Ptest_lstm) * 100
rmse_lstm = np.sqrt(np.mean((y_true_test - Ptest_lstm) ** 2))

print("\n" + "=" * 55)
print("MÉTRIQUES — LSTM MULTI-OUTPUT")
print("=" * 55)
print(f"{'MAPE Train (%)':<22} {mape_train_lstm:>10.2f}")
print(f"{'MAPE Test (%)':<22} {mape_test_lstm:>10.2f}")
print(f"{'RMSE Test':<22} {rmse_lstm:>10.4f}")

print("\n" + "=" * 55)
print("RÉSULTATS DÉTAILLÉS — PÉRIODE DE TEST")
print("=" * 55)
results = pd.DataFrame({
    't'         : t_test,
    'y_réel'    : np.round(y_true_test, 2),
    'ŷ_LSTM'    : np.round(Ptest_lstm,  2),
    'err%_LSTM' : np.round(np.abs(y_true_test - Ptest_lstm) / y_true_test * 100, 2),
})
print(results.to_string(index=False))
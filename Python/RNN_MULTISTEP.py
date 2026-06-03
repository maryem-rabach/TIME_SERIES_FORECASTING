import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, SimpleRNN, Dense
from tensorflow.keras.models import Model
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
# ÉTAPE 4 : Fenêtrage glissant (T = 5)
# ══════════════════════════════════════════════════════════════════════════════
T = 5

X_all, Y_all = [], []
for i in range(len(series_norm) - T):
    X_all.append(series_norm[i : i+T])
    Y_all.append(series_norm[i+T])

X_all = np.array(X_all).reshape(-1, T, 1)
Y_all = np.array(Y_all)

# Split : les Ntest dernières fenêtres → test
Xtrain = X_all[:Ntrain-T]
Ytrain = Y_all[:Ntrain-T]
Xtest  = X_all[Ntrain-T:]
Ytest  = Y_all[Ntrain-T:]

print(f"\nFenêtrage T={T} :")
print(f"  Xtrain : {Xtrain.shape} | Ytrain : {Ytrain.shape}")
print(f"  Xtest  : {Xtest.shape}  | Ytest  : {Ytest.shape}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 : Construction du modèle RNN
# ══════════════════════════════════════════════════════════════════════════════
def build_rnn():
    i_layer = Input(shape=(T, 1))
    x = SimpleRNN(24)(i_layer)
    x = Dense(1)(x)
    model = Model(i_layer, x)
    model.compile(loss='mse', optimizer='adam')
    return model

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 : Entraînement du modèle
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
print("ENTRAÎNEMENT — RNN")
print("=" * 55)
model_rnn = build_rnn()
model_rnn.summary()
history_rnn = model_rnn.fit(
    Xtrain, Ytrain,
    epochs=500,
    validation_data=(Xtest, Ytest),
    verbose=0
)
print(f"Loss train      : {history_rnn.history['loss'][-1]:.6f}")
print(f"Loss validation : {history_rnn.history['val_loss'][-1]:.6f}")

# ── Courbe de perte
plt.figure(figsize=(7, 4))
plt.plot(history_rnn.history['loss'],     label='Train Loss', color='steelblue')
plt.plot(history_rnn.history['val_loss'], label='Val Loss',   color='tomato')
plt.title("RNN — Évolution de la MSE")
plt.xlabel('Époque')
plt.ylabel('MSE (normalisé)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curve_rnn.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 7 : Prédiction 1-step sur le train
# ══════════════════════════════════════════════════════════════════════════════
Ptrain_rnn  = denormalize(model_rnn.predict(Xtrain).flatten())
y_true_train = denormalize(Ytrain)
t_train_pred = df['t'].iloc[T : T + len(Ptrain_rnn)].values

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 8 : Prédiction MULTISTEP ITÉRATIVE
# ══════════════════════════════════════════════════════════════════════════════
def predict_multistep(model, Xtest, Ntest, T):
    """Prédiction itérative : réinjecte chaque prédiction dans la fenêtre."""
    preds = []
    last_x = Xtest[0].copy()   # shape (T, 1)
    while len(preds) < Ntest:
        p = model.predict(last_x.reshape(1, T, 1), verbose=0)[0][0]
        preds.append(p)
        last_x = np.roll(last_x, -1, axis=0)
        last_x[-1] = p
    return np.array(preds)

print("\n" + "=" * 55)
print("PRÉDICTION MULTISTEP — RNN")
print("=" * 55)
preds_rnn  = predict_multistep(model_rnn, Xtest, Ntest, T)
Ptest_rnn  = denormalize(preds_rnn)

y_true_test = df['y'].iloc[Ntrain : Ntrain + Ntest].values
t_test      = df['t'].iloc[Ntrain : Ntrain + Ntest].values

# Affichage des étapes
for step in range(Ntest):
    print(f"  t={Ntrain+step+1} | Réel={y_true_test[step]:.2f} "
          f"| RNN={Ptest_rnn[step]:.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 9 : Visualisation — Vue complète + Zoom test
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 11))

# ── Vue complète
ax1 = axes[0]
ax1.plot(df['t'], df['y'], 'o-', color='steelblue',
         label='Valeurs réelles', markersize=5, linewidth=1.5)
ax1.plot(t_train_pred, Ptrain_rnn, '^--', color='purple',
         label='RNN 1-step (train)', markersize=3, linewidth=1.2)
ax1.plot(t_test, Ptest_rnn, 'P-', color='green',
         label='RNN multistep (test)', markersize=8, linewidth=2.5)
ax1.axvline(x=Ntrain + 0.5, color='gray', linestyle=':', linewidth=1.5,
            label='Limite train / test')
ax1.set_title('RNN — Vue complète (multistep itératif)', fontsize=13)
ax1.set_xlabel('t (années)')
ax1.set_ylabel('y')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Zoom test
ax2 = axes[1]
ax2.plot(t_test, y_true_test, 'o-', color='steelblue',
         label='Valeurs réelles', markersize=9, linewidth=2)
ax2.plot(t_test, Ptest_rnn, 'P--', color='green',
         label='RNN multistep', markersize=9, linewidth=2.5)

for t_val, real, pred_r in zip(t_test, y_true_test, Ptest_rnn):
    ax2.annotate(f'{real:.1f}',   (t_val, real),
                 textcoords='offset points', xytext=(0, 12),
                 ha='center', color='steelblue', fontsize=9, fontweight='bold')
    ax2.annotate(f'{pred_r:.1f}', (t_val, pred_r),
                 textcoords='offset points', xytext=(0, -16),
                 ha='center', color='green', fontsize=9)

ax2.set_title('Zoom — Test : RNN (prédiction itérative)', fontsize=13)
ax2.set_xlabel('t (années)')
ax2.set_ylabel('y')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rnn_forecast.png', dpi=150)
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 10 : Métriques et tableau
# ══════════════════════════════════════════════════════════════════════════════
mape_train_rnn  = mean_absolute_percentage_error(y_true_train, Ptrain_rnn)  * 100
mape_test_rnn   = mean_absolute_percentage_error(y_true_test, Ptest_rnn)  * 100
rmse_rnn  = np.sqrt(np.mean((y_true_test - Ptest_rnn)  ** 2))

print("\n" + "=" * 55)
print("MÉTRIQUES — RNN")
print("=" * 55)
print(f"{'MAPE Train (%)':<20} {mape_train_rnn:>10.2f}")
print(f"{'MAPE Test (%)':<20} {mape_test_rnn:>10.2f}")
print(f"{'RMSE Test':<20} {rmse_rnn:>10.4f}")

print("\n" + "=" * 55)
print("RÉSULTATS DÉTAILLÉS — PÉRIODE DE TEST")
print("=" * 55)
results = pd.DataFrame({
    't'             : t_test,
    'y_réel'        : np.round(y_true_test,  2),
    'ŷ_RNN'         : np.round(Ptest_rnn,    2),
    'err%_RNN'      : np.round(np.abs(y_true_test - Ptest_rnn)  / y_true_test * 100, 2),
})
print(results.to_string(index=False))
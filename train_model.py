"""
AI-Based Intrusion Detection System
ANN Model Training Script using NSL-KDD Dataset
Author: Senior AI Engineer
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. COLUMN DEFINITIONS (NSL-KDD)
# ─────────────────────────────────────────────
COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']

# Attack categories mapping
ATTACK_MAP = {
    'normal': 'Normal',
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS',
    'processtable': 'DoS', 'udpstorm': 'DoS',
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 'satan': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L',
    'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L',
    'sendmail': 'R2L', 'named': 'R2L', 'snmpgetattack': 'R2L', 'snmpguess': 'R2L',
    'xlock': 'R2L', 'xsnoop': 'R2L', 'worm': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R',
    'httptunnel': 'U2R', 'ps': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R'
}


# ─────────────────────────────────────────────
# 2. DATA LOADING
# ─────────────────────────────────────────────
def load_data(train_path='../dataset/KDDTrain+.txt',
              test_path='../dataset/KDDTest+.txt'):
    """Load NSL-KDD dataset files."""
    print("[INFO] Loading NSL-KDD dataset...")

    # If real files don't exist, generate synthetic data for demo
    if not os.path.exists(train_path):
        print("[WARN] Dataset not found — generating synthetic demo data.")
        return generate_synthetic_data()

    train_df = pd.read_csv(train_path, names=COLUMNS)
    test_df  = pd.read_csv(test_path,  names=COLUMNS)
    print(f"[INFO] Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    return train_df, test_df


def generate_synthetic_data(n_train=125973, n_test=22544, seed=42):
    """Generate synthetic NSL-KDD-like data for demonstration."""
    np.random.seed(seed)

    def _make_df(n):
        df = pd.DataFrame()
        df['duration']           = np.random.exponential(5, n).astype(int)
        df['protocol_type']      = np.random.choice(['tcp', 'udp', 'icmp'], n, p=[0.6, 0.3, 0.1])
        df['service']            = np.random.choice(
            ['http', 'ftp', 'smtp', 'ssh', 'dns', 'finger', 'auth', 'telnet', 'other'], n)
        df['flag']               = np.random.choice(
            ['SF', 'S0', 'REJ', 'RSTO', 'RSTR', 'SH', 'S1', 'S2', 'S3', 'OTH'], n,
            p=[0.55, 0.15, 0.1, 0.05, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01])
        df['src_bytes']          = np.random.exponential(2000, n).astype(int)
        df['dst_bytes']          = np.random.exponential(5000, n).astype(int)
        df['land']               = np.random.choice([0, 1], n, p=[0.99, 0.01])
        df['wrong_fragment']     = np.random.choice([0, 1, 2, 3], n, p=[0.97, 0.01, 0.01, 0.01])
        df['urgent']             = np.zeros(n, dtype=int)
        df['hot']                = np.random.randint(0, 30, n)
        df['num_failed_logins']  = np.random.choice([0,1,2,3,4,5], n, p=[0.95,0.02,0.01,0.01,0.005,0.005])
        df['logged_in']          = np.random.choice([0, 1], n, p=[0.4, 0.6])
        df['num_compromised']    = np.random.exponential(1, n).astype(int)
        df['root_shell']         = np.random.choice([0, 1], n, p=[0.99, 0.01])
        df['su_attempted']       = np.random.choice([0, 1], n, p=[0.99, 0.01])
        df['num_root']           = np.random.exponential(0.5, n).astype(int)
        df['num_file_creations'] = np.random.exponential(0.5, n).astype(int)
        df['num_shells']         = np.random.choice([0, 1], n, p=[0.99, 0.01])
        df['num_access_files']   = np.random.choice([0,1,2,3], n, p=[0.95,0.03,0.01,0.01])
        df['num_outbound_cmds']  = np.zeros(n, dtype=int)
        df['is_host_login']      = np.zeros(n, dtype=int)
        df['is_guest_login']     = np.random.choice([0, 1], n, p=[0.98, 0.02])
        df['count']              = np.random.randint(1, 512, n)
        df['srv_count']          = np.random.randint(1, 512, n)
        for col in ['serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
                    'same_srv_rate','diff_srv_rate','srv_diff_host_rate',
                    'dst_host_same_srv_rate','dst_host_diff_srv_rate',
                    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
                    'dst_host_serror_rate','dst_host_srv_serror_rate',
                    'dst_host_rerror_rate','dst_host_srv_rerror_rate']:
            df[col] = np.random.uniform(0, 1, n).round(2)
        df['dst_host_count']     = np.random.randint(1, 256, n)
        df['dst_host_srv_count'] = np.random.randint(1, 256, n)
        # Labels: ~60% normal, ~40% attacks
        labels = np.random.choice(
            ['normal','neptune','satan','ipsweep','smurf','portsweep','nmap',
             'back','warezclient','teardrop','pod','guess_passwd','buffer_overflow',
             'rootkit','ftp_write','imap'],
            n, p=[0.60,0.10,0.05,0.05,0.04,0.04,0.03,0.03,0.02,0.01,
                  0.01,0.005,0.005,0.005,0.004,0.001])
        df['label']      = labels
        df['difficulty'] = np.random.randint(1, 21, n)
        return df

    print("[INFO] Synthetic train/test sets generated.")
    return _make_df(n_train), _make_df(n_test)


# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(train_df, test_df):
    """Full preprocessing pipeline for NSL-KDD."""
    print("[INFO] Preprocessing data...")

    # Drop difficulty column
    train_df = train_df.drop(columns=['difficulty'], errors='ignore')
    test_df  = test_df.drop(columns=['difficulty'], errors='ignore')

    # Binary label: normal=0, attack=1
    train_df['binary_label'] = (train_df['label'] != 'normal').astype(int)
    test_df['binary_label']  = (test_df['label']  != 'normal').astype(int)

    # Map attack categories (for visualization)
    train_df['attack_cat'] = train_df['label'].map(lambda x: ATTACK_MAP.get(x, 'Other'))
    test_df['attack_cat']  = test_df['label'].map(lambda x: ATTACK_MAP.get(x, 'Other'))

    # Encode categorical features
    encoders = {}
    all_df = pd.concat([train_df, test_df], axis=0)

    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        le.fit(all_df[col].astype(str))
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col]  = le.transform(test_df[col].astype(str))
        encoders[col] = le

    # Feature columns (drop label columns)
    drop_cols = ['label', 'binary_label', 'attack_cat']
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    X_train = train_df[feature_cols].values.astype(np.float32)
    X_test  = test_df[feature_cols].values.astype(np.float32)
    y_train = train_df['binary_label'].values
    y_test  = test_df['binary_label'].values

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Save preprocessing artifacts
    os.makedirs('../model', exist_ok=True)
    joblib.dump(scaler,   '../model/scaler.pkl')
    joblib.dump(encoders, '../model/encoders.pkl')

    # Save feature columns for API use
    with open('../model/feature_cols.json', 'w') as f:
        json.dump(feature_cols, f)

    # Attack category distribution
    cat_dist = train_df['attack_cat'].value_counts().to_dict()
    with open('../model/attack_dist.json', 'w') as f:
        json.dump(cat_dist, f)

    print(f"[INFO] Features: {len(feature_cols)} | Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"[INFO] Label distribution — Train: {np.bincount(y_train)} | Test: {np.bincount(y_test)}")

    return X_train, X_test, y_train, y_test, feature_cols


# ─────────────────────────────────────────────
# 4. BUILD ANN MODEL
# ─────────────────────────────────────────────
def build_ann(input_dim):
    """Build 3-hidden-layer ANN for binary intrusion detection."""
    model = Sequential([
        # Input + Hidden Layer 1
        Dense(128, activation='relu', input_shape=(input_dim,),
              kernel_initializer='he_normal', name='hidden_1'),
        BatchNormalization(),
        Dropout(0.3),

        # Hidden Layer 2
        Dense(64, activation='relu', kernel_initializer='he_normal', name='hidden_2'),
        BatchNormalization(),
        Dropout(0.3),

        # Hidden Layer 3
        Dense(32, activation='relu', kernel_initializer='he_normal', name='hidden_3'),
        BatchNormalization(),
        Dropout(0.2),

        # Output Layer (binary)
        Dense(1, activation='sigmoid', name='output')
    ], name='ANN_IDS')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc')]
    )

    model.summary()
    return model


# ─────────────────────────────────────────────
# 5. TRAIN MODEL
# ─────────────────────────────────────────────
def train(X_train, X_test, y_train, y_test):
    """Train ANN with callbacks."""
    os.makedirs('../model', exist_ok=True)

    model = build_ann(X_train.shape[1])

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint('../model/ids_model.h5', monitor='val_loss',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                          min_lr=1e-6, verbose=1)
    ]

    print("[INFO] Training ANN model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=256,
        callbacks=callbacks,
        class_weight={0: 1.0, 1: 1.5},  # slight penalty on attacks
        verbose=1
    )

    return model, history


# ─────────────────────────────────────────────
# 6. EVALUATE & VISUALIZE
# ─────────────────────────────────────────────
def evaluate_and_plot(model, history, X_test, y_test):
    """Generate evaluation metrics and charts."""
    os.makedirs('../static/charts', exist_ok=True)

    y_pred_prob = model.predict(X_test).flatten()
    y_pred      = (y_pred_prob >= 0.5).astype(int)

    print("\n[RESULTS] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
    roc = roc_auc_score(y_test, y_pred_prob)
    print(f"[RESULTS] ROC-AUC Score: {roc:.4f}")

    # ── Loss / Accuracy curves ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        ax.spines[:].set_color('#30363d')

    axes[0].plot(history.history['loss'],     color='#58a6ff', lw=2, label='Train Loss')
    axes[0].plot(history.history['val_loss'], color='#f85149', lw=2, label='Val Loss')
    axes[0].set_title('Training Loss', color='#e6edf3', fontsize=14, pad=10)
    axes[0].set_xlabel('Epoch', color='#8b949e')
    axes[0].legend(facecolor='#21262d', labelcolor='#e6edf3')

    axes[1].plot(history.history['accuracy'],     color='#3fb950', lw=2, label='Train Acc')
    axes[1].plot(history.history['val_accuracy'], color='#d29922', lw=2, label='Val Acc')
    axes[1].set_title('Training Accuracy', color='#e6edf3', fontsize=14, pad=10)
    axes[1].set_xlabel('Epoch', color='#8b949e')
    axes[1].legend(facecolor='#21262d', labelcolor='#e6edf3')

    plt.tight_layout()
    plt.savefig('../static/charts/training_curves.png', dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()

    # ── Confusion Matrix ──
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='#0d1117')
    ax.set_facecolor('#161b22')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Normal','Attack'], yticklabels=['Normal','Attack'],
                linewidths=0.5)
    ax.set_title('Confusion Matrix', color='#e6edf3', fontsize=14, pad=10)
    ax.tick_params(colors='#8b949e')
    ax.set_xlabel('Predicted', color='#8b949e')
    ax.set_ylabel('Actual', color='#8b949e')
    plt.tight_layout()
    plt.savefig('../static/charts/confusion_matrix.png', dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()

    # Save metrics summary
    metrics = {
        'roc_auc': round(roc, 4),
        'accuracy': round(float(np.mean(y_pred == y_test)), 4),
        'train_acc': round(float(history.history['accuracy'][-1]), 4),
        'val_acc':   round(float(history.history['val_accuracy'][-1]), 4),
        'epochs_run': len(history.history['loss'])
    }
    with open('../model/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[INFO] Charts saved to ../static/charts/")
    print(f"[INFO] Metrics saved to ../model/metrics.json")
    return metrics


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, feature_cols = preprocess(train_df, test_df)
    model, history = train(X_train, X_test, y_train, y_test)
    metrics = evaluate_and_plot(model, history, X_test, y_test)

    print("\n✅ Model training complete!")
    print(f"   ROC-AUC : {metrics['roc_auc']}")
    print(f"   Val Acc : {metrics['val_acc']}")
    print("   Model saved → ../model/ids_model.h5")

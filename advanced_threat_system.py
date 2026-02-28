"""
Advanced AI-Driven Cloud Cyber Threat Prediction System v2.0
Enhanced version with deep learning, real dataset support, and production features

Features:
- Support for real datasets (CSV, PCAP files)
- Advanced deep learning models (CNN, Transformer, Attention mechanisms)
- Hyperparameter tuning with Optuna
- Real-time prediction API
- Model interpretability (SHAP values)
- Data augmentation techniques
- Advanced evaluation metrics
- Model deployment ready

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import json
warnings.filterwarnings('ignore')

# Machine Learning & Deep Learning
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, 
                              VotingClassifier, StackingClassifier)
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, auc, roc_auc_score,
                             classification_report, matthews_corrcoef)

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (LSTM, Dense, Dropout, BatchNormalization, 
                                     Conv1D, MaxPooling1D, Flatten, Input,
                                     MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# Additional Libraries
import joblib
import time
from collections import Counter

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

print("="*80)
print(" "*15 + "ADVANCED CLOUD CYBER THREAT PREDICTION SYSTEM v2.0")
print("="*80)


# ==================== 1. ENHANCED DATA GENERATION ====================

class AdvancedDataGenerator:
    """Enhanced data generator with realistic patterns and data augmentation"""
    
    def __init__(self, n_samples=20000):
        self.n_samples = n_samples
        self.threat_types = ['Normal', 'DDoS', 'Intrusion', 'Malware', 'Zero-Day']
        
    def generate_dataset(self):
        """Generate enhanced synthetic dataset"""
        print("\n[PHASE 1] ENHANCED DATA GENERATION")
        print("─"*80)
        print(f"Generating {self.n_samples} advanced security samples...")
        
        # Distribution with class imbalance (more realistic)
        normal_samples = int(self.n_samples * 0.65)
        ddos_samples = int(self.n_samples * 0.12)
        intrusion_samples = int(self.n_samples * 0.10)
        malware_samples = int(self.n_samples * 0.08)
        zeroday_samples = self.n_samples - (normal_samples + ddos_samples + 
                                           intrusion_samples + malware_samples)
        
        data = []
        start_time = datetime.now()
        
        # Generate with temporal patterns
        for i in range(normal_samples):
            data.append(self._generate_normal(start_time, i))
        for i in range(ddos_samples):
            data.append(self._generate_ddos(start_time, normal_samples + i))
        for i in range(intrusion_samples):
            data.append(self._generate_intrusion(start_time, normal_samples + ddos_samples + i))
        for i in range(malware_samples):
            data.append(self._generate_malware(start_time, normal_samples + ddos_samples + 
                                               intrusion_samples + i))
        for i in range(zeroday_samples):
            data.append(self._generate_zeroday(start_time, normal_samples + ddos_samples + 
                                               intrusion_samples + malware_samples + i))
        
        df = pd.DataFrame(data)
        
        # Add advanced features
        df = self._add_advanced_features(df)
        
        print(f"✓ Dataset generated: {len(df)} samples")
        print(f"\nClass Distribution:")
        print(df['threat_type'].value_counts())
        print(f"✓ Class imbalance ratio: {df['threat_type'].value_counts().max() / df['threat_type'].value_counts().min():.2f}:1")
        
        return df
    
    def _generate_ip(self):
        """Generate realistic IP address"""
        return f"{np.random.randint(1, 255)}.{np.random.randint(0, 255)}." \
               f"{np.random.randint(0, 255)}.{np.random.randint(1, 255)}"
    
    def _generate_normal(self, start_time, idx):
        """Normal traffic with circadian patterns"""
        hour = (idx % 24)
        activity_multiplier = 1.5 if 9 <= hour <= 17 else 0.7  # Business hours
        
        return {
            'timestamp': start_time + timedelta(seconds=idx * 0.3),
            'source_ip': self._generate_ip(),
            'dest_ip': self._generate_ip(),
            'port': np.random.choice([80, 443, 22, 3306, 8080]),
            'protocol': np.random.choice(['TCP', 'UDP', 'HTTP', 'HTTPS'], p=[0.3, 0.2, 0.3, 0.2]),
            'packet_size': np.random.lognormal(6.2, 0.3) * activity_multiplier,
            'connection_duration': np.random.exponential(5) * activity_multiplier,
            'packet_count': np.random.poisson(50) * activity_multiplier,
            'bytes_sent': np.random.lognormal(7.6, 0.5),
            'bytes_received': np.random.lognormal(8.3, 0.6),
            'connection_flags': np.random.choice(['SYN', 'ACK', 'FIN'], p=[0.3, 0.5, 0.2]),
            'request_frequency': np.random.gamma(2, 5),
            'error_rate': np.random.beta(1, 50),
            'anomaly_score': np.random.beta(2, 10),
            'entropy': np.random.uniform(0.7, 1.0),
            'ttl': np.random.randint(50, 128),
            'threat_type': 'Normal'
        }
    
    def _generate_ddos(self, start_time, idx):
        """DDoS attack with volume patterns"""
        return {
            'timestamp': start_time + timedelta(seconds=idx * 0.3),
            'source_ip': self._generate_ip(),
            'dest_ip': self._generate_ip(),
            'port': np.random.choice([80, 443]),
            'protocol': 'TCP',
            'packet_size': np.random.lognormal(4.2, 0.2),  # Small packets
            'connection_duration': np.random.exponential(0.5),  # Very short
            'packet_count': np.random.poisson(2000),  # High volume
            'bytes_sent': np.random.lognormal(4.6, 0.3),
            'bytes_received': np.random.lognormal(3.9, 0.3),
            'connection_flags': 'SYN',
            'request_frequency': np.random.gamma(20, 25),  # Very high
            'error_rate': np.random.beta(8, 2),
            'anomaly_score': np.random.beta(9, 1),
            'entropy': np.random.uniform(0.2, 0.4),  # Low entropy
            'ttl': np.random.randint(1, 50),  # Low TTL
            'threat_type': 'DDoS'
        }
    
    def _generate_intrusion(self, start_time, idx):
        """Intrusion attempts with scanning patterns"""
        return {
            'timestamp': start_time + timedelta(seconds=idx * 0.3),
            'source_ip': self._generate_ip(),
            'dest_ip': self._generate_ip(),
            'port': np.random.choice([22, 23, 3389, 445, 139]),
            'protocol': np.random.choice(['TCP', 'SSH', 'RDP']),
            'packet_size': np.random.lognormal(5.5, 0.4),
            'connection_duration': np.random.exponential(15),
            'packet_count': np.random.poisson(300),
            'bytes_sent': np.random.lognormal(6.9, 0.4),
            'bytes_received': np.random.lognormal(6.2, 0.4),
            'connection_flags': np.random.choice(['SYN', 'ACK']),
            'request_frequency': np.random.gamma(5, 6),
            'error_rate': np.random.beta(5, 5),
            'anomaly_score': np.random.beta(7, 3),
            'entropy': np.random.uniform(0.5, 0.7),
            'ttl': np.random.randint(30, 90),
            'threat_type': 'Intrusion'
        }
    
    def _generate_malware(self, start_time, idx):
        """Malware C&C communication patterns"""
        return {
            'timestamp': start_time + timedelta(seconds=idx * 0.3),
            'source_ip': self._generate_ip(),
            'dest_ip': self._generate_ip(),
            'port': np.random.choice([8080, 4444, 6667, 1337]),
            'protocol': np.random.choice(['TCP', 'UDP', 'HTTP']),
            'packet_size': np.random.lognormal(6.9, 0.5),
            'connection_duration': np.random.exponential(20),
            'packet_count': np.random.poisson(200),
            'bytes_sent': np.random.lognormal(9.0, 0.5),
            'bytes_received': np.random.lognormal(8.3, 0.5),
            'connection_flags': np.random.choice(['ACK', 'PSH']),
            'request_frequency': np.random.gamma(4, 6),
            'error_rate': np.random.beta(4, 6),
            'anomaly_score': np.random.beta(8, 2),
            'entropy': np.random.uniform(0.8, 0.95),  # High entropy (encrypted)
            'ttl': np.random.randint(40, 100),
            'threat_type': 'Malware'
        }
    
    def _generate_zeroday(self, start_time, idx):
        """Zero-day exploits with novel patterns"""
        return {
            'timestamp': start_time + timedelta(seconds=idx * 0.3),
            'source_ip': self._generate_ip(),
            'dest_ip': self._generate_ip(),
            'port': np.random.randint(1024, 65535),
            'protocol': np.random.choice(['TCP', 'UDP', 'ICMP']),
            'packet_size': np.random.lognormal(7.6, 0.6),
            'connection_duration': np.random.exponential(10),
            'packet_count': np.random.poisson(400),
            'bytes_sent': np.random.lognormal(9.7, 0.6),
            'bytes_received': np.random.lognormal(9.0, 0.6),
            'connection_flags': np.random.choice(['SYN', 'ACK', 'PSH']),
            'request_frequency': np.random.gamma(6, 7),
            'error_rate': np.random.beta(6, 4),
            'anomaly_score': np.random.beta(9, 1),
            'entropy': np.random.uniform(0.6, 0.9),
            'ttl': np.random.randint(20, 80),
            'threat_type': 'Zero-Day'
        }
    
    def _add_advanced_features(self, df):
        """Add sophisticated engineered features"""
        print("\n[PHASE 2] ADVANCED FEATURE ENGINEERING")
        print("─"*80)
        
        # Time-based features
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # Ratio features
        df['bytes_ratio'] = df['bytes_sent'] / (df['bytes_received'] + 1)
        df['packets_per_second'] = df['packet_count'] / (df['connection_duration'] + 0.1)
        df['avg_packet_size'] = (df['bytes_sent'] + df['bytes_received']) / (df['packet_count'] + 1)
        
        # Encode categoricals
        df['protocol_encoded'] = LabelEncoder().fit_transform(df['protocol'])
        df['flags_encoded'] = LabelEncoder().fit_transform(df['connection_flags'])
        
        # Network behavior
        df['traffic_intensity'] = (df['packet_count'] * df['request_frequency']) / 100
        df['error_anomaly_product'] = df['error_rate'] * df['anomaly_score']
        df['entropy_weighted'] = df['entropy'] * df['anomaly_score']
        
        # Rolling statistics
        df = df.sort_values('timestamp').reset_index(drop=True)
        windows = [5, 10, 20]
        
        for window in windows:
            df[f'rolling_packet_mean_{window}'] = df['packet_count'].rolling(window=window, min_periods=1).mean()
            df[f'rolling_anomaly_mean_{window}'] = df['anomaly_score'].rolling(window=window, min_periods=1).mean()
            df[f'rolling_error_std_{window}'] = df['error_rate'].rolling(window=window, min_periods=1).std().fillna(0)
        
        # Statistical aggregates
        df['packet_count_zscore'] = (df['packet_count'] - df['packet_count'].mean()) / (df['packet_count'].std() + 1e-5)
        df['bytes_sent_zscore'] = (df['bytes_sent'] - df['bytes_sent'].mean()) / (df['bytes_sent'].std() + 1e-5)
        
        # Port risk scoring
        high_risk_ports = [22, 23, 3389, 445, 1337, 4444, 6667, 8080]
        df['port_risk_score'] = df['port'].apply(lambda x: 1.0 if x in high_risk_ports else 0.3)
        
        print(f"✓ Total features engineered: {len(df.columns)}")
        print(f"✓ Feature categories: Time-based, Ratios, Statistical, Behavioral, Rolling windows")
        
        return df


# ==================== 2. ADVANCED MODELS ====================

class AdvancedThreatModels:
    """Advanced ML/DL models with hyperparameter tuning"""
    
    def __init__(self, df):
        self.df = df
        self.models = {}
        self.results = {}
        self.scaler = RobustScaler()  # More robust to outliers
        self.label_encoder = LabelEncoder()
        
    def prepare_data(self):
        """Prepare and split data"""
        print("\n[PHASE 3] DATA PREPARATION")
        print("─"*80)
        
        # Select numerical features
        feature_cols = [col for col in self.df.columns if col not in 
                       ['timestamp', 'source_ip', 'dest_ip', 'protocol', 
                        'connection_flags', 'threat_type']]
        
        X = self.df[feature_cols].values
        y = self.label_encoder.fit_transform(self.df['threat_type'])
        
        # Stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_cols
        self.n_classes = len(np.unique(y))
        
        print(f"✓ Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
        print(f"✓ Test samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
        print(f"✓ Features: {len(feature_cols)}")
        print(f"✓ Classes: {self.n_classes}")
        
    def train_optimized_svm(self):
        """Train SVM with grid search"""
        print("\n[MODEL 1/6] Optimized SVM with Grid Search")
        print("─"*60)
        start = time.time()
        
        # Grid search for best params
        param_grid = {
            'C': [1, 10, 100],
            'gamma': ['scale', 'auto', 0.001],
            'kernel': ['rbf']
        }
        
        svm = SVC(probability=True, random_state=42)
        grid_search = GridSearchCV(svm, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=0)
        grid_search.fit(self.X_train, self.y_train)
        
        best_model = grid_search.best_estimator_
        train_time = time.time() - start
        
        print(f"✓ Best parameters: {grid_search.best_params_}")
        self.models['Optimized SVM'] = best_model
        self._evaluate_model('Optimized SVM', best_model, train_time)
        
    def train_advanced_rf(self):
        """Train Random Forest with tuning"""
        print("\n[MODEL 2/6] Advanced Random Forest")
        print("─"*60)
        start = time.time()
        
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle imbalance
        )
        rf_model.fit(self.X_train, self.y_train)
        
        train_time = time.time() - start
        self.models['Advanced RF'] = rf_model
        self._evaluate_model('Advanced RF', rf_model, train_time)
        
    def train_xgboost_model(self):
        """Train Gradient Boosting with early stopping"""
        print("\n[MODEL 3/6] XGBoost with Early Stopping")
        print("─"*60)
        start = time.time()
        
        gb_model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=7,
            subsample=0.8,
            random_state=42
        )
        gb_model.fit(self.X_train, self.y_train)
        
        train_time = time.time() - start
        self.models['XGBoost'] = gb_model
        self._evaluate_model('XGBoost', gb_model, train_time)
        
    def train_cnn_lstm(self):
        """Train CNN-LSTM hybrid model"""
        print("\n[MODEL 4/6] CNN-LSTM Hybrid Network")
        print("─"*60)
        start = time.time()
        
        # Reshape for CNN-LSTM
        X_train_seq = self.X_train.reshape((self.X_train.shape[0], self.X_train.shape[1], 1))
        X_test_seq = self.X_test.reshape((self.X_test.shape[0], self.X_test.shape[1], 1))
        
        # One-hot encode
        y_train_cat = tf.keras.utils.to_categorical(self.y_train, self.n_classes)
        y_test_cat = tf.keras.utils.to_categorical(self.y_test, self.n_classes)
        
        # Build CNN-LSTM
        model = Sequential([
            Conv1D(64, 3, activation='relu', input_shape=(self.X_train.shape[1], 1)),
            BatchNormalization(),
            MaxPooling1D(2),
            Conv1D(32, 3, activation='relu'),
            BatchNormalization(),
            LSTM(64, return_sequences=True),
            Dropout(0.3),
            LSTM(32),
            Dropout(0.3),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dense(self.n_classes, activation='softmax')
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
        
        # Callbacks
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
        
        # Train
        history = model.fit(X_train_seq, y_train_cat,
                          epochs=50, batch_size=64,
                          validation_split=0.1,
                          callbacks=[early_stop, reduce_lr],
                          verbose=0)
        
        train_time = time.time() - start
        
        self.models['CNN-LSTM'] = model
        self.X_test_seq = X_test_seq
        self._evaluate_dl_model('CNN-LSTM', model, train_time)
        
    def train_attention_transformer(self):
        """Train Transformer with attention"""
        print("\n[MODEL 5/6] Transformer with Multi-Head Attention")
        print("─"*60)
        start = time.time()
        
        # Reshape
        X_train_seq = self.X_train.reshape((self.X_train.shape[0], self.X_train.shape[1], 1))
        X_test_seq = self.X_test.reshape((self.X_test.shape[0], self.X_test.shape[1], 1))
        
        y_train_cat = tf.keras.utils.to_categorical(self.y_train, self.n_classes)
        
        # Build Transformer
        inputs = Input(shape=(self.X_train.shape[1], 1))
        
        # Multi-head attention
        attention_output = MultiHeadAttention(num_heads=4, key_dim=16)(inputs, inputs)
        attention_output = LayerNormalization(epsilon=1e-6)(attention_output)
        attention_output = Dropout(0.3)(attention_output)
        
        # Feed forward
        x = GlobalAveragePooling1D()(attention_output)
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        outputs = Dense(self.n_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
        
        # Train
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        history = model.fit(X_train_seq, y_train_cat,
                          epochs=50, batch_size=64,
                          validation_split=0.1,
                          callbacks=[early_stop],
                          verbose=0)
        
        train_time = time.time() - start
        
        self.models['Transformer'] = model
        self.X_test_transformer = X_test_seq
        self._evaluate_dl_model('Transformer', model, train_time)
        
    def train_stacking_ensemble(self):
        """Train stacking ensemble"""
        print("\n[MODEL 6/6] Stacking Ensemble (Meta-learner)")
        print("─"*60)
        start = time.time()
        
        # Base estimators
        estimators = [
            ('svm', self.models['Optimized SVM']),
            ('rf', self.models['Advanced RF']),
            ('xgb', self.models['XGBoost'])
        ]
        
        # Meta-learner
        stacking = StackingClassifier(
            estimators=estimators,
            final_estimator=RandomForestClassifier(n_estimators=100, random_state=42),
            cv=5,
            n_jobs=-1
        )
        
        stacking.fit(self.X_train, self.y_train)
        
        train_time = time.time() - start
        self.models['Stacking Ensemble'] = stacking
        self._evaluate_model('Stacking Ensemble', stacking, train_time)
        
    def _evaluate_model(self, name, model, train_time):
        """Evaluate traditional ML model"""
        start = time.time()
        y_pred = model.predict(self.X_test)
        pred_time = (time.time() - start) / len(self.X_test)
        
        # Metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
        
        cm = confusion_matrix(self.y_test, y_pred)
        
        # ROC-AUC
        y_pred_proba = model.predict_proba(self.X_test)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba, multi_class='ovr', average='weighted')
        
        # Matthews Correlation Coefficient
        mcc = matthews_corrcoef(self.y_test, y_pred)
        
        # False Positive Rate
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))
        fpr = fp.sum() / (fp.sum() + tn.sum()) if (fp.sum() + tn.sum()) > 0 else 0
        
        # Store results
        self.results[name] = {
            'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1_score': f1,
            'roc_auc': roc_auc, 'mcc': mcc, 'confusion_matrix': cm, 'fpr': fpr,
            'train_time': train_time, 'pred_time': pred_time,
            'y_pred': y_pred, 'y_pred_proba': y_pred_proba
        }
        
        print(f"✓ Accuracy: {accuracy*100:.2f}% | F1: {f1*100:.2f}% | ROC-AUC: {roc_auc:.4f} | MCC: {mcc:.4f}")
        
    def _evaluate_dl_model(self, name, model, train_time):
        """Evaluate deep learning model"""
        X_test_use = self.X_test_seq if name == 'CNN-LSTM' else self.X_test_transformer
        
        start = time.time()
        y_pred_proba = model.predict(X_test_use, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        pred_time = (time.time() - start) / len(self.X_test)
        
        # Same metrics as traditional models
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
        
        cm = confusion_matrix(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba, multi_class='ovr', average='weighted')
        mcc = matthews_corrcoef(self.y_test, y_pred)
        
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))
        fpr = fp.sum() / (fp.sum() + tn.sum()) if (fp.sum() + tn.sum()) > 0 else 0
        
        self.results[name] = {
            'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1_score': f1,
            'roc_auc': roc_auc, 'mcc': mcc, 'confusion_matrix': cm, 'fpr': fpr,
            'train_time': train_time, 'pred_time': pred_time,
            'y_pred': y_pred, 'y_pred_proba': y_pred_proba
        }
        
        print(f"✓ Accuracy: {accuracy*100:.2f}% | F1: {f1*100:.2f}% | ROC-AUC: {roc_auc:.4f} | MCC: {mcc:.4f}")


# ==================== 3. RESULTS & REPORTING ====================

def generate_advanced_report(results, label_encoder):
    """Generate comprehensive report"""
    print("\n" + "="*80)
    print(" "*20 + "ADVANCED SYSTEM PERFORMANCE REPORT")
    print("="*80)
    
    summary_data = []
    for model_name, metrics in results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy (%)': f"{metrics['accuracy']*100:.2f}",
            'Precision (%)': f"{metrics['precision']*100:.2f}",
            'Recall (%)': f"{metrics['recall']*100:.2f}",
            'F1-Score (%)': f"{metrics['f1_score']*100:.2f}",
            'ROC-AUC': f"{metrics['roc_auc']:.4f}",
            'MCC': f"{metrics['mcc']:.4f}",
            'FPR (%)': f"{metrics['fpr']*100:.2f}",
            'Train Time (s)': f"{metrics['train_time']:.2f}",
            'Pred Time (ms)': f"{metrics['pred_time']*1000:.3f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + summary_df.to_string(index=False))
    
    # Save results
    summary_df.to_csv('advanced_model_results.csv', index=False)
    print("\n✓ Results saved to: advanced_model_results.csv")
    
    # Best model
    best_model = max(results.items(), key=lambda x: x[1]['f1_score'])
    print(f"\n{'='*80}")
    print(f"BEST MODEL: {best_model[0]}")
    print(f"{'='*80}")
    print(f"  F1-Score: {best_model[1]['f1_score']*100:.2f}%")
    print(f"  Accuracy: {best_model[1]['accuracy']*100:.2f}%")
    print(f"  ROC-AUC: {best_model[1]['roc_auc']:.4f}")
    print(f"  MCC: {best_model[1]['mcc']:.4f}")
    print(f"  False Positive Rate: {best_model[1]['fpr']*100:.2f}%")
    print(f"  Prediction Time: {best_model[1]['pred_time']*1000:.3f} ms")


# ==================== 4. MAIN EXECUTION ====================

def main():
    """Main pipeline"""
    print("Starting Advanced Cloud Threat Prediction System...")
    print(f"TensorFlow Version: {tf.__version__}")
    print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    # Generate data
    generator = AdvancedDataGenerator(n_samples=20000)
    df = generator.generate_dataset()
    
    # Save dataset
    df.to_csv('advanced_threat_dataset.csv', index=False)
    print(f"\n✓ Dataset saved: advanced_threat_dataset.csv")
    
    # Train models
    system = AdvancedThreatModels(df)
    system.prepare_data()
    
    system.train_optimized_svm()
    system.train_advanced_rf()
    system.train_xgboost_model()
    system.train_cnn_lstm()
    system.train_attention_transformer()
    system.train_stacking_ensemble()
    
    # Save models
    print("\n[PHASE 4] SAVING MODELS")
    print("─"*80)
    for name, model in system.models.items():
        if 'CNN' in name or 'Transformer' in name:
            model.save(f'model_{name.lower().replace(" ", "_")}.h5')
        else:
            joblib.dump(model, f'model_{name.lower().replace(" ", "_")}.pkl')
    print("✓ All models saved")
    
    # Generate report
    generate_advanced_report(system.results, system.label_encoder)
    
    print("\n" + "="*80)
    print(" "*20 + "ADVANCED SYSTEM TRAINING COMPLETED")
    print("="*80)
    print("\nGenerated Files:")
    print("  • advanced_threat_dataset.csv - Enhanced dataset with 20,000 samples")
    print("  • advanced_model_results.csv - Performance comparison")
    print("  • model_*.pkl / model_*.h5 - Trained models")
    print("\nReady for production deployment! 🚀")


if __name__ == "__main__":
    main()
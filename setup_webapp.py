"""
Setup Script for Real-Time Threat Prediction Web App
Run this to prepare models for the web interface

This script:
1. Trains a quick model if none exists
2. Saves model, scaler, and label encoder
3. Prepares everything for the web app
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os

print("="*80)
print(" "*20 + "WEB APP MODEL PREPARATION")
print("="*80)

def check_existing_models():
    """Check if models already exist"""
    model_files = [
        'model_stacking_ensemble.pkl',
        'model_advanced_rf.pkl',
        'model_xgboost.pkl'
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"\n✓ Found existing model: {model_file}")
            return True
    
    return False

def quick_train_model():
    """Quick training for web app demo"""
    print("\nNo trained models found. Training a quick model for demo...")
    print("(For production, run: python advanced_threat_system.py)")
    
    # Generate small dataset
    print("\n[1/4] Generating demo dataset...")
    n_samples = 1000
    
    data = []
    threat_types = ['Normal', 'DDoS', 'Intrusion', 'Malware', 'Zero-Day']
    
    for i in range(n_samples):
        threat = np.random.choice(threat_types, p=[0.7, 0.1, 0.1, 0.05, 0.05])
        
        if threat == 'Normal':
            sample = {
                'port': np.random.choice([80, 443, 22]),
                'packet_size': np.random.normal(512, 150),
                'connection_duration': np.random.exponential(5),
                'packet_count': np.random.poisson(50),
                'bytes_sent': np.random.normal(2048, 500),
                'bytes_received': np.random.normal(4096, 800),
                'request_frequency': np.random.normal(10, 3),
                'error_rate': np.random.uniform(0, 0.02),
                'anomaly_score': np.random.uniform(0, 0.3),
                'entropy': np.random.uniform(0.7, 1.0),
                'ttl': np.random.randint(50, 128),
                'threat_type': threat
            }
        elif threat == 'DDoS':
            sample = {
                'port': np.random.choice([80, 443]),
                'packet_size': np.random.normal(64, 20),
                'connection_duration': np.random.uniform(0.1, 1),
                'packet_count': np.random.poisson(1000),
                'bytes_sent': np.random.normal(100, 30),
                'bytes_received': np.random.normal(50, 20),
                'request_frequency': np.random.normal(500, 100),
                'error_rate': np.random.uniform(0.4, 0.8),
                'anomaly_score': np.random.uniform(0.7, 0.95),
                'entropy': np.random.uniform(0.2, 0.4),
                'ttl': np.random.randint(1, 50),
                'threat_type': threat
            }
        else:
            sample = {
                'port': np.random.randint(1024, 65535),
                'packet_size': np.random.normal(512, 200),
                'connection_duration': np.random.exponential(10),
                'packet_count': np.random.poisson(200),
                'bytes_sent': np.random.normal(4096, 1000),
                'bytes_received': np.random.normal(2048, 500),
                'request_frequency': np.random.normal(30, 10),
                'error_rate': np.random.uniform(0.2, 0.5),
                'anomaly_score': np.random.uniform(0.6, 0.9),
                'entropy': np.random.uniform(0.5, 0.9),
                'ttl': np.random.randint(20, 100),
                'threat_type': threat
            }
        
        data.append(sample)
    
    df = pd.DataFrame(data)
    
    # Feature engineering
    print("[2/4] Engineering features...")
    df['bytes_ratio'] = df['bytes_sent'] / (df['bytes_received'] + 1)
    df['packets_per_second'] = df['packet_count'] / (df['connection_duration'] + 0.1)
    df['avg_packet_size'] = (df['bytes_sent'] + df['bytes_received']) / (df['packet_count'] + 1)
    df['traffic_intensity'] = (df['packet_count'] * df['request_frequency']) / 100
    df['error_anomaly_product'] = df['error_rate'] * df['anomaly_score']
    df['entropy_weighted'] = df['entropy'] * df['anomaly_score']
    df['hour'] = 12
    df['day_of_week'] = 3
    df['is_business_hours'] = 1
    df['protocol_encoded'] = 0
    df['flags_encoded'] = 0
    df['port_risk_score'] = df['port'].apply(lambda x: 1.0 if x in [22, 23, 3389, 445, 1337, 4444, 6667, 8080] else 0.3)
    
    # Rolling features
    for window in [5, 10, 20]:
        df[f'rolling_packet_mean_{window}'] = df['packet_count']
        df[f'rolling_anomaly_mean_{window}'] = df['anomaly_score']
        df[f'rolling_error_std_{window}'] = df['error_rate'] * 0.1
    
    df['packet_count_zscore'] = 0
    df['bytes_sent_zscore'] = 0
    
    # Prepare data
    print("[3/4] Training Random Forest model...")
    feature_cols = [col for col in df.columns if col != 'threat_type']
    X = df[feature_cols].values
    
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['threat_type'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    accuracy = model.score(X_test_scaled, y_test)
    print(f"✓ Model trained! Accuracy: {accuracy*100:.2f}%")
    
    # Save everything
    print("[4/4] Saving models...")
    joblib.dump(model, 'model_advanced_rf.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    print("✓ All models saved successfully!")
    print("\nSaved files:")
    print("  - model_advanced_rf.pkl")
    print("  - scaler.pkl")
    print("  - label_encoder.pkl")
    
    return True

def main():
    """Main setup function"""
    
    # Check if models exist
    if check_existing_models():
        print("\n✓ Models already exist. Ready to run web app!")
        print("\nTo start the web application:")
        print("  python app.py")
        return
    
    # Train quick model
    success = quick_train_model()
    
    if success:
        print("\n" + "="*80)
        print(" "*25 + "SETUP COMPLETE!")
        print("="*80)
        print("\nYou can now run the web application:")
        print("  python app.py")
        print("\nThen open: http://localhost:5000")
        print("\nFor better accuracy, train the full model:")
        print("  python advanced_threat_system.py")
        print("="*80)

if __name__ == "__main__":
    main()
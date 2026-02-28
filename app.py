"""
Real-Time Threat Prediction Web Application
Flask-based web interface for live threat detection

Features:
- Real-time prediction interface
- Manual input or batch upload
- Live visualization
- Threat probability scores
- Interactive dashboard

Run: python app.py
Access: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime
import json

app = Flask(__name__)

# Global variables for models
model = None
scaler = None
label_encoder = None
feature_names = None

def load_models():
    """Load trained models"""
    global model, scaler, label_encoder, feature_names
    
    print("Loading models...")
    
    try:
        # Try to load the best model (Stacking Ensemble)
        if os.path.exists('model_stacking_ensemble.pkl'):
            model = joblib.load('model_stacking_ensemble.pkl')
            print("✓ Loaded Stacking Ensemble model")
        elif os.path.exists('model_advanced_rf.pkl'):
            model = joblib.load('model_advanced_rf.pkl')
            print("✓ Loaded Random Forest model")
        else:
            print("⚠ No trained model found. Please train models first.")
            return False
        
        # Load scaler and encoder if available
        if os.path.exists('scaler.pkl'):
            scaler = joblib.load('scaler.pkl')
        if os.path.exists('label_encoder.pkl'):
            label_encoder = joblib.load('label_encoder.pkl')
        
        # Define feature names (must match training)
        feature_names = [
            'port', 'packet_size', 'connection_duration', 'packet_count',
            'bytes_sent', 'bytes_received', 'request_frequency', 'error_rate',
            'anomaly_score', 'protocol_encoded', 'flags_encoded', 'hour',
            'day_of_week', 'bytes_ratio', 'packets_per_second', 'avg_packet_size',
            'traffic_intensity', 'error_anomaly_product', 'entropy', 'ttl',
            'is_business_hours', 'rolling_packet_mean_5', 'rolling_anomaly_mean_5',
            'rolling_error_std_5', 'rolling_packet_mean_10', 'rolling_anomaly_mean_10',
            'rolling_error_std_10', 'rolling_packet_mean_20', 'rolling_anomaly_mean_20',
            'rolling_error_std_20', 'packet_count_zscore', 'bytes_sent_zscore',
            'port_risk_score', 'entropy_weighted'
        ]
        
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def predict_threat(input_data):
    """Make prediction on input data"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0
        
        # Select features in correct order
        X = df[feature_names].values
        
        # Scale if scaler is available
        if scaler:
            X = scaler.transform(X)
        
        # Predict
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        
        # Get threat type
        if label_encoder:
            threat_type = label_encoder.inverse_transform([prediction])[0]
        else:
            threat_types = ['Normal', 'DDoS', 'Intrusion', 'Malware', 'Zero-Day']
            threat_type = threat_types[prediction]
        
        # Get probability scores for all classes
        threat_types = ['Normal', 'DDoS', 'Intrusion', 'Malware', 'Zero-Day']
        prob_dict = {threat_types[i]: float(probabilities[i]) * 100 for i in range(len(probabilities))}
        
        return {
            'prediction': threat_type,
            'confidence': float(max(probabilities)) * 100,
            'probabilities': prob_dict,
            'is_threat': threat_type != 'Normal',
            'risk_level': get_risk_level(threat_type, max(probabilities))
        }
    except Exception as e:
        return {'error': str(e)}

def get_risk_level(threat_type, confidence):
    """Determine risk level"""
    if threat_type == 'Normal':
        return 'Low'
    elif confidence > 0.9:
        return 'Critical'
    elif confidence > 0.75:
        return 'High'
    elif confidence > 0.6:
        return 'Medium'
    else:
        return 'Low'

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        # Extract features from input
        input_data = {
            'port': float(data.get('port', 80)),
            'packet_size': float(data.get('packet_size', 512)),
            'connection_duration': float(data.get('connection_duration', 5)),
            'packet_count': float(data.get('packet_count', 50)),
            'bytes_sent': float(data.get('bytes_sent', 2048)),
            'bytes_received': float(data.get('bytes_received', 4096)),
            'request_frequency': float(data.get('request_frequency', 10)),
            'error_rate': float(data.get('error_rate', 0.01)),
            'anomaly_score': float(data.get('anomaly_score', 0.2)),
            'entropy': float(data.get('entropy', 0.8)),
            'ttl': float(data.get('ttl', 64)),
        }
        
        # Calculate derived features
        hour = datetime.now().hour
        input_data['hour'] = hour
        input_data['day_of_week'] = datetime.now().weekday()
        input_data['is_business_hours'] = 1 if 9 <= hour <= 17 else 0
        input_data['bytes_ratio'] = input_data['bytes_sent'] / (input_data['bytes_received'] + 1)
        input_data['packets_per_second'] = input_data['packet_count'] / (input_data['connection_duration'] + 0.1)
        input_data['avg_packet_size'] = (input_data['bytes_sent'] + input_data['bytes_received']) / (input_data['packet_count'] + 1)
        input_data['traffic_intensity'] = (input_data['packet_count'] * input_data['request_frequency']) / 100
        input_data['error_anomaly_product'] = input_data['error_rate'] * input_data['anomaly_score']
        input_data['entropy_weighted'] = input_data['entropy'] * input_data['anomaly_score']
        
        # Protocol encoding (simplified)
        input_data['protocol_encoded'] = data.get('protocol_encoded', 0)
        input_data['flags_encoded'] = data.get('flags_encoded', 0)
        
        # Port risk scoring
        high_risk_ports = [22, 23, 3389, 445, 1337, 4444, 6667, 8080]
        input_data['port_risk_score'] = 1.0 if input_data['port'] in high_risk_ports else 0.3
        
        # Rolling features (use current values as approximation)
        for window in [5, 10, 20]:
            input_data[f'rolling_packet_mean_{window}'] = input_data['packet_count']
            input_data[f'rolling_anomaly_mean_{window}'] = input_data['anomaly_score']
            input_data[f'rolling_error_std_{window}'] = input_data['error_rate'] * 0.1
        
        # Z-scores (normalized)
        input_data['packet_count_zscore'] = 0
        input_data['bytes_sent_zscore'] = 0
        
        # Make prediction
        result = predict_threat(input_data)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction from CSV"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        df = pd.read_csv(file)
        
        results = []
        for _, row in df.iterrows():
            result = predict_threat(row.to_dict())
            results.append(result)
        
        return jsonify({'predictions': results, 'count': len(results)})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Create templates directory and HTML file
def create_templates():
    """Create HTML template for web interface"""
    os.makedirs('templates', exist_ok=True)
    
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Real-Time Threat Prediction</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            min-height: 100vh;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
        }

        header {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 30px;
            text-align: center;
        }

        h1 {
            color: #667eea;
            font-size: 2.5em;
            margin-bottom: 10px;
        }

        .main-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 30px;
        }

        .card {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .card h2 {
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.8em;
        }

        .form-group {
            margin-bottom: 20px;
        }

        label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: bold;
        }

        input[type="number"], select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: border 0.3s;
        }

        input[type="number"]:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }

        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 30px;
            border: none;
            border-radius: 8px;
            font-size: 1.1em;
            font-weight: bold;
            cursor: pointer;
            width: 100%;
            transition: transform 0.3s;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(0,0,0,0.3);
        }

        .btn:active {
            transform: translateY(0);
        }

        .result-card {
            background: white;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            display: none;
        }

        .result-card.show {
            display: block;
            animation: slideIn 0.5s ease;
        }

        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .threat-badge {
            display: inline-block;
            padding: 10px 20px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 1.2em;
            margin: 15px 0;
        }

        .threat-normal {
            background: #d4edda;
            color: #155724;
        }

        .threat-ddos {
            background: #f8d7da;
            color: #721c24;
        }

        .threat-intrusion {
            background: #fff3cd;
            color: #856404;
        }

        .threat-malware {
            background: #f5c6cb;
            color: #721c24;
        }

        .threat-zeroday {
            background: #d6d8db;
            color: #383d41;
        }

        .confidence-bar {
            width: 100%;
            height: 30px;
            background: #e0e0e0;
            border-radius: 15px;
            overflow: hidden;
            margin: 15px 0;
        }

        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 1s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
        }

        .risk-indicator {
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            font-weight: bold;
            margin-left: 10px;
        }

        .risk-low {
            background: #d4edda;
            color: #155724;
        }

        .risk-medium {
            background: #fff3cd;
            color: #856404;
        }

        .risk-high {
            background: #f8d7da;
            color: #721c24;
        }

        .risk-critical {
            background: #f5c6cb;
            color: #721c24;
            animation: pulse 1.5s infinite;
        }

        @keyframes pulse {
            0%, 100% {
                opacity: 1;
            }
            50% {
                opacity: 0.7;
            }
        }

        .prob-list {
            list-style: none;
            margin-top: 20px;
        }

        .prob-item {
            padding: 10px;
            margin: 10px 0;
            background: #f8f9fa;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .prob-bar {
            width: 60%;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
        }

        .prob-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.8s ease;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .loading.show {
            display: block;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .quick-presets {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-bottom: 20px;
        }

        .preset-btn {
            padding: 10px;
            background: #f8f9fa;
            border: 2px solid #667eea;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s;
            font-weight: bold;
            color: #667eea;
        }

        .preset-btn:hover {
            background: #667eea;
            color: white;
        }

        @media (max-width: 768px) {
            .main-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🛡️ Real-Time Threat Prediction</h1>
            <p>AI-Powered Cloud Security Analytics</p>
        </header>

        <div class="main-grid">
            <div class="card">
                <h2>📊 Network Traffic Input</h2>
                
                <div class="quick-presets">
                    <button class="preset-btn" onclick="loadPreset('normal')">Normal Traffic</button>
                    <button class="preset-btn" onclick="loadPreset('ddos')">DDoS Attack</button>
                    <button class="preset-btn" onclick="loadPreset('intrusion')">Intrusion</button>
                    <button class="preset-btn" onclick="loadPreset('malware')">Malware</button>
                </div>

                <form id="predictionForm">
                    <div class="form-group">
                        <label>Port Number:</label>
                        <input type="number" id="port" value="80" min="1" max="65535" required>
                    </div>

                    <div class="form-group">
                        <label>Packet Size (bytes):</label>
                        <input type="number" id="packet_size" value="512" min="1" required>
                    </div>

                    <div class="form-group">
                        <label>Connection Duration (seconds):</label>
                        <input type="number" id="connection_duration" value="5" step="0.1" min="0" required>
                    </div>

                    <div class="form-group">
                        <label>Packet Count:</label>
                        <input type="number" id="packet_count" value="50" min="1" required>
                    </div>

                    <div class="form-group">
                        <label>Bytes Sent:</label>
                        <input type="number" id="bytes_sent" value="2048" min="0" required>
                    </div>

                    <div class="form-group">
                        <label>Bytes Received:</label>
                        <input type="number" id="bytes_received" value="4096" min="0" required>
                    </div>

                    <div class="form-group">
                        <label>Request Frequency:</label>
                        <input type="number" id="request_frequency" value="10" step="0.1" min="0" required>
                    </div>

                    <div class="form-group">
                        <label>Error Rate (0-1):</label>
                        <input type="number" id="error_rate" value="0.01" step="0.01" min="0" max="1" required>
                    </div>

                    <div class="form-group">
                        <label>Anomaly Score (0-1):</label>
                        <input type="number" id="anomaly_score" value="0.2" step="0.01" min="0" max="1" required>
                    </div>

                    <div class="form-group">
                        <label>Entropy (0-1):</label>
                        <input type="number" id="entropy" value="0.8" step="0.01" min="0" max="1" required>
                    </div>

                    <div class="form-group">
                        <label>TTL:</label>
                        <input type="number" id="ttl" value="64" min="1" max="255" required>
                    </div>

                    <button type="submit" class="btn">🔍 Analyze Threat</button>
                </form>
            </div>

            <div class="card">
                <h2>📈 Prediction Results</h2>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Analyzing threat patterns...</p>
                </div>

                <div class="result-card" id="results">
                    <h3>Threat Classification</h3>
                    <div id="threatBadge"></div>
                    <div id="riskIndicator"></div>

                    <h3 style="margin-top: 25px;">Confidence Level</h3>
                    <div class="confidence-bar">
                        <div class="confidence-fill" id="confidenceBar">0%</div>
                    </div>

                    <h3 style="margin-top: 25px;">Probability Distribution</h3>
                    <ul class="prob-list" id="probList"></ul>

                    <div style="margin-top: 30px; padding: 15px; background: #f8f9fa; border-radius: 8px;">
                        <strong>Timestamp:</strong> <span id="timestamp"></span>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const presets = {
            normal: {
                port: 80,
                packet_size: 512,
                connection_duration: 5,
                packet_count: 50,
                bytes_sent: 2048,
                bytes_received: 4096,
                request_frequency: 10,
                error_rate: 0.01,
                anomaly_score: 0.2,
                entropy: 0.8,
                ttl: 64
            },
            ddos: {
                port: 80,
                packet_size: 64,
                connection_duration: 0.5,
                packet_count: 2000,
                bytes_sent: 100,
                bytes_received: 50,
                request_frequency: 500,
                error_rate: 0.6,
                anomaly_score: 0.9,
                entropy: 0.3,
                ttl: 20
            },
            intrusion: {
                port: 22,
                packet_size: 256,
                connection_duration: 15,
                packet_count: 300,
                bytes_sent: 1024,
                bytes_received: 512,
                request_frequency: 30,
                error_rate: 0.3,
                anomaly_score: 0.75,
                entropy: 0.6,
                ttl: 60
            },
            malware: {
                port: 4444,
                packet_size: 1024,
                connection_duration: 20,
                packet_count: 200,
                bytes_sent: 8192,
                bytes_received: 4096,
                request_frequency: 25,
                error_rate: 0.2,
                anomaly_score: 0.85,
                entropy: 0.9,
                ttl: 80
            }
        };

        function loadPreset(type) {
            const preset = presets[type];
            for (let key in preset) {
                document.getElementById(key).value = preset[key];
            }
        }

        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            // Show loading
            document.getElementById('loading').classList.add('show');
            document.getElementById('results').classList.remove('show');

            // Collect form data
            const formData = {
                port: parseFloat(document.getElementById('port').value),
                packet_size: parseFloat(document.getElementById('packet_size').value),
                connection_duration: parseFloat(document.getElementById('connection_duration').value),
                packet_count: parseFloat(document.getElementById('packet_count').value),
                bytes_sent: parseFloat(document.getElementById('bytes_sent').value),
                bytes_received: parseFloat(document.getElementById('bytes_received').value),
                request_frequency: parseFloat(document.getElementById('request_frequency').value),
                error_rate: parseFloat(document.getElementById('error_rate').value),
                anomaly_score: parseFloat(document.getElementById('anomaly_score').value),
                entropy: parseFloat(document.getElementById('entropy').value),
                ttl: parseFloat(document.getElementById('ttl').value)
            };

            try {
                // Make prediction
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(formData)
                });

                const result = await response.json();

                // Hide loading
                document.getElementById('loading').classList.remove('show');

                if (result.error) {
                    alert('Error: ' + result.error);
                    return;
                }

                // Display results
                displayResults(result);
            } catch (error) {
                document.getElementById('loading').classList.remove('show');
                alert('Error making prediction: ' + error);
            }
        });

        function displayResults(result) {
            // Show results card
            document.getElementById('results').classList.add('show');

            // Threat badge
            const threatClass = result.prediction.toLowerCase().replace('-', '');
            document.getElementById('threatBadge').innerHTML = 
                `<span class="threat-badge threat-${threatClass}">${result.prediction}</span>`;

            // Risk indicator
            const riskClass = result.risk_level.toLowerCase();
            document.getElementById('riskIndicator').innerHTML = 
                `<span class="risk-indicator risk-${riskClass}">Risk: ${result.risk_level}</span>`;

            // Confidence bar
            const confidence = result.confidence.toFixed(2);
            document.getElementById('confidenceBar').style.width = confidence + '%';
            document.getElementById('confidenceBar').textContent = confidence + '%';

            // Probability list
            const probList = document.getElementById('probList');
            probList.innerHTML = '';
            for (let threat in result.probabilities) {
                const prob = result.probabilities[threat].toFixed(2);
                probList.innerHTML += `
                    <li class="prob-item">
                        <strong>${threat}:</strong>
                        <div class="prob-bar">
                            <div class="prob-bar-fill" style="width: ${prob}%"></div>
                        </div>
                        <span>${prob}%</span>
                    </li>
                `;
            }

            // Timestamp
            document.getElementById('timestamp').textContent = new Date().toLocaleString();
        }
    </script>
</body>
</html>'''
    
    with open('templates/index.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("✓ HTML template created")

if __name__ == '__main__':
    print("="*80)
    print(" "*15 + "REAL-TIME THREAT PREDICTION WEB APPLICATION")
    print("="*80)
    
    # Create templates
    create_templates()
    
    # Load models
    if not load_models():
        print("\n⚠ WARNING: Models not loaded. Please train models first by running:")
        print("   python advanced_threat_system.py")
        print("\nYou can still run the web app, but predictions won't work.\n")
    
    print("\n" + "="*80)
    print("Starting web server...")
    print("Access the application at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("="*80 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
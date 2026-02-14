from flask import Flask, render_template, jsonify, request
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Ensure static folder exists
app.static_folder = 'static'

# Load and process data
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data/CloudWatch_Traffic_Web_Attack.csv')

def load_and_process_data():
    """Load and process the cybersecurity data"""
    df = pd.read_csv(DATA_PATH)
    
    # Data cleaning
    df_unique = df.drop_duplicates()
    df_unique['creation_time'] = pd.to_datetime(df_unique['creation_time'])
    df_unique['end_time'] = pd.to_datetime(df_unique['end_time'])
    df_unique['time'] = pd.to_datetime(df_unique['time'])
    df_unique['src_ip_country_code'] = df_unique['src_ip_country_code'].str.upper()
    
    # Feature engineering
    df_unique['session_duration'] = (df_unique['end_time'] - df_unique['creation_time']).dt.total_seconds()
    df_unique['avg_packet_size'] = (df_unique['bytes_in'] + df_unique['bytes_out']) / df_unique['session_duration']
    
    return df_unique

def detect_anomalies(df):
    """Detect anomalies using Isolation Forest"""
    features = df[['bytes_in', 'bytes_out', 'session_duration', 'avg_packet_size']].fillna(0)
    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly'] = model.fit_predict(features)
    df['anomaly'] = df['anomaly'].map({-1: 'Suspicious', 1: 'Normal'})
    return df

def train_classification_model(df):
    """Train Random Forest classifier"""
    df['duration_seconds'] = (df['end_time'] - df['creation_time']).dt.total_seconds()
    scaler = StandardScaler()
    X = df[['bytes_in', 'bytes_out', 'duration_seconds']].fillna(0)
    y = (df['detection_types'] == 'waf_rule').astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train_scaled, y_train)
    y_pred = rf_classifier.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    return accuracy, report

# Store processed data in memory
processed_data = None

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    """API endpoint to get processed data"""
    global processed_data
    if processed_data is None:
        processed_data = load_and_process_data()
        processed_data = detect_anomalies(processed_data)
    
    # Convert to dict for JSON response
    data_dict = processed_data.to_dict(orient='records')
    
    # Convert datetime objects to strings
    for record in data_dict:
        for key, value in record.items():
            if pd.notna(value) and hasattr(value, 'isoformat'):
                record[key] = value.isoformat()
    
    return jsonify(data_dict)

@app.route('/api/stats')
def get_stats():
    """API endpoint to get statistics"""
    global processed_data
    if processed_data is None:
        processed_data = load_and_process_data()
        processed_data = detect_anomalies(processed_data)
    
    # Calculate statistics
    total_records = len(processed_data)
    suspicious_count = len(processed_data[processed_data['anomaly'] == 'Suspicious'])
    normal_count = len(processed_data[processed_data['anomaly'] == 'Normal'])
    
    # Country distribution
    country_dist = processed_data['src_ip_country_code'].value_counts().to_dict()
    
    # Protocol distribution
    protocol_dist = processed_data['protocol'].value_counts().to_dict()
    
    # Detection types
    detection_dist = processed_data['detection_types'].value_counts().to_dict()
    
    # Bytes statistics
    bytes_in_stats = {
        'mean': float(processed_data['bytes_in'].mean()),
        'max': float(processed_data['bytes_in'].max()),
        'min': float(processed_data['bytes_in'].min())
    }
    bytes_out_stats = {
        'mean': float(processed_data['bytes_out'].mean()),
        'max': float(processed_data['bytes_out'].max()),
        'min': float(processed_data['bytes_out'].min())
    }
    
    return jsonify({
        'total_records': total_records,
        'suspicious_count': suspicious_count,
        'normal_count': normal_count,
        'suspicious_percentage': round(suspicious_count / total_records * 100, 2),
        'country_distribution': country_dist,
        'protocol_distribution': protocol_dist,
        'detection_distribution': detection_dist,
        'bytes_in_stats': bytes_in_stats,
        'bytes_out_stats': bytes_out_stats
    })

@app.route('/api/model')
def get_model_results():
    """API endpoint to get model training results"""
    global processed_data
    if processed_data is None:
        processed_data = load_and_process_data()
        processed_data = detect_anomalies(processed_data)
    
    accuracy, report = train_classification_model(processed_data)
    
    return jsonify({
        'accuracy': accuracy,
        'classification_report': report
    })

@app.route('/api/anomalies')
def get_anomalies():
    """API endpoint to get anomaly data"""
    global processed_data
    if processed_data is None:
        processed_data = load_and_process_data()
        processed_data = detect_anomalies(processed_data)
    
    anomalies = processed_data[processed_data['anomaly'] == 'Suspicious']
    
    # Convert to dict
    anomalies_dict = anomalies.to_dict(orient='records')
    for record in anomalies_dict:
        for key, value in record.items():
            if pd.notna(value) and hasattr(value, 'isoformat'):
                record[key] = value.isoformat()
    
    return jsonify(anomalies_dict)

@app.route('/dashboard')
def dashboard():
    """Dashboard page"""
    return render_template('dashboard.html')

@app.route('/analysis')
def analysis():
    """Analysis page"""
    return render_template('analysis.html')

@app.route('/threats')
def threats():
    """Threats page"""
    return render_template('threats.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)

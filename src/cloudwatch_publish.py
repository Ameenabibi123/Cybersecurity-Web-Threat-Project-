import boto3
import pandas as pd
import os
from datetime import datetime

def publish_metrics_to_cloudwatch(df, namespace='Cybersecurity/ThreatDetection'):
    """
    Publish key cybersecurity metrics to AWS CloudWatch for dashboard visualization.
    """
    cloudwatch = boto3.client('cloudwatch')
    timestamp = datetime.utcnow()

    # Calculate key metrics
    total_records = len(df)
    suspicious_count = len(df[df['anomaly'] == 'Suspicious'])
    normal_count = len(df[df['anomaly'] == 'Normal'])
    unique_countries = df['src_ip_country_code'].nunique()
    unique_protocols = df['protocol'].nunique()

    # Protocol distribution
    protocol_counts = df['protocol'].value_counts()

    # Country distribution
    country_counts = df['src_ip_country_code'].value_counts()

    # Port analysis
    port_counts = df['dst_port'].value_counts()

    # Publish main metrics
    metric_data = [
        {
            'MetricName': 'TotalRecords',
            'Value': total_records,
            'Unit': 'Count',
            'Timestamp': timestamp
        },
        {
            'MetricName': 'SuspiciousTraffic',
            'Value': suspicious_count,
            'Unit': 'Count',
            'Timestamp': timestamp
        },
        {
            'MetricName': 'NormalTraffic',
            'Value': normal_count,
            'Unit': 'Count',
            'Timestamp': timestamp
        },
        {
            'MetricName': 'UniqueCountries',
            'Value': unique_countries,
            'Unit': 'Count',
            'Timestamp': timestamp
        },
        {
            'MetricName': 'UniqueProtocols',
            'Value': unique_protocols,
            'Unit': 'Count',
            'Timestamp': timestamp
        }
    ]

    # Add protocol metrics
    for protocol, count in protocol_counts.items():
        metric_data.append({
            'MetricName': 'ProtocolCount',
            'Dimensions': [{'Name': 'Protocol', 'Value': protocol}],
            'Value': count,
            'Unit': 'Count',
            'Timestamp': timestamp
        })

    # Add country metrics
    for country, count in country_counts.head(10).items():  # Top 10 countries
        metric_data.append({
            'MetricName': 'CountryTraffic',
            'Dimensions': [{'Name': 'Country', 'Value': country}],
            'Value': count,
            'Unit': 'Count',
            'Timestamp': timestamp
        })

    # Add port metrics
    for port, count in port_counts.head(10).items():  # Top 10 ports
        metric_data.append({
            'MetricName': 'PortActivity',
            'Dimensions': [{'Name': 'Port', 'Value': str(port)}],
            'Value': count,
            'Unit': 'Count',
            'Timestamp': timestamp
        })

    # Publish in batches (CloudWatch limit is 20 metrics per request)
    for i in range(0, len(metric_data), 20):
        batch = metric_data[i:i+20]
        response = cloudwatch.put_metric_data(
            Namespace=namespace,
            MetricData=batch
        )
        print(f"Published batch {i//20 + 1} of metrics to CloudWatch")

    return response

def create_cloudwatch_dashboard(df):
    """
    Create a CloudWatch dashboard for cybersecurity metrics visualization.
    """
    cloudwatch = boto3.client('cloudwatch')

    dashboard_body = {
        "widgets": [
            {
                "type": "metric",
                "x": 0,
                "y": 0,
                "width": 12,
                "height": 6,
                "properties": {
                    "metrics": [
                        ["Cybersecurity/ThreatDetection", "TotalRecords"],
                        [".", "SuspiciousTraffic"],
                        [".", "NormalTraffic"]
                    ],
                    "view": "timeSeries",
                    "stacked": False,
                    "region": "us-east-1",
                    "title": "Traffic Overview",
                    "period": 300
                }
            },
            {
                "type": "metric",
                "x": 12,
                "y": 0,
                "width": 12,
                "height": 6,
                "properties": {
                    "metrics": [
                        ["Cybersecurity/ThreatDetection", "ProtocolCount", "Protocol", "tcp"],
                        [".", ".", "Protocol", "udp"],
                        [".", ".", "Protocol", "http"],
                        [".", ".", "Protocol", "https"]
                    ],
                    "view": "pie",
                    "region": "us-east-1",
                    "title": "Protocol Distribution",
                    "period": 300
                }
            },
            {
                "type": "metric",
                "x": 0,
                "y": 6,
                "width": 12,
                "height": 6,
                "properties": {
                    "metrics": [
                        ["Cybersecurity/ThreatDetection", "CountryTraffic", "Country", "US"],
                        [".", ".", "Country", "CN"],
                        [".", ".", "Country", "RU"],
                        [".", ".", "Country", "IN"],
                        [".", ".", "Country", "BR"]
                    ],
                    "view": "bar",
                    "region": "us-east-1",
                    "title": "Top Countries by Traffic",
                    "period": 300
                }
            },
            {
                "type": "metric",
                "x": 12,
                "y": 6,
                "width": 12,
                "height": 6,
                "properties": {
                    "metrics": [
                        ["Cybersecurity/ThreatDetection", "PortActivity", "Port", "80"],
                        [".", ".", "Port", "443"],
                        [".", ".", "Port", "22"],
                        [".", ".", "Port", "3389"]
                    ],
                    "view": "timeSeries",
                    "region": "us-east-1",
                    "title": "Port Activity Monitoring",
                    "period": 300
                }
            }
        ]
    }

    import json
    dashboard_json = json.dumps(dashboard_body)

    response = cloudwatch.put_dashboard(
        DashboardName='Cybersecurity-Threat-Detection',
        DashboardBody=dashboard_json
    )

    print("Created CloudWatch dashboard: Cybersecurity-Threat-Detection")
    return response

if __name__ == "__main__":
    # Load the processed data
    data_path = os.path.join(os.path.dirname(__file__), "../data/CloudWatch_Traffic_Web_Attack.csv")
    df = pd.read_csv(data_path)

    # Basic preprocessing (same as main.py)
    df_unique = df.drop_duplicates()
    df_unique['creation_time'] = pd.to_datetime(df_unique['creation_time'])
    df_unique['end_time'] = pd.to_datetime(df_unique['end_time'])
    df_unique['time'] = pd.to_datetime(df_unique['time'])
    df_unique['src_ip_country_code'] = df_unique['src_ip_country_code'].str.upper()
    df = df_unique.copy()

    # Add anomaly detection (simplified)
    from sklearn.ensemble import IsolationForest
    features = df[['bytes_in', 'bytes_out']]
    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly'] = model.fit_predict(features)
    df['anomaly'] = df['anomaly'].map({-1: 'Suspicious', 1: 'Normal'})

    # Publish metrics
    publish_metrics_to_cloudwatch(df)

    # Create dashboard
    create_cloudwatch_dashboard(df)

    print("Cybersecurity metrics published to CloudWatch. View dashboard at:")
    print("https://console.aws.amazon.com/cloudwatch/home?region=us-east-1#dashboards:name=Cybersecurity-Threat-Detection")

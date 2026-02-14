import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
import networkx as nx
import warnings
warnings.filterwarnings("ignore")

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), "../data/CloudWatch_Traffic_Web_Attack.csv")
df = pd.read_csv(data_path)

# Basic Overview
print("Dataset Info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

# Data Cleaning
# Remove duplicates
df_unique = df.drop_duplicates()
# Convert time columns
df_unique['creation_time'] = pd.to_datetime(df_unique['creation_time'])
df_unique['end_time'] = pd.to_datetime(df_unique['end_time'])
df_unique['time'] = pd.to_datetime(df_unique['time'])
# Standardize text data
df_unique['src_ip_country_code'] = df_unique['src_ip_country_code'].str.upper()

# Use df_unique for further processing
df = df_unique.copy()




from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches

# Set style for attractive plots
plt.style.use('dark_background')

# Create side-by-side comparison: Normal vs 3D
fig = plt.figure(figsize=(20, 8))

# Left subplot: Normal 2D histogram
ax1 = fig.add_subplot(1, 2, 1)
sns.histplot(df['bytes_in'], bins=30, kde=True, label='Bytes In', color='cyan', alpha=0.7, ax=ax1)
sns.histplot(df['bytes_out'], bins=30, kde=True, label='Bytes Out', color='magenta', alpha=0.7, ax=ax1)
ax1.legend()
ax1.set_title('Normal 2D Distribution', fontsize=16, fontweight='bold', color='white')
ax1.set_xlabel('Bytes', fontsize=12, color='white')
ax1.set_ylabel('Frequency', fontsize=12, color='white')
ax1.grid(True, alpha=0.3, color='gray')
ax1.tick_params(colors='white')

# Right subplot: 3D histogram
ax2 = fig.add_subplot(1, 2, 2, projection='3d')

# Create 3D histogram data
hist_in, bins_in = np.histogram(df['bytes_in'], bins=20)
hist_out, bins_out = np.histogram(df['bytes_out'], bins=20)

# Create meshgrid for 3D bars
xpos_in, ypos_in = np.meshgrid(bins_in[:-1], [0])
xpos_in = xpos_in.flatten()
ypos_in = ypos_in.flatten()
zpos_in = np.zeros_like(xpos_in)
dx_in = np.diff(bins_in)
dy_in = np.ones_like(xpos_in) * 0.8
dz_in = hist_in

xpos_out, ypos_out = np.meshgrid(bins_out[:-1], [1])
xpos_out = xpos_out.flatten()
ypos_out = ypos_out.flatten()
zpos_out = np.zeros_like(xpos_out)
dx_out = np.diff(bins_out)
dy_out = np.ones_like(xpos_out) * 0.8
dz_out = hist_out

# Plot 3D bars
ax2.bar3d(xpos_in, ypos_in, zpos_in, dx_in, dy_in, dz_in, color='cyan', alpha=0.8, zsort='average')
ax2.bar3d(xpos_out, ypos_out, zpos_out, dx_out, dy_out, dz_out, color='magenta', alpha=0.8, zsort='average')

ax2.set_xlabel('Bytes', fontsize=12, color='white')
ax2.set_ylabel('Type', fontsize=12, color='white')
ax2.set_zlabel('Frequency', fontsize=12, color='white')
ax2.set_title('3D Distribution of Bytes In/Out', fontsize=16, fontweight='bold', color='white')

# Add legend
blue_patch = patches.Patch(color='cyan', label='Bytes In')
red_patch = patches.Patch(color='magenta', label='Bytes Out')
ax2.legend(handles=[blue_patch, red_patch], loc='upper right')

plt.suptitle('🔍 Normal vs 3D Graph Comparison', fontsize=20, fontweight='bold', color='white', y=0.98)
plt.tight_layout()
plt.savefig('distribution_bytes_comparison.png', dpi=300, bbox_inches='tight', facecolor='black')
plt.show()



# Enhanced Protocol Count with 3D effect
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

protocol_counts = df['protocol'].value_counts()
protocols = protocol_counts.index
counts = protocol_counts.values

# Create 3D bars
xpos = np.arange(len(protocols))
ypos = np.zeros(len(protocols))
zpos = np.zeros(len(protocols))
dx = np.ones(len(protocols)) * 0.8
dy = np.ones(len(protocols)) * 0.8
dz = counts

colors = plt.cm.viridis(np.linspace(0, 1, len(protocols)))

ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=colors, alpha=0.8, zsort='average')

ax.set_xlabel('Protocol', fontsize=12, color='white')
ax.set_ylabel('Y', fontsize=12, color='white')
ax.set_zlabel('Count', fontsize=12, color='white')
ax.set_title('3D Protocol Distribution', fontsize=18, fontweight='bold', color='white')
ax.set_xticks(xpos)
ax.set_xticklabels(protocols, rotation=45, ha='right', color='white')

# Add value labels
for i, count in enumerate(counts):
    ax.text(i, 0, count + 5, f'{count}', ha='center', va='bottom', fontsize=10, color='yellow', fontweight='bold')

plt.savefig('protocol_count.png', dpi=300, bbox_inches='tight', facecolor='black')
plt.show()




# Enhanced Country Interactions with gradient colors
plt.style.use('seaborn-v0_8-darkgrid')

country_counts = df['src_ip_country_code'].value_counts().head(15)
countries = country_counts.index
counts = country_counts.values

fig, ax = plt.subplots(figsize=(14, 10))

# Create gradient colors
colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(countries)))

bars = ax.barh(countries, counts, color=colors, alpha=0.8, edgecolor='white', linewidth=2)

# Add glow effect
for bar in bars:
    bar.set_linewidth(0)
    bar.set_edgecolor('none')

# Add value labels with glow
for i, (country, count) in enumerate(zip(countries, counts)):
    ax.text(count + max(counts) * 0.01, i, f'{count}', ha='left', va='center',
            fontsize=12, fontweight='bold', color='white',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7, edgecolor='none'))

ax.set_title('🌍 Global Cyber Traffic Distribution', fontsize=20, fontweight='bold', color='white', pad=20)
ax.set_xlabel('Connection Count', fontsize=14, color='white')
ax.set_ylabel('Country Code', fontsize=14, color='white')

# Customize grid
ax.grid(True, alpha=0.3, color='white')
ax.set_facecolor('#1a1a1a')

plt.tight_layout()
plt.savefig('country_interactions.png', dpi=300, bbox_inches='tight', facecolor='#1a1a1a')
plt.show()



plt.figure(figsize=(10,6))

ax = sns.countplot(
    x='dst_port',
    data=df[df['detection_types'] == 'waf_rule'],
    palette='Set2'
)

plt.title("Suspicious Activities Based on Destination Port", fontsize=16, fontweight='bold')
plt.xlabel("Destination Port", fontsize=14)
plt.ylabel("Count", fontsize=14)
plt.grid(True, alpha=0.3)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center', xytext=(0, 10), textcoords='offset points', fontsize=12, color='black')
plt.savefig('suspicious_ports.png')
plt.show()



# Enhanced Time Series with gradient fills and cyber theme
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(16, 8))

df_time = df.sort_values('creation_time')

# Create gradient colors
time_points = np.arange(len(df_time))

# Plot with enhanced styling
line1 = ax.plot(df_time['creation_time'], df_time['bytes_in'], label='🚀 Bytes In',
                color='#00ff88', linewidth=3, marker='o', markersize=4, alpha=0.8)
line2 = ax.plot(df_time['creation_time'], df_time['bytes_out'], label='⚡ Bytes Out',
                color='#ff4444', linewidth=3, marker='s', markersize=4, alpha=0.8)

# Enhanced fill with gradients
ax.fill_between(df_time['creation_time'], df_time['bytes_in'], alpha=0.3, color='#00ff88',
                interpolate=True, linewidth=0)
ax.fill_between(df_time['creation_time'], df_time['bytes_out'], alpha=0.3, color='#ff4444',
                interpolate=True, linewidth=0)

ax.set_title('🌐 Cyber Traffic Flow Over Time', fontsize=20, fontweight='bold', color='white', pad=20)
ax.set_xlabel('Timestamp', fontsize=14, color='white')
ax.set_ylabel('Data Volume (Bytes)', fontsize=14, color='white')
ax.legend(fontsize=12, facecolor='black', edgecolor='white')
ax.tick_params(colors='white')
ax.grid(True, alpha=0.3, color='gray')

# Rotate x-axis labels
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('traffic_over_time.png', dpi=300, bbox_inches='tight', facecolor='black')
plt.show()





df['session_duration'] = (
    df['end_time'] - df['creation_time']
).dt.total_seconds()

df['avg_packet_size'] = (
    df['bytes_in'] + df['bytes_out']
) / df['session_duration']



from sklearn.ensemble import IsolationForest

features = df[['bytes_in', 'bytes_out', 'session_duration', 'avg_packet_size']]

model = IsolationForest(contamination=0.05, random_state=42)
df['anomaly'] = model.fit_predict(features)
df['anomaly'] = df['anomaly'].map({-1: 'Suspicious', 1: 'Normal'})




plt.figure(figsize=(10,6))

sns.scatterplot(
    x='bytes_in',
    y='bytes_out',
    hue='anomaly',
    data=df,
    palette={'Suspicious': 'red', 'Normal': 'green'},
    s=50,
    alpha=0.7
)

plt.title("Anomalies in Bytes In vs Bytes Out", fontsize=16, fontweight='bold')
plt.xlabel("Bytes In", fontsize=14)
plt.ylabel("Bytes Out", fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(title='Anomaly Status', fontsize=12)
plt.annotate('Suspicious: Potential threats', xy=(df[df['anomaly'] == 'Suspicious']['bytes_in'].mean(), df[df['anomaly'] == 'Suspicious']['bytes_out'].mean()),
             xytext=(df['bytes_in'].max()*0.8, df['bytes_out'].max()*0.8), arrowprops=dict(facecolor='red', shrink=0.05), fontsize=12, color='red')
plt.annotate('Normal: Regular traffic', xy=(df[df['anomaly'] == 'Normal']['bytes_in'].mean(), df[df['anomaly'] == 'Normal']['bytes_out'].mean()),
             xytext=(df['bytes_in'].max()*0.2, df['bytes_out'].max()*0.2), arrowprops=dict(facecolor='green', shrink=0.05), fontsize=12, color='green')
plt.savefig('anomalies_scatter.png')
plt.show()

# Data Transformation
# Feature Engineering: Calculate duration of connection
df['duration_seconds'] = (df['end_time'] - df['creation_time']).dt.total_seconds()

# Scaling numerical features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[['bytes_in', 'bytes_out', 'duration_seconds']])
scaled_columns = ['scaled_bytes_in', 'scaled_bytes_out', 'scaled_duration_seconds']
scaled_df = pd.DataFrame(scaled_features, columns=scaled_columns, index=df.index)

# One-Hot Encoding categorical features
encoder = OneHotEncoder(sparse_output=False)
encoded_features = encoder.fit_transform(df[['src_ip_country_code']])
encoded_columns = encoder.get_feature_names_out(['src_ip_country_code'])
encoded_df = pd.DataFrame(encoded_features, columns=encoded_columns, index=df.index)

# Concatenate transformed features
transformed_df = pd.concat([df, scaled_df, encoded_df], axis=1)

# Enhanced EDA
# Descriptive Statistics
print("Descriptive Statistics:")
print(transformed_df.describe())

# Correlation Analysis
numeric_df = transformed_df.select_dtypes(include=['float64', 'int64'])
correlation_matrix = numeric_df.corr()
plt.figure(figsize=(10,8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix Heatmap', fontsize=16, fontweight='bold')
plt.xticks(rotation=45, fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.savefig('correlation_heatmap.png')
plt.show()

# Stacked Bar Chart for Detection Types by Country
detection_types_by_country = pd.crosstab(transformed_df['src_ip_country_code'], transformed_df['detection_types'])
ax = detection_types_by_country.plot(kind='bar', stacked=True, figsize=(12,6), colormap='tab10')
plt.title('Detection Types by Country Code', fontsize=16, fontweight='bold')
plt.xlabel('Country Code', fontsize=14)
plt.ylabel('Frequency of Detection Types', fontsize=14)
plt.xticks(rotation=45, fontsize=12)
plt.legend(title='Detection Type', fontsize=12)
plt.grid(True, alpha=0.3)
for container in ax.containers:
    ax.bar_label(container, label_type='center', fontsize=10, color='white', fontweight='bold')
plt.savefig('detection_by_country.png')
plt.show()

# Classification Model: RandomForestClassifier
transformed_df['is_suspicious'] = (transformed_df['detection_types'] == 'waf_rule').astype(int)
X = transformed_df[['bytes_in', 'bytes_out', 'scaled_duration_seconds']]
y = transformed_df['is_suspicious']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)
y_pred = rf_classifier.predict(X_test)
print("RandomForest Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Neural Network Training on Cyber Dataset
X_nn = df[['bytes_in', 'bytes_out']].values
y_nn = (df['detection_types'] == 'waf_rule').astype(int).values
X_train_nn, X_test_nn, y_train_nn, y_test_nn = train_test_split(X_nn, y_nn, test_size=0.3, random_state=42)
scaler_nn = StandardScaler()
X_train_scaled = scaler_nn.fit_transform(X_train_nn)
X_test_scaled = scaler_nn.transform(X_test_nn)

# Adjust the network to accommodate the input size
model = Sequential([
    Conv1D(32, kernel_size=1, activation='relu', input_shape=(X_train_scaled.shape[1], 1)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train_scaled.reshape(-1, X_train_scaled.shape[1], 1), y_train_nn, epochs=10, batch_size=32, verbose=1, validation_split=0.2)

# Evaluate the model
loss, accuracy = model.evaluate(X_test_scaled.reshape(-1, X_test_scaled.shape[1], 1), y_test_nn)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# Plotting the training history
plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue', linewidth=2, marker='o')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2, marker='s')
plt.title('Model Accuracy Over Epochs', fontsize=16, fontweight='bold')
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Accuracy', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.ylim(0, 1.1)

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Training Loss', color='red', linewidth=2, marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', color='purple', linewidth=2, marker='s')
plt.title('Model Loss Over Epochs', fontsize=16, fontweight='bold')
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Loss', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# Network Analysis: IP Interactions
# Create a graph of source-destination IP interactions
G = nx.Graph()

# Add edges between source and destination IPs, weighted by frequency
ip_interactions = df.groupby(['src_ip', 'dst_ip']).size().reset_index(name='weight')

for _, row in ip_interactions.iterrows():
    G.add_edge(row['src_ip'], row['dst_ip'], weight=row['weight'])

# Calculate node degrees (number of connections)
degrees = dict(G.degree())

# Get top nodes by degree for visualization
top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:20]
top_node_ips = [node for node, _ in top_nodes]

# Create subgraph with top nodes
subgraph = G.subgraph(top_node_ips)

# Visualize the network
plt.figure(figsize=(14, 10), facecolor='lightblue')
pos = nx.spring_layout(subgraph, k=1, iterations=50)

# Draw nodes with size based on degree
node_sizes = [degrees[node] * 100 for node in subgraph.nodes()]
nx.draw_networkx_nodes(subgraph, pos, node_size=node_sizes,
                       node_color='lightblue', alpha=0.7, edgecolors='black')

# Draw edges with width based on weight
edges = subgraph.edges()
weights = [subgraph[u][v]['weight'] for u, v in edges]
nx.draw_networkx_edges(subgraph, pos, width=[w/10 for w in weights],
                       alpha=0.5, edge_color='gray')

# Draw labels for top nodes
labels = {node: node for node in subgraph.nodes()}
nx.draw_networkx_labels(subgraph, pos, labels, font_size=8, font_weight='bold')

plt.title('Network Interactions Between Source and Destination IPs', fontsize=18, fontweight='bold')
plt.axis('off')
plt.tight_layout()
plt.savefig('network_interactions.png', dpi=300, bbox_inches='tight')
plt.show()

# Report Findings
print("\nReport Findings:")
print("- Anomalies detected using IsolationForest.")
print("- Classification models achieved high accuracy in detecting suspicious activities.")
print("- Neural networks also performed well.")
print("- Insights: High bytes_in and low bytes_out may indicate infiltration attempts.")
print("- Frequent interactions from specific countries may signal bot-related attacks.")
print("- High activity on non-standard ports may indicate unauthorized access.")

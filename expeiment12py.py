import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# 1. Create the dataset
data = pd.DataFrame({
    'Annual Income(k$)':[15,16,17,18,20,25,28,35,40,42,45,48,50,55,60,70,72,75,43,36],
    'Spending Score (1-100)': [39,81,6,77,40,76,94,72,36,65,50,59,60,62,62,63,48,52,42,49]
})

print('-----Dataset-----')
print(data, '\n')

# 2. Select features and scale the data
X = data[['Annual Income(k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Fit K-Means model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# 4. Assign clusters and get original scale centroids
data['Cluster'] = kmeans.labels_
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
print("-------Cluster Assignments----")
print(data,"\n")

print('-----Dataset with Clusters-----')
print(data, '\n')

print('-----Cluster Centers (original scale)-----')
print(pd.DataFrame(centroids, columns=X.columns), "\n")

plt.figure(figsize=(8, 6))
colors = ['red', 'green', 'blue']

for i in range(3):
  cluster_data = data[data['Cluster'] == i]
  plt.scatter(
      cluster_data['Annual Income(k$)'],
      cluster_data['Spending Score (1-100)'],
      c=colors[i],
      label=f'Cluster {i}'
  )

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=200,
    c='yellow',
    edgecolors='black',
    marker='*',
    label='Centroids',
)
plt.title('K-Means Clustering (3 Clusters)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.show()

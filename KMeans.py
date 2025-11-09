import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

#Generates sample data
X, _ = make_blobs(n_samples=900,centers=3, cluster_std= 0.60, random_state=0)

#initialize KMeans with 3 clusters
kmeans = KMeans(n_clusters = 3)


#Fit the model of the data
kmeans.fit(X)

#Get the cluster centroids
centroids = kmeans.cluster_centers_

#Get the cluster label for each data points
label = kmeans.labels_

#Plot the clusters
plt.scatter(X[:, 0],X[:,1], c=label , s=50, cmap ='viridis')

#Plot the centroids
plt.scatter(centroids[:,0] , centroids[:,1] ,s=600, c='red', marker='x')
plt.title('KMeans-Clustering')
plt.xlabel('Feature A')
plt.ylabel('Feature B')
plt.show()

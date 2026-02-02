import pandas as pd
import numpy as np
from minisom import MiniSom

# Load dataset Iris
data = pd.read_csv("Iris.csv")

# Mengambil fitur numerik saja
X = data.iloc[:, 0:4].values

# Normalisasi data
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

# Inisialisasi SOM
som = MiniSom(x=3, y=3, input_len=4, sigma=1.0, learning_rate=0.5)
som.random_weights_init(X)

# Training SOM
som.train_random(data=X, num_iteration=1000)

# Menentukan cluster setiap data
cluster = []
for i in X:
    winner = som.winner(i)
    cluster.append(winner)

# Menambahkan hasil cluster ke dataset
data['Cluster'] = cluster

# Menampilkan hasil
print(data.head())
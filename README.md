# ============================================================
# ANÁLISE DE ESPAÇO LATENTE (NÍVEL DIFÍCIL)
# Visualização do "campo interno" do modelo
# ============================================================

import numpy as npå
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# 1. Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0
y_train_cat = to_categorical(y_train, 10)

# 2. Modelo base
model = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(128, activation='relu', name='latent_layer'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train_cat, epochs=5, batch_size=128, verbose=1)

# 3. Modelo que "espia" a camada latente
latent_model = Model(
    inputs=model.inputs[0], # Fix: Use model.inputs[0] instead of model.input
    outputs=model.get_layer('latent_layer').output
)

# 4. Extração do espaço latente
latent_vectors = latent_model.predict(X_test)

# ============================================================
# PCA – projeção linear (estrutura global)
# ============================================================

pca = PCA(n_components=2)
latent_pca = pca.fit_transform(latent_vectors)

plt.figure(figsize=(8,6))
scatter = plt.scatter(
    latent_pca[:,0],
    latent_pca[:,1],
    c=y_test,
    cmap='tab10',
    s=8
)
plt.colorbar(scatter, label='Classe')
plt.title('Espaço Latente – PCA (estrutura global)')
plt.xlabel('Componente 1')
plt.ylabel('Componente 2')
plt.show()

# ============================================================
# t-SNE – projeção não linear (estrutura local / turbulência)
# ============================================================

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
latent_tsne = tsne.fit_transform(latent_vectors[:3000])
labels_tsne = y_test[:3000]

plt.figure(figsize=(8,6))
scatter = plt.scatter(
    latent_tsne[:,0],
    latent_tsne[:,1],
    c=labels_tsne,
    cmap='tab10',
    s=8
)
plt.colorbar(scatter, label='Classe')
plt.title('Espaço Latente – t-SNE (estrutura local)')
plt.xlabel('Dimensão 1')
plt.ylabel('Dimensão 2')
plt.show()

# ============================================================
# ANÁLISE DE DISTÂNCIA ENTRE CLASSES (campo vetorial)
# ============================================================

centroids = []
for i in range(10):
    centroids.append(latent_vectors[y_test == i].mean(axis=0))
centroids = np.array(centroids)

dist_matrix = np.zeros((10,10))
for i in range(10):
    for j in range(10):
        dist_matrix[i,j] = np.linalg.norm(centroids[i] - centroids[j])

plt.figure(figsize=(8,6))
plt.imshow(dist_matrix, cmap='viridis')
plt.colorbar(label='Distância no espaço latente')
plt.xticks(range(10))
plt.yticks(range(10))
plt.title('Distância entre Centroides das Classes (campo interno)')
plt.xlabel('Classe')
plt.ylabel('Classe')
plt.show()

# ============================================================
# LEITURA FINAL:
# - clusters compactos = estabilidade
# - classes próximas = fronteira turbulenta
# ============================================================

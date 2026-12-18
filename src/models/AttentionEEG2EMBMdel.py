import torch.nn as nn
import torch
from sklearn.metrics.pairwise import cosine_similarity
from models.utils.FaissIndexer import FaissIndex
import numpy as np
from models.utils.preprocessing import train_test_split_eeg_data, load_all_data, get_embeddings

# Modelo para convertir datos de EEG a embeddings
class AttentionEEGToEmbeddingModel(nn.Module):
    def __init__(self, eeg_band_dim, general_dim, embedding_dim, nhead=4, dropout=0.1):
        super(AttentionEEGToEmbeddingModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_bands = 4  # alfa, beta, gamma, theta
        
        # Embedding para cada banda de frecuencia
        self.band_embeddings = nn.Linear(eeg_band_dim, embedding_dim)
        
        # Positional embeddings para las bandas (opcional, puede ayudar a diferenciar las bandas)
        self.positional_embeddings = nn.Parameter(torch.zeros(1, self.num_bands, embedding_dim))
        
        # Capa de MultiheadAttention
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        
        # Normalización y Dropout
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.dropout1 = nn.Dropout(dropout)
        
        # Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout)
        )
        
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout2 = nn.Dropout(dropout)
        
        # Embedding para características generales
        self.general_embedding = nn.Linear(general_dim, embedding_dim)
        
        # Capa de combinación
        # self.combination = nn.Linear(embedding_dim * (self.num_bands + 1), embedding_dim * 2)
        self.combination = nn.Linear(embedding_dim * 2, embedding_dim * 2)

        self.relu = nn.ReLU()
        self.dropout_comb = nn.Dropout(dropout)
        
        # Capa final para clasificación
        # self.classifier = nn.Sequential(
        #     nn.Linear(embedding_dim * 2, 512),
        #     nn.ReLU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(512, num_classes)
        # )
        self.output_layer = nn.Linear(embedding_dim * 2, embedding_dim)  # Embedding en la salida

        
    def forward(self, eeg_alfa, eeg_beta, eeg_gamma, eeg_theta, general_features):
        """
        Parámetros:
        - eeg_alfa, eeg_beta, eeg_gamma, eeg_theta: (batch_size, eeg_band_dim)
        - general_features: (batch_size, general_dim)
        
        Retorna:
        - logits: (batch_size, num_classes)
        """
        batch_size = eeg_alfa.size(0)
        
        # Concatenar las bandas de frecuencia en una secuencia
        bands = torch.stack([eeg_alfa, eeg_beta, eeg_gamma, eeg_theta], dim=1)  # (batch_size, num_bands, eeg_band_dim)
        
        # Aplicar embedding a cada banda
        bands_embedded = self.band_embeddings(bands)  # (batch_size, num_bands, embedding_dim)
        
        # Añadir embeddings posicionales (opcional)
        bands_embedded = bands_embedded + self.positional_embeddings  # Broadcasting
        
        # Aplicar MultiheadAttention
        attn_output, attn_weights = self.multihead_attn(bands_embedded, bands_embedded, bands_embedded)  # (batch_size, num_bands, embedding_dim)
        
        # Residual connection + normalization
        bands_embedded = self.norm1(bands_embedded + self.dropout1(attn_output))  # (batch_size, num_bands, embedding_dim)
        
        # Feed Forward Network
        ffn_output = self.ffn(bands_embedded)  # (batch_size, num_bands, embedding_dim)
        
        # Residual connection + normalization
        bands_embedded = self.norm2(bands_embedded + self.dropout2(ffn_output))  # (batch_size, num_bands, embedding_dim)
        
        # Pooling: Promediar las bandas
        bands_pooled = torch.mean(bands_embedded, dim=1)  # (batch_size, embedding_dim)
        
        # Embedding de características generales
        general_embedded = self.general_embedding(general_features)  # (batch_size, embedding_dim)
        
        # Concatenar las representaciones
        combined = torch.cat([bands_pooled, general_embedded], dim=1)  # (batch_size, embedding_dim * 2)
        
        # Opcional: Puedes añadir una capa adicional de atención aquí si lo deseas
        
        # Pasar por la capa de combinación
        combined = self.combination(combined)  # (batch_size, embedding_dim * 2)
        combined = self.relu(combined)
        combined = self.dropout_comb(combined)
        
        # Clasificación
        # logits = self.classifier(combined)  # (batch_size, num_classes)
        embedding_output = self.output_layer(combined)  # (batch_size, embedding_dim)
        return embedding_output
        
        return logits

def train_model_to_embedding(dataloader, eeg_data, word_embeddings, epochs, lr):
    eeg_dim = eeg_data.shape[1]
    embedding_dim = word_embeddings.shape[1]
    # embedding_dim = 768
    eeg_model = AttentionEEGToEmbeddingModel(eeg_dim, embedding_dim)

    # Definir la función de pérdida y el optimizador
    criterion = nn.CosineEmbeddingLoss()
    # criterion = nn.CrossEntropyLoss()
    # criterion = nn.MSELoss()
    # criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(eeg_model.parameters(), lr=lr)
    # target = torch.ones(len(eeg_embeddings))

    # Entrenar el modelo de EEG a embedding
    eeg_model.train()
    for epoch in range(epochs):
        for batch in dataloader:
            eeg_input, target_embeddings = batch
            alfa_embedded, beta_embedded, gamma_embedded, theta_embedded, general_embedded = eeg_input
            optimizer.zero_grad()
            eeg_embeddings = eeg_model(alfa_embedded, beta_embedded, gamma_embedded, theta_embedded, general_embedded)
            loss = criterion(eeg_embeddings, target_embeddings)
            loss.backward()
            optimizer.step()
        print(f'Epoch: {epoch}, MSE Loss: {loss.item()}')

    return eeg_model


def split_eeg_vector(x):
    """
    Separa un vector EEG en sus bandas alfa, beta, gamma, theta y las características generales.

    Parámetros:
    - x: Tensor de forma (305*4 + 7,), donde:
      * Las primeras 305*4 posiciones son las bandas (alfa, beta, gamma, theta).
      * Las últimas 7 posiciones son los datos generales.

    Retorna:
    - eeg_alfa, eeg_beta, eeg_gamma, eeg_theta, general_features
    """
    eeg_alfa = x[:305]        # Primera banda (305 elementos)
    eeg_beta = x[305:610]     # Segunda banda (305 elementos)
    eeg_gamma = x[610:915]    # Tercera banda (305 elementos)
    eeg_theta = x[915:1220]   # Cuarta banda (305 elementos)
    general_features = x[1220:1227]  # Últimos 7 elementos

    return eeg_alfa, eeg_beta, eeg_gamma, eeg_theta, general_features

###############################################################
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, TensorDataset

# # Supongamos que tienes datos preprocesados
# # Aquí generamos datos simulados para ilustrar

# # Parámetros
# batch_size = 32
# epochs = 100
# learning_rate = 1e-4
# num_classes = 5

# eeg_band_dim = 305
# eeg_band_dim = 305
# eeg_band_dim = 305
# eeg_band_dim = 305
# general_dim = 10

# embedding_dim = 768
# nhead = 4
# dropout = 0.01

# # Datos simulados
# # X_alfa = torch.randn(1000, eeg_band_dim)
# # X_beta = torch.randn(1000, eeg_band_dim)
# # X_gamma = torch.randn(1000, eeg_band_dim)
# # X_theta = torch.randn(1000, eeg_band_dim)
# # X_generales = torch.randn(1000, general_dim)
# # y = torch.randint(0, num_classes, (250,))  # Etiquetas de 0 a num_classes-1

# csvs_path = "/home/mario/Desktop/tesina/zuco-dataset-preprocessing-scripts/data/matfiles_csv/"
# print("Getting data...")
# eeg_data, labels = load_all_data(csvs_path)
# x_train, y_train, x_test, y_test = train_test_split_eeg_data(eeg_data, labels)
# y = get_embeddings(y_train)

# # X_alfa, X_beta, X_gamma, X_theta, X_generales = split_eeg_vector(x_train)
# resultados = list(map(split_eeg_vector, x_train))
# X_alfa, X_beta, X_gamma, X_theta, X_generales = zip(*resultados)

# X_alfa = np.array(X_alfa, dtype=np.float32)
# X_beta = np.array(X_beta, dtype=np.float32)
# X_gamma = np.array(X_gamma, dtype=np.float32)
# X_theta = np.array(X_theta, dtype=np.float32)
# X_generales = np.array(X_generales, dtype=np.float32)
# y = np.array(y, dtype=np.float32)

# X_alfa = torch.tensor(X_alfa, dtype=torch.float32)
# X_beta = torch.tensor(X_beta, dtype=torch.float32)
# X_gamma = torch.tensor(X_gamma, dtype=torch.float32)
# X_theta = torch.tensor(X_theta, dtype=torch.float32)
# X_generales = torch.tensor(X_generales, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)

# print("X_alfa shape:", X_alfa.shape)
# print("X_beta shape:", X_beta.shape)
# print("X_gamma shape:", X_gamma.shape)
# print("X_theta shape:", X_theta.shape)
# print("X_generales shape:", X_generales.shape)
# print("y shape:", y.shape)

# # Crear un DataLoader
# dataset = TensorDataset(X_alfa, X_beta, X_gamma, X_theta, X_generales, y)
# dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# # Crear una instancia del modelo
# model = AttentionEEGToEmbeddingModel(
#     eeg_band_dim=eeg_band_dim,
#     general_dim=general_dim,
#     embedding_dim=embedding_dim,
#     num_classes=num_classes,
#     nhead=nhead,
#     dropout=dropout
# )

# from torch.optim.lr_scheduler import ReduceLROnPlateau

# # Definir la función de pérdida y el optimizador
# # criterion = nn.CosineEmbeddingLoss(target=1.0)
# # criterion = nn.CrossEntropyLoss()
# criterion = nn.MSELoss()
# # criterion = nn.L1Loss()
# optimizer = optim.Adam(model.parameters(), lr=learning_rate)
# scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)


# print("Train model...")
# # Modo de entrenamiento
# model.train()

# # Ciclo de entrenamiento
# for epoch in range(epochs):
#     epoch_loss = 0.0
#     for batch in dataloader:
#         eeg_alfa, eeg_beta, eeg_gamma, eeg_theta, general_features, labels = batch
        
#         # Forward pass
#         logits = model(eeg_alfa, eeg_beta, eeg_gamma, eeg_theta, general_features)
        
#         # Cálculo de la pérdida
#         loss = criterion(logits, labels)
        
#         # Backpropagation y optimización
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
        
#         epoch_loss += loss.item()
    
#     avg_loss = epoch_loss / len(dataloader)
#     scheduler.step(avg_loss)

#     print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}')

def eval_model_as_classifier(model, x_test, y_test, unique_labels_embeddings, unique_labels):
    # Calcular el embedding de la entrada
    # Buscar el embeddings con menor similitud semántica con los embeddings de los labels
    # Se supone que si el label es el mismo embedding para todos.
    # Comparar el label real con el obtenido por el embedding
    # Si es el mismo, es un acierto, si no, no es un acierto.
    index = FaissIndex(np.array(unique_labels_embeddings), 768, unique_labels)
    count = 0
    succes_count = 0
    print("--")
    model.eval()
    for i in range(len(x_test)):
        count += 1
        alfa_embedded, beta_embedded, gamma_embedded, theta_embedded, general_embedded = x_test[i] 
        y_pred = model(alfa_embedded, beta_embedded, gamma_embedded, theta_embedded, general_embedded)
        #label_pred = get_min_dist(y_pred, unique_labels_embeddings, unique_labels)
        label_pred = index.search(y_pred, 4)
        #print(f'Predicted labels: {label_pred} - Y_label: {y_test[i]}')
        if label_pred[0] == y_test[i] or label_pred[1] == y_test[i] or label_pred[2] == y_test[i] or label_pred[3] == y_test[i]:
        # if label_pred[0] == y_test[i]:
            succes_count += 1
    print(f'Count: {count}')
    print(f'Success count: {succes_count}')
    print(f'Accuracy: {succes_count/count}')


def get_min_dist(y_pred, unique_labels_embeddings, unique_labels):
    max_sim = 0
    index_max = -1 
    for i in range(len(unique_labels_embeddings)):
        sim = cosine_similarity([y_pred.detach().numpy()], [unique_labels_embeddings[i].detach().numpy()])
        if (sim > max_sim):
            max_sim = sim
            index_max = i
    return unique_labels[index_max]
    

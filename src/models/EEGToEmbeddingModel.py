import torch.nn as nn
import torch
from sklearn.metrics.pairwise import cosine_similarity
from utils.FaissIndexer import FaissIndex
import numpy as np
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import DataLoader, TensorDataset

# Definir un modelo para convertir datos de EEG a embeddings
class EEGToEmbeddingModel(nn.Module):
    def __init__(self, eeg_dim, embedding_dim):
        super(EEGToEmbeddingModel, self).__init__()
        self.embedding = nn.Sequential(
            nn.Linear(eeg_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )
    
    # def forward(self, eeg_input):
    #     return self.eeg_encoder(eeg_input)
    # def __init__(self, eeg_dim, embedding_dim, nhead=4, num_layers=2):
    #     super(EEGToEmbeddingModel, self).__init__()
    #     self.embedding = nn.Linear(eeg_dim, embedding_dim)
    #     encoder_layers = TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward=512)
    #     self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
    #     # self.fc = nn.Linear(embedding_dim, embedding_dim)
    
    def forward(self, eeg_input):
        x = self.embedding(eeg_input)  # shape: (batch_size, seq_length, embedding_dim)
        # x = self.transformer_encoder(x)  # shape: (batch_size, seq_length, embedding_dim)
        # x = torch.mean(x, dim=1)  # average over the sequence length
        # x = self.fc(x)  # final output embedding
        return x

# def train_model_to_embedding(dataloader, eeg_data, word_embeddings, epochs, lr):
#     eeg_dim = eeg_data.shape[1]
#     embedding_dim = word_embeddings.shape[1]
#     # embedding_dim = 768
#     eeg_model = EEGToEmbeddingModel(eeg_dim, embedding_dim)

#     # Definir la función de pérdida y el optimizador
#     # criterion = nn.CosineEmbeddingLoss()
#     criterion = nn.CrossEntropyLoss()
#     optimizer =     # def __init__(self, eeg_dim, embedding_dim, nhead=4, num_layers=2):
    #     super(EEGToEmbeddingModel, self).__init__()
    #     self.embedding = nn.Linear(eeg_dim, embedding_dim)
    #     encoder_layers = TransformerEncoderLayer(embedding_dim, nhead, dim_feedforward=512)
    #     self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
    #     # self.fc = nn.Linear(embedding_dim, embedding_dim)torch.optim.AdamW(eeg_model.parameters(), lr=lr)

#     # Entrenar el modelo de EEG a embedding
#     eeg_model.train()
#     for epoch in range(epochs):
#         for batch in dataloader:
#             eeg_input, target_embeddings = batch
#             optimizer.zero_grad()
#             eeg_embeddings = eeg_model(eeg_input)
#             target = torch.ones(len(eeg_embeddings))
#             loss = criterion(eeg_embeddings, target_embeddings)
#             loss.backward()
#             optimizer.step()
#         print(f'Epoch: {epoch}, MSE Loss: {loss.item()}')

#     return eeg_model

# def train_model_to_embedding(x_train: np.array, y_train: np.array, epochs: int, lr: float):
#     eeg_dim = x_train.shape[1]
#     embedding_dim = y_train.shape[1]

#     eeg_model = EEGToEmbeddingModel(eeg_dim, embedding_dim)

#     # Pérdida para embeddings
#     criterion = nn.MSELoss()  
#     optimizer = torch.optim.AdamW(eeg_model.parameters(), lr=lr)

#     eeg_model.train()
#     for epoch in range(epochs):
#         epoch_loss = 0.0
#         for i in range(len(x_train)):
#             eeg_input = torch.tensor(x_train[i], dtype=torch.float32).unsqueeze(0)  # (1, eeg_dim)
#             target_embedding = torch.tensor(y_train[i], dtype=torch.float32).unsqueeze(0)  # (1, emb_dim)

#             optimizer.zero_grad()
#             eeg_output = eeg_model(eeg_input)

#             loss = criterion(eeg_output, target_embedding)
#             loss.backward()
#             optimizer.step()

#             epoch_loss += loss.item()

#         print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(x_train):.6f}")

#     return eeg_model

def train_model_to_embedding(x_train, y_train, epochs, lr, batch_size=1, device=None):
    eeg_dim = x_train.shape[1]
    embedding_dim = y_train.shape[1]

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Convertir dataset una sola vez
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    eeg_model = EEGToEmbeddingModel(eeg_dim, embedding_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(eeg_model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',        # queremos minimizar el loss
        factor=0.5,        # reduce el LR a la mitad
        patience=5,        # espera 5 epochs sin mejora
        min_lr=1e-7,       # no baja más de este valor
        verbose=True       # imprime cuando cambia
    )

    eeg_model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for eeg_input, target_embedding in dataloader:
            eeg_input, target_embedding = eeg_input.to(device), target_embedding.to(device)

            optimizer.zero_grad()
            eeg_output = eeg_model(eeg_input)

            loss = criterion(eeg_output, target_embedding)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.6f}")
        scheduler.step(epoch_loss)
    return eeg_model


def eval_model_as_classifier(model, x_test, y_test, unique_labels_embeddings, unique_labels):
    # Calcular el embedding de la entrada
    # Buscar el embeddings con menor similitud semántica con los embeddings de los labels
    # Se supone que si el label es el mismo embedding para todos.
    # Comparar el label real con el obtenido por el embedding
    # Si es el mismo, es un acierto, si no, no es un acierto.
    index = FaissIndex(np.array(unique_labels_embeddings), 300, unique_labels)
    count = 0
    succes_count = 0
    print("--")
    model.eval()
    for i in range(len(x_test)):
        count += 1
        y_pred = model(torch.tensor(x_test[i]))
        #label_pred = get_min_dist(y_pred, unique_labels_embeddings, unique_labels)
        label_pred = index.search(y_pred, 1)
        #print(f'Predicted labels: {label_pred} - Y_label: {y_test[i]}')
        #if label_pred[0] == y_test[i] or label_pred[1] == y_test[i] or label_pred[2] == y_test[i] or label_pred[3] == y_test[i]:
        # if label_pred[0] == y_test[i]:
        #     succes_count += 1
        if y_test[i] in label_pred:
            print(f'Predicted labels: {label_pred} - Y_label: {y_test[i]}')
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
    

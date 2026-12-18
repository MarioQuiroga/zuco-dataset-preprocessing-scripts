import faiss
import pickle
import numpy as np
import torch
# word_file = open("/home/mario/Desktop/zuco-dataset-preprocessing-scripts/word_embeddings", 'rb')
# words_embeddings = pickle.load(word_file)

class FaissIndex:
    def __init__(self, word_embeddings, d, words, index_type="L2"):
        """
        index_type: str, puede ser "L2" o "IP" (Inner Product)
        """
        if index_type.upper() == "L2":
            self.index = faiss.IndexFlatL2(d)
        elif index_type.upper() == "IP":
            self.index = faiss.IndexFlatIP(d)
        else:
            raise ValueError(f"Índice no soportado: {index_type}. Usa 'L2' o 'IP'.")

        self.index.add(word_embeddings.astype(np.float32))
        self.words = words
        print(f'Init faiss index ({index_type}) - Total: {self.index.ntotal}')
        self.index.is_trained

    def search(self, query_vector, k):
        # query = np.array([query_vector.detach().numpy()])
        if isinstance(query_vector, torch.Tensor):
            query = query_vector.detach().cpu().unsqueeze(0).numpy()
        else:
            query = np.array([query_vector])
        DFlat, rsFlat = self.index.search(query, k)
        return [self.words[i] for i in rsFlat[0]]

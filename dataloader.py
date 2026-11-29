# ==============================================================================
# PROJETO: Predição de Idade via ECG (TCC Engenharia de Computação - Feevale)
# AUTOR: Marcio Jose Gomes Bastos Filho
# DESCRICAO: Implementação do BatchDataloader. Esta classe gerencia o carregamento
#            iterativo de dados (batches), permitindo o processamento de grandes
#            volumes de sinais (ECG) e rótulos (idades) de forma eficiente.
# DEPENDENCIAS: torch, numpy
# INSTRUCOES: Esta classe deve ser instanciada passando os tensores de dados
#             e uma máscara booleana que define quais exemplos pertencem
#             ao conjunto atual (treino ou validação). Com shuffle=True a ordem
#             dos exemplos é sorteada a cada época.
# ==============================================================================

import torch
import numpy as np


class BatchDataloader:
    """
    Entrega os exemplos selecionados pela máscara em lotes (batches).
    Funciona com arrays NumPy e com datasets HDF5 (h5py) sem carregar tudo na RAM.
    """

    def __init__(self, *tensors, bs=1, mask=None, shuffle=False, seed=0):
        self.tensors = tensors
        self.batch_size = bs
        n = len(tensors[0])
        if mask is None:
            mask = np.ones(n, dtype=bool)
        # Índices (posições) dos exemplos que pertencem a este conjunto.
        self.idx = np.flatnonzero(mask)
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        # A cada época, embaralho a ordem dos exemplos (apenas no treino).
        order = self.rng.permutation(self.idx) if self.shuffle else self.idx
        for start in range(0, len(order), self.batch_size):
            # O h5py exige índices em ordem crescente para leitura por lista.
            batch_idx = np.sort(order[start:start + self.batch_size])
            yield [torch.tensor(np.asarray(t[batch_idx]), dtype=torch.float32)
                   for t in self.tensors]

    def __len__(self):
        # Quantidade de lotes entregues por época.
        return int(np.ceil(len(self.idx) / self.batch_size))

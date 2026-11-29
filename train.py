# ==============================================================================
# PROJETO: Predição de Idade via ECG (TCC Engenharia de Computação - Feevale)
# AUTOR: Marcio Jose Gomes Bastos Filho
# DESCRICAO: Script principal de treinamento do modelo. Gerencia o loop de
#            épocas, cálculo de métricas, otimização e persistência do modelo.
# DEPENDENCIAS: torch, numpy, pandas, h5py, tqdm, resnet.py, dataloader.py
# INSTRUCOES: Executar via terminal passando os caminhos do HDF5 e CSV.
#             Ex: python train.py --cuda ./dados/exams_part0.hdf5 ./dados/exams.csv
#             As idades do CSV são associadas aos traçados pelo exam_id
#             (dataset 'exam_id' do HDF5 e coluna 'exam_id' do CSV).
# ==============================================================================

import os
import json
from warnings import warn
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.optim as optim
from resnet import ResNet1d
from dataloader import BatchDataloader

# --- FUNÇÕES DE CÁLCULO E PESOS ---

def compute_loss(ages, pred_ages, weights):
    """
    Calcula a perda (Loss) utilizando o Erro Quadrático Médio Ponderado (W-MSE).
    A ponderação é essencial para lidar com desequilíbrios na distribuição das idades.
    """
    diff = ages.flatten() - pred_ages.flatten()
    # Multiplicação do erro ao quadrado pelo peso correspondente à idade.
    loss = torch.sum(weights.flatten() * diff * diff)
    return loss

def compute_weights(ages, max_weight=np.inf):
    """
    Calcula pesos baseados na frequência de cada idade (Inverse Frequency Weighting).
    Idades menos frequentes ganham mais importância para evitar viés no modelo.
    """
    _, inverse, counts = np.unique(ages, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse] # Peso inversamente proporcional à contagem.
    normalized_weights = weights / np.sum(weights)
    w = len(ages) * normalized_weights

    if max_weight < np.inf:
        w = np.minimum(w, max_weight) # Limita pesos extremos para manter a estabilidade.
        w = len(ages) * w / np.sum(w)
    return w

def compute_metrics(y_true, y_pred, weights=None):
    """
    Calcula métricas de desempenho: MAE (Erro Absoluto Médio) e RMSE (Raiz do Erro Quadrático Médio).
    Retorna versões ponderadas e não ponderadas.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    err = y_pred - y_true

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    if weights is None:
        w_mae, w_rmse = mae, rmse
    else:
        w = np.asarray(weights).reshape(-1)
        wsum = float(np.sum(w)) if float(np.sum(w)) != 0.0 else 1.0
        w_mae = float(np.sum(w * np.abs(err)) / wsum)
        w_rmse = float(np.sqrt(np.sum(w * err ** 2) / wsum))
    return mae, rmse, w_mae, w_rmse

def align_ages(df, h5_ids, ids_col, age_col):
    """
    Associa cada traçado do HDF5 à linha do CSV com o mesmo exam_id.
    Retorna o DataFrame na ordem do HDF5; traçados sem idade no CSV
    (ex.: a linha de preenchimento com exam_id 0) ficam com NaN.
    """
    df = df.drop_duplicates(ids_col).set_index(ids_col)
    return df.reindex(np.asarray(h5_ids))

def split_valid(n, usable, groups, n_valid, valid_frac, seed):
    """
    Sorteia o conjunto de validação entre os exemplos utilizáveis.
    Se houver id de paciente, sorteia pacientes inteiros, para que exames
    do mesmo paciente não fiquem em treino e validação ao mesmo tempo.
    """
    rng = np.random.RandomState(seed)
    idx = np.flatnonzero(usable)
    target = n_valid if n_valid > 0 else int(round(valid_frac * len(idx)))
    valid_mask = np.zeros(n, dtype=bool)
    if groups is None:
        valid_mask[rng.choice(idx, size=target, replace=False)] = True
        return valid_mask
    g = np.asarray(groups)[idx]
    chosen, count = set(), 0
    counts = pd.Series(g).value_counts()
    for p in rng.permutation(counts.index.values):
        if count >= target:
            break
        chosen.add(p)
        count += counts[p]
    valid_mask[idx[np.isin(g, list(chosen))]] = True
    return valid_mask

# --- LOOP DE TREINO E VALIDAÇÃO ---

def train_one_epoch(ep, dataload, model, optimizer, device):
    """
    Executa uma única iteração (época) sobre todo o conjunto de treinamento.
    """
    model.train() # Habilita Dropout e Batch Normalization.
    total_loss, n_entries = 0.0, 0
    desc = "Epoch {:2d}: train - Loss: {:.6f}"

    pbar = tqdm(initial=0, leave=True, total=len(dataload), desc=desc.format(ep, 0.0), position=0)

    for traces, ages, weights in dataload:
        # Reorganiza o sinal: (Batch, Canais, Comprimento) para compatibilidade com Conv1d.
        traces = traces.transpose(1, 2)
        traces, ages, weights = traces.to(device), ages.to(device), weights.to(device)

        optimizer.zero_grad(set_to_none=True) # Reseta gradientes para nova etapa.
        pred_ages = model(traces)
        loss = compute_loss(ages, pred_ages, weights)

        loss.backward() # Retropropagação dos erros.
        optimizer.step() # Atualização dos pesos sinápticos.

        total_loss += float(loss.detach().cpu().numpy())
        n_entries += len(traces)
        pbar.desc = desc.format(ep, total_loss / max(n_entries, 1))
        pbar.update(1)

    pbar.close()
    return total_loss / max(n_entries, 1)

@torch.no_grad()
def evaluate(ep, dataload, model, device):
    """
    Avalia o modelo no conjunto de validação sem atualizar os pesos.
    """
    model.eval() # Desabilita Dropout para inferência estável.
    total_loss, n_entries = 0.0, 0
    desc = "Epoch {:2d}: valid - Loss: {:.6f}"

    pbar = tqdm(initial=0, leave=True, total=len(dataload), desc=desc.format(ep, 0.0), position=0)
    y_true_all, y_pred_all, w_all = [], [], []

    for traces, ages, weights in dataload:
        traces = traces.transpose(1, 2)
        traces, ages, weights = traces.to(device), ages.to(device), weights.to(device)

        pred_ages = model(traces)
        loss = compute_loss(ages, pred_ages, weights)

        total_loss += float(loss.detach().cpu().numpy())
        n_entries += len(traces)
        pbar.desc = desc.format(ep, total_loss / max(n_entries, 1))
        pbar.update(1)

        y_true_all.append(ages.detach().cpu().numpy().reshape(-1))
        y_pred_all.append(pred_ages.detach().cpu().numpy().reshape(-1))
        w_all.append(weights.detach().cpu().numpy().reshape(-1))

    pbar.close()
    return total_loss / max(n_entries, 1), np.concatenate(y_true_all), np.concatenate(y_pred_all), np.concatenate(w_all)

# --- EXECUÇÃO PRINCIPAL ---

if __name__ == "__main__":
    import h5py
    import argparse

    parser = argparse.ArgumentParser(description='Treinamento do modelo de predição de idade via ECG.')
    parser.add_argument('path_to_traces', help='Caminho do arquivo HDF5.')
    parser.add_argument('path_to_csv', help='Caminho do arquivo CSV.')
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--cuda', action='store_true') # Flag para processamento em GPU.
    parser.add_argument('--folder', default='model/') # Onde salvar os resultados.
    # Hiperparâmetros com defaults baseados na arquitetura ResNet original.
    parser.add_argument('--seq_length', type=int, default=4096)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--min_lr', type=float, default=1e-7)
    parser.add_argument('--lr_factor', type=float, default=0.1)
    parser.add_argument('--net_filter_size', type=int, nargs='+', default=[64, 128, 196, 256, 320])
    parser.add_argument('--net_seq_lengh', type=int, nargs='+', default=[4096, 1024, 256, 64, 16])
    parser.add_argument('--dropout_rate', type=float, default=0.8)
    parser.add_argument('--kernel_size', type=int, default=17)
    # Validação: sorteada; n_valid > 0 fixa a quantidade, senão usa valid_frac.
    parser.add_argument('--n_valid', type=int, default=0)
    parser.add_argument('--valid_frac', type=float, default=0.1)
    # Colunas e datasets usados para alinhar o CSV ao HDF5.
    parser.add_argument('--traces_dset', default='tracings')
    parser.add_argument('--ids_dset', default='exam_id', help='Dataset de ids no HDF5 ("" desativa o alinhamento).')
    parser.add_argument('--ids_col', default='exam_id', help='Coluna de ids no CSV.')
    parser.add_argument('--patient_col', default='patient_id', help='Coluna do paciente no CSV ("" desativa).')
    parser.add_argument('--age_col', default='age')

    args, unk = parser.parse_known_args()
    if unk: warn(f"Argumentos desconhecidos ignorados: {unk}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda:0' if args.cuda and torch.cuda.is_available() else 'cpu')
    if args.cuda and device.type == 'cpu':
        warn("--cuda pedido, mas nenhuma GPU disponível: treinando na CPU.")
    os.makedirs(args.folder, exist_ok=True)

    # Persistência das configurações da execução.
    with open(os.path.join(args.folder, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Carregamento e preparação dos dados.
    tqdm.write("Carregando bases de dados...")
    df = pd.read_csv(args.path_to_csv)
    with h5py.File(args.path_to_traces, 'r') as f:
        traces = f[args.traces_dset]
        n = len(traces)
        if traces.shape[1] != args.seq_length:
            raise ValueError(f"Traçados com {traces.shape[1]} amostras; esperado --seq_length {args.seq_length}.")

        # Alinhamento: cada traçado recebe a idade do exame com o mesmo id.
        if args.ids_dset:
            df = align_ages(df, f[args.ids_dset][:], args.ids_col, args.age_col)
        else:
            warn("Sem --ids_dset: CSV e HDF5 serão casados pela posição da linha.")
            if len(df) != n:
                raise ValueError(f"CSV com {len(df)} linhas e HDF5 com {n} traçados.")
        ages = df[args.age_col].to_numpy(dtype=float)
        usable = ~np.isnan(ages)
        tqdm.write(f"{usable.sum()} de {n} traçados com idade no CSV.")
        if not usable.any():
            raise ValueError("Nenhum traçado casou com o CSV: confira --ids_dset/--ids_col.")

        groups = df[args.patient_col].to_numpy() if args.patient_col and args.patient_col in df else None
        valid_mask = split_valid(n, usable, groups, args.n_valid, args.valid_frac, args.seed)
        train_mask = usable & ~valid_mask
        tqdm.write(f"Treino: {train_mask.sum()} | Validação: {valid_mask.sum()}")

        weights = np.zeros(n)
        weights[usable] = compute_weights(ages[usable])

        train_loader = BatchDataloader(traces, ages, weights, bs=args.batch_size, mask=train_mask,
                                       shuffle=True, seed=args.seed)
        valid_loader = BatchDataloader(traces, ages, weights, bs=args.batch_size, mask=valid_mask)

        # Inicialização da Rede Neural.
        model = ResNet1d(input_dim=(traces.shape[2], args.seq_length),
                         blocks_dim=list(zip(args.net_filter_size, args.net_seq_lengh)),
                         n_classes=1, kernel_size=args.kernel_size, dropout_rate=args.dropout_rate)
        model.to(device)

        optimizer = optim.Adam(model.parameters(), args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=args.patience,
                                                         factor=args.lr_factor, min_lr=args.min_lr)

        # Configuração da arquitetura, no formato lido pelo evaluate_.py.
        config = {"seq_length": args.seq_length, "net_filter_size": args.net_filter_size,
                  "net_seq_lengh": args.net_seq_lengh, "kernel_size": args.kernel_size,
                  "dropout_rate": args.dropout_rate}
        with open(os.path.join(args.folder, "config.json"), "w") as f_cfg:
            json.dump(config, f_cfg, indent=2)

        # Histórico de treinamento (reescrito a cada época desta execução).
        history_path = os.path.join(args.folder, "history.csv")
        history = []
        best_val = float('inf')

        # --- LOOP PRINCIPAL DE ÉPOCAS ---
        for ep in range(args.epochs):
            train_loss = train_one_epoch(ep, train_loader, model, optimizer, device)
            valid_loss, y_true, y_pred, w_val = evaluate(ep, valid_loader, model, device)
            mae, rmse, w_mae, w_rmse = compute_metrics(y_true, y_pred, w_val)
            lr = optimizer.param_groups[0]["lr"]

            # Salva o melhor modelo baseado na perda de validação.
            if valid_loss < best_val:
                torch.save({"epoch": ep, "model": model.state_dict(), "valid_loss": valid_loss},
                           os.path.join(args.folder, 'model.pth'))
                best_val = valid_loss

            history.append({"epoch": ep, "train_loss": train_loss, "valid_loss": valid_loss, "lr": lr,
                            "weighted_rmse": w_rmse, "weighted_mae": w_mae, "mae": mae, "rmse": rmse})
            pd.DataFrame(history).to_csv(history_path, index=False)

            tqdm.write(f"Ep {ep:2d} | Val Loss: {valid_loss:.4f} | MAE: {mae:.2f} anos | lr: {lr:.1e}")
            scheduler.step(valid_loss)
            if lr <= args.min_lr:
                tqdm.write("Learning rate mínimo atingido: encerrando o treino.")
                break

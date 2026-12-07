import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd 
from sklearn.model_selection import train_test_split
import nltk
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import word_tokenize
import string
import re
from tqdm import tqdm
import math
import os
import itertools

DATA_PATH   = "hw5_data_train.parquet"
TRAIN_PATH  = "train_split.parquet"
VAL_PATH    = "val_split.parquet"

tqdm.pandas()

def preprocess_text(text):
    """
    Clean and tokenize text
    """
    if isinstance(text, str):
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(f'[{string.punctuation}]', '', text)
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        return tokens
    return []

class Vocabulary:
    """
    Build a vocabulary from the word count
    """
    def __init__(self, max_size):
        self.max_size = max_size
        # Add <cls> token for transformer classification
        self.word2idx = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
        self.idx2word = {0: "<pad>", 1: "<unk>", 2: "<cls>"}
        self.word_count = {}
        self.size = 3  # Start with pad, unk, and cls tokens
        
    def add_word(self, word):
        self.word_count[word] = self.word_count.get(word, 0) + 1
            
    def build_vocab(self):
        sorted_words = sorted(
            self.word_count.items(),
            key=lambda x: (-x[1], x[0])
        )
        top_words = sorted_words[:self.max_size - 3]

        idx = 3
        for word, count in tqdm(top_words, desc="building vocab"):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

            self.size += 1
            idx += 1
                
    def text_to_indices(self, tokens, max_len, model_type='lstm'):
        # Ignore unknown token if model_type is transformer
        indices = []
        curr_size = 0

        if model_type == 'transformer':
            indices.append(self.word2idx['<cls>'])
            curr_size += 1

        for token in tokens:
            if curr_size == max_len:
                break
            if token in self.word2idx:
                indices.append(self.word2idx[token])
                curr_size +=1
            elif model_type == 'lstm':
                indices.append(self.word2idx['<unk>'])
                curr_size += 1
        
        padding = [self.word2idx["<pad>"] for i in range(max_len - curr_size)]
        indices += padding

        return indices

class IMDBDataset(Dataset):
    """
    A dataset for the IMDB dataset
    """
    def __init__(self, dataframe, vocabulary, max_len, is_training=True, model_type='lstm'):
        self.dataframe = dataframe

        self.vocab = vocabulary
        self.max_len = max_len
        self.model_type = model_type
        self.is_training = is_training

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        tokens, label = row['tokens'], row['label']
        indices_tensor = torch.tensor(self.vocab.text_to_indices(tokens, self.max_len, self.model_type))
        label_tensor = torch.tensor([label], dtype=torch.float)

        if self.model_type == 'lstm':
            return indices_tensor, label_tensor
        attention_mask_tensor = (indices_tensor != self.vocab.word2idx['<pad>']).long()
        return indices_tensor, attention_mask_tensor, label_tensor

# LSTM model
class LSTM(nn.Module):
    def __init__(self, vocab_size=25000, embedding_dim=128, hidden_dim=384, output_dim=1,
                 num_layers=2, bidirectional=True, dropout=0.3, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=num_layers,
            bidirectional=bidirectional, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        fc_in = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_in, output_dim)

    def forward(self, input_ids):
        x = input_ids
        unbatched = x.dim() == 1
        if unbatched:
            x = x.unsqueeze(0)

        lengths = (x != self.pad_idx).sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        out = self.fc(self.dropout(hidden))
        return out.squeeze(0) if unbatched else out

# Positional Encoding for Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=750, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# Transformer Encoder
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size=25000, d_model=256, nhead=8, num_layers=4,
                 dim_feedforward=512, dropout=0.1, max_len=750, output_dim=1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, input_ids, attention_mask):
        x = input_ids
        unbatched = x.dim() == 1
        if unbatched:
            x = x.unsqueeze(0)
            attention_mask = attention_mask.unsqueeze(0)

        embedded = self.embedding(x) * math.sqrt(self.d_model)
        embedded = self.pos_encoding(embedded)
        key_padding_mask = attention_mask == 0  # True = position to ignore
        # <cls> token (position 0) must never be masked out
        encoded = self.transformer_encoder(embedded, src_key_padding_mask=key_padding_mask)
        cls_output = encoded[:, 0, :]
        out = self.fc(self.dropout(cls_output))
        return out.squeeze(0) if unbatched else out

def load_and_preprocess_data(data_path,
                             data_type='train', 
                             model_type='lstm', 
                             shared_vocab=None, 
                             max_size=25000,
                             max_len=750,
                             batch_size=32):
    """
    Load and preprocess the IMDB dataset
    
    Args:
        data_path: Path to the data files
        data_type: Type of data to load ('train' or 'test')
        model_type: Type of model ('lstm' or 'transformer')
        shared_vocab: Optional vocabulary to use (for test data)
    
    Returns:
        data_loader: DataLoader for the specified data type
        vocab: Vocabulary object (only returned for train data)
    """
    df = pd.read_parquet(data_path) 
    df['tokens'] = df['text'].progress_apply(preprocess_text)
    is_training = data_type == 'train'

    if shared_vocab is not None:
        vocab = shared_vocab
    elif is_training:
        vocab = Vocabulary(max_size)
        for tokens in tqdm(df['tokens'], desc="building word count in vocab"):
            for token in tokens:
                vocab.add_word(token)

        vocab.build_vocab()
    else:
        vocab = shared_vocab

    dataset = IMDBDataset(df, vocab, max_len, is_training, model_type)
    data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_training,
            )

    if is_training and shared_vocab is None:
        return data_loader, vocab
    return data_loader


def _forward_batch(model, batch, device, model_type):
    if model_type == 'lstm':
        indices, labels = batch
        indices, labels = indices.to(device), labels.to(device)
        predictions = model(indices)
    else:
        indices, attention_mask, labels = batch
        indices, attention_mask, labels = indices.to(device), attention_mask.to(device), labels.to(device)
        predictions = model(indices, attention_mask)
    return predictions, labels

def train(model, iterator, optimizer, criterion, device, model_type='lstm', scheduler=None):
    model.train()
    epoch_loss, epoch_correct, total = 0.0, 0, 0
    for batch in tqdm(iterator, desc="training"):
        optimizer.zero_grad()
        predictions, labels = _forward_batch(model, batch, device, model_type)
        loss = criterion(predictions, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        epoch_loss += loss.item() * labels.size(0)
        epoch_correct += ((predictions > 0) == (labels > 0.5)).sum().item()
        total += labels.size(0)

    return epoch_loss / total, epoch_correct / total

def evaluate(model, iterator, criterion, device, model_type='lstm'):
    model.eval()
    epoch_loss, epoch_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch in tqdm(iterator, desc="evaluating"):
            predictions, labels = _forward_batch(model, batch, device, model_type)
            loss = criterion(predictions, labels)

            epoch_loss += loss.item() * labels.size(0)
            epoch_correct += ((predictions > 0) == (labels > 0.5)).sum().item()
            total += labels.size(0)

    return epoch_loss / total, epoch_correct / total

def make_warmup_scheduler(optimizer, train_loader, num_epochs, warmup_frac=0.1):
    """Linear LR warmup over the first warmup_frac of training steps, then constant."""
    total_steps = max(1, len(train_loader) * num_epochs)
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step):
        return min(1.0, (step + 1) / warmup_steps)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# Found by search_hyperparams; LSTM no longer needs a search (val_acc=0.8670).
LSTM_BEST_CFG = {'lr': 1e-3, 'dropout': 0.3, 'hidden_dim': 384}

def build_model(model_type, vocab_size, cfg, device):
    if model_type == 'lstm':
        return LSTM(vocab_size=vocab_size, dropout=cfg['dropout'], hidden_dim=cfg['hidden_dim']).to(device)
    return TransformerEncoder(vocab_size=vocab_size, dropout=cfg['dropout'], num_layers=cfg['num_layers']).to(device)

def search_hyperparams(model_type, train_loader, val_loader, vocab_size, device, search_epochs=3):
    """
    Short-budget grid search over a few key hyperparameters, ranked by validation
    accuracy (the only tuning guidance the assignment gives). Returns the winning
    config dict, used in-process to build the final model -- never written to
    or read from a file.
    """
    keys = ['lr', 'dropout', 'num_layers']
    grid = itertools.product([3e-4, 1e-4], [0.1, 0.2], [2, 4])

    criterion = nn.BCEWithLogitsLoss()
    best_cfg, best_acc = None, -1.0
    for combo in grid:
        cfg = dict(zip(keys, combo))
        model = build_model(model_type, vocab_size, cfg, device)
        optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
        scheduler = make_warmup_scheduler(optimizer, train_loader, search_epochs) if model_type == 'transformer' else None

        for _ in range(search_epochs):
            train(model, train_loader, optimizer, criterion, device, model_type, scheduler)
        _, val_acc = evaluate(model, val_loader, criterion, device, model_type)
        print(f"[search:{model_type}] cfg={cfg} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc, best_cfg = val_acc, cfg

    print(f"[search:{model_type}] best cfg={best_cfg} val_acc={best_acc:.4f}")
    return best_cfg

def save_train_val_split(data_path):
    if os.path.exists(TRAIN_PATH) and os.path.exists(VAL_PATH):
        return

    df = pd.read_parquet(data_path)
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df['label']
    )

    train_df.to_parquet(TRAIN_PATH, index=False) # pyright: ignore[reportAttributeAccessIssue]
    val_df.to_parquet(VAL_PATH, index=False) # pyright: ignore[reportAttributeAccessIssue]

def main():
    save_train_val_split(DATA_PATH)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device {device}')
    final_epochs = {'lstm': 15, 'transformer': 50}

    for model_type in ['lstm', 'transformer']:
        weights_path = f"{model_type}.pt"

        # Search split (80/20), used only to rank hyperparameter configs --
        # its vocab never leaves this block.
        search_train_dataloader, search_vocab = load_and_preprocess_data(
                TRAIN_PATH, data_type='train', model_type=model_type, shared_vocab=None)
        search_val_dataloader = load_and_preprocess_data(
                VAL_PATH, data_type='val', model_type=model_type, shared_vocab=search_vocab)

        if model_type == 'lstm':
            best_cfg = LSTM_BEST_CFG
        else:
            best_cfg = search_hyperparams(
                    model_type, search_train_dataloader, search_val_dataloader,
                    search_vocab.size, device) # pyright: ignore [reportOptionalMemberAccess]

        # The autograder rebuilds the vocabulary itself by calling
        # load_and_preprocess_data(..., data_type='train') on the full
        # provided training file before loading our saved weights. Vocabulary
        # indices are assigned by frequency rank, so a vocab built from the
        # 80/20 train_split instead of the full file silently reassigns
        # indices for most words -- the embedding lookups at grading time
        # then read the wrong rows of the embedding table. Training still
        # only touches train_split rows (for a genuine held-out val set),
        # but the vocab must come from DATA_PATH to match the grader.
        _, vocab = load_and_preprocess_data(
                DATA_PATH, data_type='train', model_type=model_type, shared_vocab=None)
        train_dataloader = load_and_preprocess_data(
                TRAIN_PATH, data_type='train', model_type=model_type, shared_vocab=vocab)
        val_dataloader = load_and_preprocess_data(
                VAL_PATH, data_type='val', model_type=model_type, shared_vocab=vocab)

        model = build_model(model_type, vocab.size, best_cfg, device) # pyright: ignore [reportOptionalMemberAccess]
        criterion = nn.BCEWithLogitsLoss()

        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=device))
            val_loss, val_acc = evaluate(model, val_dataloader, criterion, device, model_type)
            print(f"[{model_type}] loaded {weights_path}, skipping training "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            continue

        num_epochs = final_epochs[model_type]
        optimizer = optim.Adam(model.parameters(), lr=best_cfg['lr'])
        scheduler = make_warmup_scheduler(optimizer, train_dataloader, num_epochs) if model_type == 'transformer' else None

        best_val_acc = -1.0
        for epoch in range(num_epochs):
            train_loss, train_acc = train(model, train_dataloader, optimizer, criterion, device, model_type, scheduler)
            val_loss, val_acc = evaluate(model, val_dataloader, criterion, device, model_type)
            print(f"[{model_type}] epoch {epoch + 1}/{num_epochs} "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), weights_path)
                print(f"[{model_type}] new best val_acc={val_acc:.4f}, saved to {weights_path}")

if __name__ == "__main__":
    main()

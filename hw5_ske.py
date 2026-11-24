import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd 
from sklearn.model_selection import train_test_split
import nltk
from nltk.tokenize import word_tokenize
import string
import re
from tqdm import tqdm
import math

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
            self.idx  += 1
                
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
        indices = self.vocab.text_to_indices(tokens)
        indices_tensor, label_tensor = torch.tensor(indices), torch.tensor(label)
        
        if self.model_type == 'lstm':
            return indices_tensor, label_tensor
        else:
            attention_mask = (indices != 0).long()
            attention_mask_tensor = torch.tensor(attention_mask)
            return indices_tensor, attention_mask_tensor, label_tensor

# LSTM model
class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dem, hidden_dem, num_classes,batch_size):
        pass
    
# Positional Encoding for Transformer
class PositionalEncoding(nn.Module):
    pass

# Transformer Encoder
class TransformerEncoder(nn.Module):
    pass

def load_and_preprocess_data(data_path, 
                             data_type='train', 
                             model_type='lstm', 
                             shared_vocab=None, 
                             max_size=20000,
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

    if is_training:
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
            shuffle=is_training
            )

    return data_loader, vocab


def train(model, iterator, optimizer, criterion, device, model_type='lstm'):
    pass

def evaluate(model, iterator, criterion, device, model_type='lstm'):
    pass

def save_train_val_split(data_path):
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
    
    for model_type in ['lstm', 'transformer']:
        train_dataloader, vocab = load_and_preprocess_data(
                TRAIN_PATH, data_type='train', model_type=model_type, shared_vocab=None)

if __name__ == "__main__":
    main()

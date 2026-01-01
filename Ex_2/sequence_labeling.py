import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerModel(nn.Module):
    def __init__(self, d_model, head, n_layers, d_ff, dropout, vocab):
        super(TransformerModel, self).__init__()
        self.vocab = vocab
        self.d_model = d_model
        
        # Embedding
        self.embedding = nn.Embedding(vocab.vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=head, 
            dim_feedforward=d_ff, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
        
        # Output Layer
        self.fc_out = nn.Linear(d_model, vocab.n_tags)
        self.dropout = nn.Dropout(dropout)
        
        # Loss function
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, src, labels=None):
        # 1. Embedding & Positional Encoding
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        # 2. Transformer
        x = self.transformer_encoder(x)
        
        # 3. Logits
        logits = self.fc_out(x)
        
        # 4. Calculate Loss (ONLY if labels are provided)
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.reshape(-1, self.vocab.n_tags), labels.reshape(-1))
            
        return logits, loss

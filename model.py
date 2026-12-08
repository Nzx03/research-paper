import torch  
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):  # mapping of number with vector of size 512

# module form pytorch
# cause to understand which parameters belong to this layer, which parameters need to be trained 
# how to move parameters betweeen gpu and cpu, how to maange forward pass
#d_model= size of embedding vector
# vocab_size =total numebr of tokens in vocab
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__() #calling constructor of parent class
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        #these embedding vecotrs are initially learned parameter during trianing backpropagation updates them
    def forward(self, x):
        # (batch, seq_len) --> (batch, seq_len, d_model)
        # Multiply by sqrt(d_model) to scale the embeddings according to the paper
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:  # dropout to make model less overfit
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len #for how many positions we want to generate positionalencodingss for
        self.dropout = nn.Dropout(dropout)  # as nn can become too dependent on particular featurees , whcih can cause overfitting

        # Create a matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        # Create a vector of shape (seq_len)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len, 1)tensor,r represrnt words , unsqueeze make it column vector(position vector with another vector containing frequency values.)
        # Create a vector of shape (d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)) # (d_model / 2)
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term) # sin(position * (10000 ** (2i / d_model))
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term) # cos(position * (10000 ** (2i / d_model))
        # Add a batch dimension to the positional encoding
        pe = pe.unsqueeze(0) # (1, seq_len, d_model)
        # Register the positional encoding as a buffer
        self.register_buffer('pe', pe)  #to treat tensor as part of out model (but we dont want optimizer to lern or update it during training)

    def forward(self, x):
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False) # (batch(which is 1 for now), seq_len, d_model)
        return self.dropout(x)

# result(final input to the transformer(encoder/decoder)) = token embedding + postional encoding (adding vector not concatenating them)

class LayerNormalization(nn.Module):

    def __init__(self, features: int, eps:float=1e-6) -> None: #eps= so that it doesn't become zero
        super().__init__()
        self.eps = eps #to avoid division by zero or extremely small denominators
        self.alpha = nn.Parameter(torch.ones(features))#(control the scale)
         # alpha is a learnable parameter ( cause multiplying by 1 doesnt change anythin initially), during training these get updated through backpropagation
        self.bias = nn.Parameter(torch.zeros(features)) # bias is a learnable parameter
         #control the shift
    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
         # Keep the dimension for broadcasting = keepdim=True
        mean = x.mean(dim = -1, keepdim = True) # (batch, seq_len, 1)  
        # Keep the dimension for broadcasting
        var = x.var(dim=-1, keepdim=True, correction=0) # (batch, seq_len, 1)  #by default uses Bessel's correction,correction=1 (means divide by N-1 not N)
        # eps is to prevent dividing by zero or when std is very small
        #normalize
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        # Apply learnable scale and shift
        return self.alpha * x_normalized + self.bias


class FeedForwardBlock(nn.Module):

   
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        #dff = hidden dimension inside FFN
        #dropout= probability of dropping activations during training
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff) # w1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) # w2 and b2

    def forward(self, x):
        # (batch, seq_len, d_model) --> (batch, seq_len, d_ff) --> (batch, seq_len, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

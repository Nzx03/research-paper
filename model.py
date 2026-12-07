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

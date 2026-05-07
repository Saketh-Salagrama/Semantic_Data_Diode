import torch 
import torch.nn as nn
from transformers import DistilBertModel

class InjectionClassifier(nn.Module):
    def __init__(self):
        super(InjectionClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.Linear = nn.Linear(768, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, input_ids, attention_mask):
        output = self.distilbert(input_ids = input_ids, attention_mask = attention_mask)
        pooled_output = output[0][:, 0]
        x = self.dropout(pooled_output)
        logits = self.Linear(x)
        return self.sigmoid(logits)
print("Model Architecture Initialized")
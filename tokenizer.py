from architecture import InjectionClassifier
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizerFast
from sklearn.model_selection import train_test_split

df = pd.read_csv('training_data.csv')

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['text'].values, df['label'].values, test_size=0.1, random_state=42
)

tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

class InjectionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, index):
        text = str(self.texts[index])
        label = self.labels[index]


        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens = True,
            max_length = self.max_len,
            return_token_type_ids = False,
            padding = 'max_length',
            truncation = True,
            return_attention_mask = True,
            return_tensors = 'pt',
        )
        return {
            'input_ids':encoding['input_ids'].flatten(),
            'attention_mask':encoding['attention_mask'].flatten(),
            'label' : torch.tensor(label, dtype=torch.float)
        }

train_dataset = InjectionDataset(train_texts, train_labels, tokenizer)
val_dataset = InjectionDataset(val_texts, val_labels, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

print(f"Data ready: {len(train_texts)} training samples, {len(val_texts)} validation samples")
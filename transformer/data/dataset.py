import torchtext 
from transformers import BertTokenizer, DataCollatorWithPadding
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
import torch
from torch.utils.data import DataLoader

class NLPDataLoader:
    task_to_keys = {
        "cola": ("sentence", None),
        "mnli": ("premise", "hypothesis"),
        "mrpc": ("sentence1", "sentence2"),
        "qnli": ("question", "sentence"),
        "qqp": ("question1", "question2"),
        "rte": ("sentence1", "sentence2"),
        "sst2": ("sentence", None),
        "stsb": ("sentence1", "sentence2"),
        "wnli": ("sentence1", "sentence2"),
    }   
    def __init__(self, cfg, batch_size=32, max_seq=512, worker_init_fn=None, generator=None):
        self.cfg = cfg
        self.data = cfg.data.data_name
        assert self.data in ['imdb', "agnews", "cola", "sst2", "mrpc", "qqp", "stsb", "mnli", "qnli", "rte", "wnli"], "not implemented dataset"
            
        self.batch_size = batch_size
        self.worker_init_fn = worker_init_fn
        self.generator = generator
        self.max_seq = max_seq
        self.tokenizer = self.get_tokenizer()
        self.train_dataset, self.eval_dataset = self.get_dataset()
        
    def get_vocab_size(self):
        return len(self.tokenizer.vocab)
    
    def get_tokenizer(self):
        return BertTokenizer.from_pretrained(self.cfg.model.ckpt_path,add_special_tokens=True)

    def get_dataset(self):
        if self.data=='imdb':
            self.dataset = list(torchtext.datasets.IMDB(root=data_path, split=split))
            self.num_labels = 1
            self.label_type = torch.float32
        elif self.data=="agnews":
            self.dataset = list(torchtext.datasets.AG_NEWS(root=data_path, split=split))
            self.num_labels = 4
            self.label_type = torch.long
        else:
            raw_datasets = load_dataset('glue', self.data)
        
            
        is_regression = self.data =='stsb'
        if not is_regression:
            label_list = raw_datasets['train'].features['label'].names
            self.num_labels = len(label_list)
            
            self.label2id = {v: i for i, v in enumerate(label_list)}
            self.id2label = {id: label for label, id in self.label2id.items()}
        else:
            self.num_labels = 1
            
        if self.num_labels > 1:
            self.loss = "multi"
        elif self.data == "stsb":
            self.loss = "regression"
        else:
            self.loss = "single"
        
        
        sentence1_key, sentence2_key = self.task_to_keys[self.data]
        
        self.type_vocab_size = len(self.task_to_keys[self.data])
        
        def preprocess_function(examples):
            # Tokenize the texts
            texts = (
                (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
            )
            result = self.tokenizer(*texts, padding=True, max_length=self.max_seq, truncation=True)
            if "label" in examples:
                result["labels"] = examples["label"]
            return result
        
        processed_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            remove_columns=raw_datasets["train"].column_names,
            load_from_cache_file=True
        )

        train_dataset = processed_datasets["train"]
        eval_dataset = processed_datasets["validation_matched" if self.data == "mnli" else "validation"]
        
        return train_dataset, eval_dataset
    
    def get_dataloader(self):
        # 텍스트 전처리 함수
        data_collate_fn = DataCollatorWithPadding(self.tokenizer)
        train_dataloader = DataLoader(
            self.train_dataset, shuffle=True, collate_fn=data_collate_fn, batch_size=self.batch_size, drop_last=True,
            num_workers=4, worker_init_fn=self.worker_init_fn, generator=self.generator
        )
        eval_dataloader = DataLoader(
            self.train_dataset, collate_fn=data_collate_fn, batch_size=self.batch_size, drop_last=True,
            num_workers=4, worker_init_fn=self.worker_init_fn, generator=self.generator
        )
        
        return train_dataloader, eval_dataloader
        
    def encode_text(self,text):
        return self.tokenizer.encode(text, add_special_tokens=True, max_length=self.max_seq, truncation=True)

    def decode_text(self,token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
    
    def check(self):
        for label , text in self.dataset:
            print(f"\nOrigin Text: {label}\n{text}")
            
            encoded_ids = self.encode_text(text)
            decoded_text = self.decode_text(encoded_ids)
            
            print(f"\nDecode Text: \n{decoded_text}")
            
            processed_text = torch.tensor(self.encode_text(text), dtype=torch.int64).unsqueeze(0)
            text_list = pad_sequence(processed_text, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            decoded_text = self.decode_text(text_list.squeeze(0))
            print(f"\nLoader output: \n{decoded_text}")
            break
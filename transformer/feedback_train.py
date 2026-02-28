import torch
from tqdm import tqdm
import os
import hydra
import sys
import datetime
import logging

from data.dataset import NLPDataLoader
from utils import (manual_seed, green, seed_worker, add_file_logger)
from omegaconf import DictConfig
import transformers


import math
import torch
import torch.nn.functional as F
from torch.nn import ModuleList
from torch import nn
from utils import green
import pickle
    
class BertEmbedding(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_dim, padding_idx=0)
        self.position_embeddings = nn.Embedding(cfg.max_len, cfg.hidden_dim)
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, cfg.hidden_dim)
        
        self.layernorm = cfg.layernorm
        
        if self.layernorm:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_dim, eps=1e-12)
        self.dropout = nn.Dropout(cfg.dropout)
    
    def forward(self, sequence, token_type_ids=None, position_ids=None):
        if position_ids is None:
            position_ids = torch.arange(sequence.size(1), dtype=torch.long, device=sequence.device)
            position_ids = position_ids.unsqueeze(0).expand(sequence.size())
        
        embedding_out =  self.word_embeddings(sequence) + self.position_embeddings(position_ids) 
        
        if token_type_ids is not None:
            embedding_out += self.token_type_embeddings(token_type_ids)
        
        if self.layernorm:
            embedding_out = self.LayerNorm(embedding_out)
        
        return self.dropout(embedding_out)

class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.hidden_dim // cfg.n_heads
        assert self.head_dim * self.n_heads == self.hidden_dim, "hidden_dim must be divisible by n_heads"
        
        self.query = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.value = nn.Linear(self.hidden_dim, self.hidden_dim)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.n_heads, self.head_dim)
        x = x.view(new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, input_tensor, attn_mask=None):
        batch_size = input_tensor.size(1)

        # Linear projections
        q = self.query(input_tensor)
        k = self.key(input_tensor)
        v = self.value(input_tensor)
        
        # Split into multiple heads
        q = self.transpose_for_scores(q)
        k = self.transpose_for_scores(k)
        v = self.transpose_for_scores(v)

        # Scaled dot-product attention
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            attn_mask = attn_mask[:, None, None, :]
            attn_mask = (1.0 - attn_mask) * torch.finfo(q.dtype).min
            attn_weights = attn_weights + attn_mask
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        # Concatenate heads
        return attn_output.transpose(1, 2).contiguous().view(-1, batch_size, self.hidden_dim)

class AttnOutput(nn.Module):
    def __init__(self, cfg, feedback_matrix):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.layernorm = cfg.layernorm
        self.feedback_matrix = feedback_matrix
        
        if self.layernorm:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_dim, eps=1e-12)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor, nth) -> torch.Tensor:
        loss = 0
        if nth !=0:
            feedout = hidden_states @ ((self.feedback_matrix[3*nth].t()) @ self.feedback_matrix[3*nth-1]).t()
        hidden_states = self.dense(hidden_states)
        
        if nth !=0:
            loss = torch.nn.MSELoss()(hidden_states, feedout)
        hidden_states = hidden_states + input_tensor
        if self.layernorm:
            hidden_states = self.LayerNorm(hidden_states)
        return hidden_states, loss


class MultiheadAttention(nn.Module):
    def __init__(self, cfg, feedback_matrix):
        super().__init__()
        
        self.self = SelfAttention(cfg)
        self.output = AttnOutput(cfg, feedback_matrix)
    
    def forward(self, input_tensor, attn_mask=None, nth=0):
        self_output = self.self(input_tensor, attn_mask)
        attn_output,loss = self.output(self_output, input_tensor,nth)
        return attn_output, loss


class Intermediate(nn.Module):
    def __init__(self, cfg, feedback_matrix):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_dim, cfg.inter_dim)
        self.intermediate_act_fn = _get_activation_fn(cfg.act)
        self.feedback_matrix = feedback_matrix

    def forward(self, hidden_states: torch.Tensor, nth) -> torch.Tensor:
        feedout = hidden_states @ ((self.feedback_matrix[3*nth+1].t()) @ self.feedback_matrix[3*nth]).t()
        hidden_states = self.dense(hidden_states)
        
        loss = torch.nn.MSELoss()(hidden_states, feedout)
        
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states, loss


class LayerOutput(nn.Module):
    def __init__(self, cfg, feedback_matrix):
        super().__init__()
        self.dense = nn.Linear(cfg.inter_dim, cfg.hidden_dim)
        self.feedback_matrix = feedback_matrix
        
        self.layernorm = cfg.layernorm
        if self.layernorm:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor, nth) -> torch.Tensor:
        feedout = hidden_states @ ((self.feedback_matrix[3*nth+2].t()) @ self.feedback_matrix[3*nth+1]).t()
        hidden_states = self.dense(hidden_states)
        
        loss = torch.nn.MSELoss()(hidden_states, feedout)
        
        hidden_states = hidden_states + input_tensor
        if self.layernorm:
            hidden_states = self.LayerNorm(hidden_states)
        return hidden_states, loss
    

class EncoderLayer(nn.Module):
    def __init__(self, cfg, feedback_matrix):
        super().__init__()
        
        self.attention = MultiheadAttention(cfg, feedback_matrix)

        # Implementation of Feedforward model
        self.intermediate = Intermediate(cfg, feedback_matrix)
        self.output = LayerOutput(cfg, feedback_matrix)
        
    def forward(self, src, attn_mask=None, nth=0):
        attention_output, attention_loss = self.attention(src, attn_mask, nth)

        intermediate_output, intermediate_loss = self.intermediate(attention_output, nth)

        layer_output, output_loss = self.output(intermediate_output, attention_output, nth)

        loss = attention_loss + intermediate_loss + output_loss
        return layer_output, loss


class Encoder(nn.Module):
    def __init__(self, cfg, feedback_matrix, n_layers):
        super().__init__()
        
        self.layer = ModuleList([EncoderLayer(cfg, feedback_matrix) for _ in range(n_layers)])
        self.n_layers = n_layers
        
    def forward(self, src, attn_mask=None):
        output = src
        loss = 0
        for i, mod in enumerate(self.layer):
            output, l = mod(output, attn_mask=attn_mask, nth=i)
            loss += l
        
        return output, loss


class BERT(nn.Module):
    """
    Transformer for language modelling, like GPT.
    kwargs is passed to CustomTransformerEncoderLayer
    """
    def __init__(self, log, cfg, dfa=True, device='cpu', **kwargs):
        super().__init__()
        
        self.log = log
        self.cfg = cfg
        self.out_dim = cfg.out_dim
        
        self.device = device
        self.dfa = dfa    
        
        self.set_feedback()
        self.embeddings = BertEmbedding(cfg)

        self.encoder = Encoder(cfg, self.feedback_matrix, cfg.n_layers)        
        # self.pooler = Pooler(cfg)
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.out_dim)
        
        self.src_mask = None


    def set_feedback(self, feedback = None):
        self.n_dfas = self.cfg.n_layers * (3 if self.cfg.target == 'output' else 6)
        self.log.info(green((f"Using {self.n_dfas} feedbacks for DFA")))
        
        feedback_matrix = []
        
        if feedback:
            feedback_matrix = torch.stack(feedback)
            assert self.n_dfas == feedback_matrix.size(0), "Feedback matrix size missmatch"
        
        else:
            for i in range(self.n_dfas):
                # 0 1 2 3 4 5
                if (i-1)%3==0:
                    Bl = torch.randn(self.cfg.out_dim, self.cfg.inter_dim)
                else:
                    Bl = torch.randn(self.cfg.out_dim, self.cfg.hidden_dim)
                Bl = nn.init.orthogonal_(Bl)
                Bl = torch.nn.functional.normalize(Bl, dim=1)
                print(f"{i} feedback shape : {Bl.shape}")
                assert torch.all(torch.isclose((Bl @ Bl.t()), torch.eye(Bl.size(0)),atol=1e-5)), "F is not left-orthogonal"
                
                # trainable parameter
                Bl = nn.Parameter(Bl,requires_grad=True)
                Bl = Bl.to(self.device)
                
                feedback_matrix.append(Bl)
        
        self.feedback_matrix = torch.nn.ParameterList(feedback_matrix)
        self.log.info(green((f"Making {len(feedback_matrix)} feedbacks parameter for DFA")))
        return feedback_matrix

    def load_pretrained(self, pretrained_state_dict):
        self.log.info(green((f"load pre-trained weight...")))
        
        model_state_dict = self.state_dict()
        
        for pre_key in list(pretrained_state_dict.keys()):
            if pre_key in model_state_dict:
                origin_value = model_state_dict[pre_key]
                pre_value = pretrained_state_dict[pre_key]
                if origin_value.size() != pre_value.size():
                    del pretrained_state_dict[pre_key]
                    self.log.info(f"{pre_key} is removed due to size mismatch")
            else:
                del pretrained_state_dict[pre_key]
                self.log.info(f"{pre_key} is removed because it is not in the model state dict")
                
        self.load_state_dict(pretrained_state_dict,strict=False)
        
    def forward(self, src, attn_mask, token_type_ids, labels=None):
        src = self.embeddings(src, token_type_ids)
            
        output, encoder_loss = self.encoder(src, attn_mask)
            
        # output = self.pooler(output)

        feedout = output @ self.feedback_matrix[-1].t()
        
        output = self.classifier(output)
        
        classifier_loss = torch.nn.MSELoss()(output,feedout)
        
        loss = encoder_loss + classifier_loss

        return output, loss

def _get_activation_fn(activation):
    return F.gelu

def calculate_identity(model):
    
    iden_loss = 0.
    for name, param in model.named_parameters():
        if param.requires_grad:
            p = param
            matrix = p @ p.T
            
            iden_loss += torch.nn.MSELoss()(matrix, torch.eye(matrix.size(0)).to(matrix.device))
    
    return iden_loss
        

def calculate_matrix(model):
    loss = 0.
    
    target = 0
    for i in range(model.encoder.n_layers):
        for name, module in model.encoder.layer[i].named_modules():
            if ('dense' in name) and isinstance(module, nn.Linear):
                if target!=0:
                    loss += torch.nn.MSELoss()(module.weight, model.feedback_matrix[target].t() @ model.feedback_matrix[target-1])
                
                target +=1
    return loss
        
        
@hydra.main(version_base=None, config_path='conf', config_name='feed_cfg')
def main(cfg: DictConfig) -> None:
    print(cfg)
    manual_seed(cfg.seed)
    
    execution_time = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))
    log = logging.getLogger(__name__)
    log = add_file_logger(cfg, log, execution_time)
        
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = cfg.device

    EPOCHS = cfg.trainer.epoch
    BATCH = cfg.trainer.optimizer.batch
    LR = cfg.trainer.optimizer.lr
    MAX_LEN = cfg.model.max_len
    
    # Dataloader
    log.info(green('Data preprocessing...'))
 
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    
    dataset = NLPDataLoader(cfg, batch_size= BATCH, max_seq= MAX_LEN, worker_init_fn = seed_worker, generator=g)
    train_loader, _ = dataset.get_dataloader()
    cfg.model.out_dim = dataset.num_labels
    cfg.model.vocab_size = dataset.get_vocab_size()
    cfg.model.type_vocab_size = dataset.type_vocab_size
    cfg.model.loss = dataset.loss
    
    log.info(green("Done!"))
        
    # Model
    log.info(green("Training feedback"))
    
    model = BERT(log, cfg.model, dfa=True, device=device)
    
    if cfg.model.pretrained:
        pretrained_model = transformers.BertModel.from_pretrained(cfg.model.ckpt_path) 
        model_state_dict = pretrained_model.state_dict()
        
        model.load_pretrained(model_state_dict)
    
    for name, param in model.named_parameters():
        if 'feedback_matrix' not in name:
            param.requires_grad_(False)
        log.info(f"{name} requires_grad : {param.requires_grad}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    model.to(device)

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.
        with tqdm(train_loader, unit="batch") as pbar:
            for data in pbar:
                pbar.set_description(f"Epoch {epoch+1}")
                labels, seqs, attn_mask, token_type_id = data['labels'].to(device), data['input_ids'].to(device), data['attention_mask'].to(device), data['token_type_ids'].to(device)
                
                optimizer.zero_grad()
                output, loss = model(seqs, attn_mask, token_type_id, labels)
                
                iden_loss = calculate_identity(model)
                if cfg.use_iden:
                    loss = loss + iden_loss
                
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                
                pbar.set_postfix({
                    'loss': loss.item(),
                    'iden_loss' : iden_loss.item()
                    })
                
        train_loss = train_loss/len(train_loader)
        
        print(f"{epoch} TRAIN_LOSS : {train_loss:.4f}")

        if epoch==0:
            save_name = f"{os.path.join(cfg.output_path, 'feedback0.pkl')}"
            feedback = {key: value.cpu() for key, value in model.feedback_matrix.state_dict().items()}
            with open(save_name, 'wb') as f:
                pickle.dump(feedback, f)
    
    save_name = f"{os.path.join(cfg.output_path, 'feedback.pkl')}"
    feedback = {key: value.cpu() for key, value in model.feedback_matrix.state_dict().items()}
    with open(save_name, 'wb') as f:
        pickle.dump(feedback, f)
    
if __name__=='__main__':
    sys.argv.append("hydra.job.chdir=False")
    main()
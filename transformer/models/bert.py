import math
import torch
import torch.nn.functional as F
from torch.nn import ModuleList
from torch import nn
from .dfa_backend import DFALayer, DFA
import copy
from utils import green
    
    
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
        self.dropout = nn.Dropout(cfg.dropout)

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
            # attn_weights = attn_weights.masked_fill(attn_mask == 0, float('-inf'))
            attn_mask = attn_mask[:, None, None, :]
            attn_mask = (1.0 - attn_mask) * torch.finfo(q.dtype).min
            attn_weights = attn_weights + attn_mask
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        # Concatenate heads
        return attn_output.transpose(1, 2).contiguous().view(-1, batch_size, self.hidden_dim)


class AttnOutput(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layernorm = cfg.layernorm
        
        if self.layernorm:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_dim, eps=1e-12)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        if self.layernorm:
            hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class MultiheadAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.self = SelfAttention(cfg)
        self.output = AttnOutput(cfg)
        self.dropout = nn.Dropout(cfg.dropout)
    
    def forward(self, input_tensor, attn_mask=None):
        self_output = self.self(input_tensor, attn_mask)
        attn_output = self.output(self_output, input_tensor)
        return attn_output


class Intermediate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_dim, cfg.inter_dim)
        self.intermediate_act_fn = _get_activation_fn(cfg.act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


class LayerOutput(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dense = nn.Linear(cfg.inter_dim, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        
        self.layernorm = cfg.layernorm
        if self.layernorm:
            self.LayerNorm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = hidden_states + input_tensor
        if self.layernorm:
            hidden_states = self.LayerNorm(hidden_states)
        return hidden_states
    

class EncoderLayer(nn.Module):
    def __init__(self, cfg, dfa):
        super().__init__()
        
        self.attention = MultiheadAttention(cfg)
        self.intermediate = Intermediate(cfg)
        self.output = LayerOutput(cfg)
        self.dfa = dfa
        self.dfas = []
        if self.dfa:
            self.dfas = [DFALayer(name='attention'), DFALayer(name='intermediate'), DFALayer(name='output')]
        
    def forward(self, src, attn_mask=None):
        attention_output = self.attention(src, attn_mask=attn_mask)
        if self.dfa:
            attention_output = self.dfas[0](attention_output)

        intermediate_output = self.intermediate(attention_output)
        if self.dfa:
            intermediate_output = self.dfas[1](intermediate_output)

        layer_output = self.output(intermediate_output, attention_output)
        if self.dfa:
            layer_output = self.dfas[-1](layer_output)

        return layer_output


class Encoder(nn.Module):
    def __init__(self, layer, n_layers):
        super().__init__()
        
        self.layer = ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.n_layers = n_layers
        
    def forward(self, src, attn_mask=None):
        output = src
        for mod in self.layer:
            output = mod(output, attn_mask=attn_mask)
        
        return output


class BERT(nn.Module):
    """
    Transformer for language modelling, like GPT.
    kwargs is passed to CustomTransformerEncoderLayer
    """
    def __init__(self, log, cfg, use_dfa=False, no_training=False, dfa_after_vocab=True,
                 device='cpu', feedback=None, **kwargs):
        super().__init__()
        self.embeddings = BertEmbedding(cfg)

        layer = EncoderLayer(cfg, use_dfa)
        self.encoder = Encoder(layer, cfg.n_layers)        
        self.classifier = nn.Linear(cfg.hidden_dim, cfg.out_dim)

        self.log = log
        self.cfg = cfg
        self.use_dfa = use_dfa
        self.out_dim = cfg.out_dim
        
        self.no_training = no_training
        self.device = device
            
        self.dfa_after_vocab = dfa_after_vocab

        self.apply(self.init_weights)
        
        self.src_mask = None
        if self.use_dfa:
            self.set_feedback(feedback)
            if cfg.weight_matching:
                self.set_weight()

    def init_weights(self,m):
        init_range = 0.01
        if isinstance(m, (nn.Linear, nn.Embedding)):
            if self.cfg.init =='uniform':
                nn.init.uniform_(m.weight, -init_range, init_range)
            else:
                nn.init.normal_(m.weight)
                
            if isinstance(m, nn.Linear) and (m.bias is not None):
                nn.init.zeros_(m.bias)
                
        elif isinstance(m, nn.LayerNorm):
            m.weight.data.fill_(1.0)       
            m.bias.data.zero_()

    def set_feedback(self, feedback = None):
        dfas = [] 
        for layer in self.encoder.layer:
            dfas += [dfalayer for dfalayer in layer.dfas]    
        self.n_dfas = len(dfas)
        self.log.info(green((f"Using {self.n_dfas} feedbacks for DFA")))
        
        self.n_dfas_per_layer = len(self.encoder.layer[0].dfas)
        
        feedback_matrix = []
        
        if feedback:
            for key, value in feedback.items():
                value = torch.nn.functional.normalize(value, dim=1)
                feedback_matrix.append(value.to(self.device))
                
            assert self.n_dfas == len(feedback_matrix), "Feedback matrix size missmatch"
        
        else:
            for i in range(self.n_dfas):
                # 0 1 2 3 4 5
                if (i%self.n_dfas_per_layer)==(self.n_dfas_per_layer-2):
                    Bl = torch.randn(self.cfg.out_dim, self.cfg.inter_dim)
                else:
                    Bl = torch.randn(self.cfg.out_dim, self.cfg.hidden_dim)
                Bl = nn.init.orthogonal_(Bl)
                Bl = torch.nn.functional.normalize(Bl, dim=1)
                
                assert torch.all(torch.isclose((Bl @ Bl.t()), torch.eye(Bl.size(0)),atol=1e-5)), "F is not left-orthogonal"
                Bl = Bl.to(self.device)
                
                feedback_matrix.append(Bl)
        
        self.feedback_matrix = feedback_matrix
        self.log.info(green((f"Making {len(feedback_matrix)} feedbacks for DFA")))
        self.DFA = DFA(dfas, no_training=self.no_training, batch_dims=(0,1), feedback_matrix=self.feedback_matrix)
        return feedback_matrix

    def set_weight(self):
        self.log.info(green(f"Set weight initialize from feedback"))
        target = 0
        for i in range(self.cfg.n_layers):
            for j in range(self.n_dfas_per_layer):
                # if j==(self.n_dfas_per_layer-2):
                #     self.encoder.layer[i].intermediate.dense.weight.data.copy_(self.feedback_matrix[target].t() @ self.feedback_matrix[target-1])
                # elif j==(self.n_dfas_per_layer-1):
                #     self.encoder.layer[i].output.dense.weight.data.copy_(self.feedback_matrix[target].t() @ self.feedback_matrix[target-1])
                if j==0 and i!=0:
                    self.encoder.layer[i].attention.output.dense.weight.data.copy_(self.feedback_matrix[target].t() @ self.feedback_matrix[target-1]) 
                elif j==(self.n_dfas_per_layer-2):
                    self.encoder.layer[i].intermediate.dense.weight.data.copy_(self.feedback_matrix[target].t() @ self.feedback_matrix[target-1])
                elif j==(self.n_dfas_per_layer-1):
                    self.encoder.layer[i].output.dense.weight.data.copy_(self.feedback_matrix[target].t() @ self.feedback_matrix[target-1])
                target +=1
        
        self.classifier.weight.data.copy_(self.feedback_matrix[-1])
        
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
        criterion = None
        src = self.embeddings(src, token_type_ids)
            
        output = self.encoder(src, attn_mask)
            
        output = self.classifier(output)
        if self.use_dfa:
            output = self.DFA(output)

        output = output.mean(dim=1)
        if self.cfg.loss =="multi":
            criterion = torch.nn.CrossEntropyLoss()
            
        elif self.cfg.loss =="single":
            criterion = torch.nn.BCEWithLogitsLoss()
            output = output.squeeze(-1)
            
        elif self.cfg.loss =='regression':
            criterion = torch.nn.MSELoss()
            output = output.squeeze(-1)

        loss = criterion(output,labels)

        if self.cfg.loss =="multi":
            output = torch.argmax(output.data, dim=-1)
            
        return output, loss 

def _get_activation_fn(activation):
    return F.gelu



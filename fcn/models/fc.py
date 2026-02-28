import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .dfa_backend import DFA, DFALayer
from .utils import SVD
import os
import pickle

class FullyConnected(nn.Module):
    def __init__(self, cfg, log, input_dim=784, output_dim=10,
                 training_method='DFA', shallow= False,
                 seed=1, device='cpu',
                 feed_scale=1.):
        super(FullyConnected, self).__init__()
        
        self.cfg = cfg
        self.log = log
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.training_method = training_method
        self.hidden_dim = cfg.hidden_dim
        self.weight_init = cfg.init
        self.feed_init = cfg.feed_init
        self.last_feed_init = cfg.last_feed_init
        self.feed_norm = cfg.feed_norm
        self.dropout = cfg.dropout
        self.feed_scale = feed_scale
        self.n_layers = cfg.n_layers
        self.shallow = shallow
        
        if cfg.activation=='relu':
            self.activation = torch.relu
        elif cfg.activation=='tanh':
            self.activation = torch.tanh
        elif cfg.activation=='linear':
            self.activation = lambda x : x
        else:
            self.activation = None
        self.seed = seed
        self.feed_seed = cfg.feed_seed
        self.device = device

        self.layers = nn.ModuleList()
        lin = nn.Linear(input_dim, self.hidden_dim, bias=False)
        self.layers.append(lin)
        
        for l in range(self.n_layers-2): 
            lin = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            self.layers.append(lin)

        lin = nn.Linear(self.hidden_dim, output_dim, bias=False)
        self.layers.append(lin)


        if self.cfg.pretrained:
            self.load_weight(weight_path= self.cfg.weight_path)
        else:
            self.init_weight()
        
        if self.training_method == "DFA":
            self.dfa_layers = nn.ModuleList()
            for l in range(self.n_layers-1): 
                self.dfa_layers.append(DFALayer())                

            feedback = None
            if cfg.load_feed:
                feedback = self.load_feedback(feed_path= cfg.feed_path)
            self.set_feedback(feedback=feedback)

            if self.cfg.weight_matching:
                self.set_weight_matching()
    
    def init_weight(self,init=None):
        
        if init:
            self.weight_init = init
            
        with torch.no_grad():
            for layer in self.layers:
                if self.weight_init == 'guassian' :
                    nn.init.normal_(layer.weight, mean=0, std=1/np.sqrt(layer.weight.size(0)))
                elif self.weight_init == 'orthogonal' :
                    nn.init.orthogonal_(layer.weight)
                elif self.weight_init == 'zero' :
                    nn.init.constant_(layer.weight, 0)
                elif self.weight_init == 'xavier' :
                    nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
                elif self.weight_init == "kaiming" :  
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                elif self.weight_init == "uniform":
                    nn.init.uniform_(layer.weight, -0.01, 0.01)
                else: ## RANDOM weight
                    pass
    
    def load_weight(self, weight_path):
        self.log.info(f"load {weight_path} pre-trained weight...")
        
        assert os.path.exists(weight_path), f"{weight_path} is wrong"
        model_state_dict = torch.load(weight_path, map_location='cpu')['model_state_dict']

        for l in range(len(self.layers)):
            layer_name = 'layers.{}.weight'.format(l)
            
            if self.layers[l].weight.data.size() != model_state_dict[layer_name].size():
                del model_state_dict[layer_name]
                self.log.info(f"remove weight {layer_name}")
                
        self.load_state_dict(model_state_dict,strict=False)
        
        
    def set_weight_matching(self,last_layer=True, scale=None):
        self.log.info(f"initializing weight-matching using feedback")
        with torch.no_grad():
            for il, layer in enumerate(self.layers[1:]):
                if il == len(self.layers)-2:
                    if last_layer:
                        assert layer.weight.data.shape == self.feedback_matrix[-1].shape, f"mismatch between {il}th weight and feedback"
                        layer.weight.data.copy_(self.feedback_matrix[-1])
                else:
                    copy_weight = self.feedback_matrix[il+1].t() @ self.feedback_matrix[il]
                    assert layer.weight.data.shape == copy_weight.shape, f"mismatch between {il}th {layer.weight.data.shape} weight and {copy_weight.shape} feedback"
                    layer.weight.data.copy_(copy_weight)
                
                for i, w in enumerate(layer.weight.data):
                    layer.weight.data[i].div_(w.norm())
    
    
    def get_dist(self, dist, output_dim, hidden_dim):
        if dist == 'random':
            Bl = torch.randn(output_dim, hidden_dim)
            
        elif dist == 'gaussian':
            Bl = torch.randn(output_dim, hidden_dim)
            Bl = nn.init.normal_(Bl, mean=0, std= 1/np.sqrt(hidden_dim))
            
        elif dist == 'uniform':
            Bl = 2*torch.rand(output_dim, hidden_dim)-1
            
        elif dist == 'orthogonal':
            Bl = torch.randn(output_dim, hidden_dim)
            Bl = nn.init.orthogonal_(Bl)
        
        elif dist == 'exponential':
            Bl = torch.tensor(np.random.exponential(size=(output_dim, hidden_dim)), dtype= torch.float32)
            
        elif dist == 'log':
            Bl = torch.tensor(np.random.lognormal(size=(output_dim, hidden_dim)), dtype= torch.float32)
        else:
            raise NotImplementedError
        
        return Bl
    
    
    def set_feedback(self, feedback=None, last_init=False):
        torch.manual_seed(self.feed_seed)
        
        # load_feedback
        
        if feedback is not None:
            feedback_matrix = feedback
            for _ in range(self.n_layers-1-feedback_matrix.size(0)):
                self.log.info(f"add feedback layer")
                Bl = self.get_dist(self.feed_init, self.output_dim, self.hidden_dim).unsqueeze(0)
                feedback_matrix = torch.cat([feedback_matrix, Bl])
            
        else:
            Bs = []
            
            for i in range(self.n_layers-1):
                if self.feed_init == "svd":
                    W = self.layers[i+1].weight.data
                    if self.n_layers == 2:
                        Bl = W
                    else:
                        if i == 0:
                            us, v = SVD(W, self.output_dim)
                            us = us.t()
                            Bl = us
                        else:
                            Bl = us
                            if i < self.n_layers-2:
                                us =  torch.pinverse(us.t()) @ W
                    
                else :
                    Bl = self.get_dist(self.feed_init, self.output_dim, self.hidden_dim)
                
                Bs.append(Bl)

            feedback_matrix = torch.stack(Bs)
            
        if last_init:
            feedback_matrix[-1] = self.get_dist(self.feed_init, self.output_dim, self.hidden_dim)

        if self.feed_norm:
            for i in range(feedback_matrix.size(0)):
                feedback_matrix[i] = torch.nn.functional.normalize(feedback_matrix[i], dim=1)
                if feedback is None:
                    assert torch.all(torch.isclose((feedback_matrix[i] @ feedback_matrix[i].t()), torch.eye(feedback_matrix[i].size(0)),atol=1e-5)), "F is not left-orthogonal"

        for i in range(feedback_matrix.size(0)):
            feedback_matrix[i] = self.feed_scale * feedback_matrix[i]
    
        torch.manual_seed(self.seed)    #reset the seed same as before
        self.feedback_matrix = feedback_matrix
        feedback_matrix = feedback_matrix.to(self.device)
        self.dfa = DFA(self.dfa_layers, no_training=(self.training_method == 'SHALLOW'), feedback_matrix=feedback_matrix, rp_device = self.device)
        
        return feedback_matrix
    
    def load_feedback(self, feed_path):
        assert os.path.exists(feed_path), f"{feed_path} is wrong"
        self.log.info(f"load {feed_path} feedback")
        with open(feed_path, 'rb') as f:
            loaded_feed = pickle.load(f)
        
        feedback = torch.stack([value for _,value in loaded_feed.items()])
            
        return feedback
    
    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        for l in range(self.n_layers-1):
            x = self.layers[l](x)
            
            if self.activation:
                x = self.activation(x)
                
            if self.dropout:
                x = F.dropout(x, p=self.dropout)
            
            if self.training_method =="DFA":
                x = self.dfa_layers[l](x)
        
        x = self.layers[-1](x)
        
        if self.training_method == "DFA":
            x = self.dfa(x)
        
        if self.output_dim == 1:
            return x.squeeze(1)
        return x    

        
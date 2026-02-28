import sys
import os
import numpy as np
import datetime
import logging

import torch
import torch.nn as nn
from tqdm import tqdm
import pickle
import hydra
from omegaconf import DictConfig

from models.fc import FullyConnected
from utils import manual_seed, add_file_logger
from data.utils import get_dataset

class FC_TO_FEED(nn.Module):
    def __init__(self, input_dim=784, output_dim=10, hidden_dim=10, 
                 weight_init='UNIFORM', activation='relu', 
                 n_layers=2, device='cpu',teacher=None):
        super(FC_TO_FEED, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.weight_init = weight_init
        self.teacher = teacher

        if activation=='relu':
            self.activation = torch.relu
        elif activation=='tanh':
            self.activation = torch.tanh
        elif activation=='linear':
            self.activation = lambda x : x
        else:
            self.activation = None
        self.n_layers = n_layers
        self.device = device

        # 1th layer
        self.layers = nn.ModuleList()
        lin = nn.Linear(input_dim, hidden_dim, bias=False)
        
        lin.weight.requires_grad = False
        self.layers.append(lin)
        
        self.feedback = nn.ModuleList()
        
        for l in range(n_layers-1): 
            lin = nn.Linear(hidden_dim, output_dim, bias=False)
            self.feedback.append(lin)

        self.set_init()
        
    def forward(self, input, criterion):
        input = input.reshape(input.shape[0], -1)
        loss = 0
        x = input
        for i in range(self.n_layers):
            if i ==0:
                x = self.layers[i](x)
                
            elif i == (self.n_layers-1):
                x = self.feedback[-1](x)
            else:
                x = x @ ((self.feedback[i].weight.t())@ (self.feedback[i - 1].weight)).t()
            
            
            if self.teacher and i !=(self.n_layers-1) and i!=0:
                y = self.teacher.layers[i](x)
                
                assert y.size() == x.size(), f"teacher output {y.size()}, student output {x.size()} does not match the shape."
                if i != (self.n_layers-1):
                    loss += criterion(x,y)
            
        if self.output_dim == 1:
            return x.squeeze(1)
        
        return x, loss

    def set_init(self,init=None):
        
        if init:
            self.weight_init = init

        for layer in self.feedback:
            if self.weight_init == 'GAUSSIAN' :
                nn.init.normal_(layer.weight, mean=0, std=1/np.sqrt(layer.weight.size(0)))
            elif self.weight_init == 'ORTHOGONAL' :
                nn.init.orthogonal_(layer.weight)
            elif self.weight_init == 'ZERO' :
                nn.init.constant_(layer.weight, 0)
            elif self.weight_init == 'XAVIER' :
                nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
            elif self.weight_init == "KAIMING" :  
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            elif self.weight_init == "UNIFORM":
                nn.init.uniform_(layer.weight, -0.01, 0.01)
            else: ## RANDOM weight
                pass
        
def calculate_identity(model):
    
    regu_loss = 0.
    
    for name,param in model.feedback.named_parameters():
        p = param
        matrix = p @ p.T
        regu_loss += torch.nn.MSELoss()(matrix, torch.eye(matrix.size(0),device=param.device))
    return regu_loss


@hydra.main(version_base=None, config_path='conf', config_name='feed_cfg')
def main(cfg: DictConfig) -> None:
    print(cfg)
    manual_seed(cfg.seed)
    
    execution_time = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))
    log = logging.getLogger(__name__)
    log = add_file_logger(cfg, log, execution_time)
    
    device = cfg.device
    
    train_data, _ = get_dataset(cfg.data.data_name, train=True)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size= cfg.trainer.optimizer.batch, shuffle=True,drop_last=True)
    
    # Temp
    assert os.path.exists(cfg.model.weight_path), f"{cfg.model.weight_path} is not exists"
    
    state_dict = torch.load(cfg.model.weight_path, map_location='cpu')
    
    cfg.model.output_dim = train_data.num_classes
    input_dim = 32*32*3
    # teacher = state_dict['model']
    teacher = FullyConnected(cfg= cfg.model, log= log, input_dim= input_dim, output_dim= cfg.model.output_dim, 
                               training_method= 'BP', seed= cfg.seed, device= device,
                            )
    for param in teacher.parameters():
        param.requires_grad = False
    weight_state_dict = state_dict['model_state_dict']
    
    student = FC_TO_FEED(input_dim=input_dim, hidden_dim=teacher.hidden_dim, n_layers=teacher.n_layers, output_dim= cfg.model.output_dim,
                         activation=teacher.activation, teacher=teacher, device= device)
    print(student)
    
    with torch.no_grad():
        student.layers[0].weight.data.copy_(weight_state_dict['layers.0.weight'])
    
    
    optimizer = torch.optim.Adam(student.parameters(), lr = cfg.trainer.optimizer.lr)
    criterion = torch.nn.MSELoss()
    
    student.to(device)
    
    for epoch in range(cfg.trainer.epoch+1):
        student.train()
        total_loss = 0
        total_iden_loss = 0
        total_recon_loss = 0
        
        for data in tqdm(train_loader):
            input = data[0].to(device)
            
            optimizer.zero_grad()
            
            output, recon_loss = student(input, criterion)
            
            iden_loss = calculate_identity(student)
            
            loss = recon_loss + iden_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_iden_loss += iden_loss.item()
            total_recon_loss += recon_loss.item()
        
        total_loss /= len(train_loader)
        total_iden_loss /= len(train_loader)
        total_recon_loss /= len(train_loader)
    
        print(f"{epoch} TRAIN LOSS : {total_loss:.4f}, RECON LOSS : {total_recon_loss:.4f}, IDEN LOSS : {total_iden_loss:.4f}")
    
    save_name = f"{os.path.join(cfg.output_path, 'feedback.pkl')}"
    feedback = {key: value.cpu() for key, value in student.feedback.state_dict().items()}
    with open(save_name, 'wb') as f:
        pickle.dump(feedback, f)
    

if __name__=='__main__':
    sys.argv.append("hydra.job.chdir=False")
    main()

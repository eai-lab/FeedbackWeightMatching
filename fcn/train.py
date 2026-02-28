import os
import sys

import torch
from copy import deepcopy
import wandb
from tqdm import tqdm
import hydra
from omegaconf import OmegaConf
import datetime
import logging
import pickle

from utils import manual_seed, green, seed_worker, add_file_logger, CsvLogger
from models.fc import FullyConnected
from models.alignment import AlignmentMeasurement
from data.utils import get_dataloader

def validate(model, test_loader, device, criterion):
    model.eval()
    val_loss = 0.0
    val_acc = 0
    with torch.no_grad():
        for data in tqdm(test_loader,leave=False):
            imgs, target = data[0].to(device), data[1].to(device)
            output = model(imgs)
            loss = criterion(output, target)

            val_loss += loss.item()
            _, preds = torch.max(output.data, 1)
            # total acc
            val_acc += (preds==target).sum().item()
            
        val_loss = val_loss/len(test_loader)
        val_acc = 100. * val_acc/len(test_loader.dataset)
        
    return val_loss, val_acc


@hydra.main(version_base=None, config_path='conf', config_name='cfg')
def main(cfg):
    print(cfg)
    manual_seed(cfg.seed)

    execution_time = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))
    log = logging.getLogger(__name__)
    log = add_file_logger(cfg, log, execution_time)

    run_project = cfg.logger.project
    resume_epoch = -1
    run_id = None
    wandb_resume = False
    if cfg.resume:
        resume_path = os.path.join(cfg.output_path, f'last{cfg.seed}.pth')
        print(f"resume_checkpoint path : {resume_path}")
        
        assert os.path.exists(resume_path), f"resume_path {resume_path} is not exist"
        
        model_state_dict = torch.load(resume_path)
        resume_epoch = model_state_dict['epoch']
        resume_weight = model_state_dict['model_state_dict']
        if 'run_id' in model_state_dict.keys():
            run_id = model_state_dict['run_id']
            run_project = model_state_dict['run_project']
            wandb_resume = "allow"
        print(f"resume learning from {resume_epoch} epoch")
                
    if cfg.code_test !=True:
        wandb.init(
            entity='walk1009',
            project=run_project,
            name = cfg.logger.name,
            config = OmegaConf.to_container(cfg, resolve=True),
            resume = wandb_resume,
            id = run_id,
            mode=cfg.logger.mode
        )
        csvlogger = CsvLogger(cfg)
        
    device = cfg.device

    # Dataloader
    log.info(green('Data preprocessing...'))
 
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    
    train_loader, val_loader = get_dataloader(cfg, train=True, seed_worker=seed_worker)
    if cfg.trainer.bp_update:
        bp_train_loader, bp_val_loader = get_dataloader(cfg, train=True, seed_worker=seed_worker)
        
    IMG_SIZE = 32*32*3
        
    OUTPUT_DIM = val_loader.dataset.num_classes
        
    # Model
    if cfg.trainer.dfa:
        log.info(green("Training DFA model"))
        model = FullyConnected(cfg= cfg.model, log= log, input_dim= IMG_SIZE, output_dim= OUTPUT_DIM, 
                               training_method= "DFA", seed= cfg.seed, device= device,
                            )
        
        bp_model = FullyConnected(cfg= cfg.model, log= log, input_dim= IMG_SIZE, output_dim= OUTPUT_DIM, 
                               training_method= 'BP', seed= cfg.seed, device= device,
                            )
            
    else:
        log.info(green("Training BP model"))
        model = FullyConnected(cfg= cfg.model, log= log, input_dim= IMG_SIZE, output_dim= OUTPUT_DIM, 
                               training_method= 'BP', seed= cfg.seed, device= device,
                            )
    
    if cfg.resume:
        model.load_state_dict(resume_weight)
    
    if cfg.trainer.optimizer.optim =='sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr = cfg.trainer.optimizer.lr, weight_decay = cfg.trainer.optimizer.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr = cfg.trainer.optimizer.lr, weight_decay = cfg.trainer.optimizer.weight_decay)
        
    criterion = torch.nn.CrossEntropyLoss()
    # print(model)
    
    best_acc = 0
    model.to(device)
    if cfg.trainer.dfa:
        alignment = AlignmentMeasurement(model=model, bp_device=device)

    for epoch in range(cfg.trainer.epoch):
        origin_state = deepcopy(model.state_dict())
        if epoch <= resume_epoch:
            continue
        model.train()
        train_loss = 0.
        train_acc = 0.
        metric_info = {}
        
        for data in tqdm(train_loader,leave=False):
            imgs, target = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()
            output = model(imgs)
            loss = criterion(output, target)
            
            loss.backward()

            optimizer.step()

            _, preds = torch.max(output.data, 1)

            train_loss += loss.item()
            train_acc += (preds ==target).sum().item()
            
        train_loss = train_loss/len(train_loader)
        train_acc = 100. * train_acc/(len(train_loader.dataset))
        
        if cfg.trainer.dfa:
            grad_alignment, grads = alignment.measure_alignment(imgs, target, criterion)
            weight_alignment = alignment.calc_weight_alignments()
        

        val_loss, val_acc  = validate(model, val_loader, device, criterion)
        print(f" {epoch} TRAIN_LOSS : {train_loss:.4f}, TRAIN_ACC : {train_acc:.2f}")
        print(f" {' '*len(str(epoch))} VAL_LOSS   : {val_loss:.4f}, VAL_ACC   : {val_acc:.2f}")
    
        if cfg.code_test !=True:
            if best_acc < val_acc:
                best_acc = val_acc
                checkpoint = {
                    'model' : model,
                    'model_state_dict' : model.state_dict(),
                    'best_acc': val_acc,
                    'epoch' : epoch,
                    'run_id' : wandb.run.id,
                    'run_project' : wandb.run.project,
                }
                torch.save(checkpoint, os.path.join(cfg.output_path,f'best{cfg.seed}.pth'))
                print(f"{epoch}save best acc {best_acc:.2f}, {cfg.output_path}")
            torch.save(checkpoint, os.path.join(cfg.output_path,f'last{cfg.seed}.pth'))

            metric_info['lr/lr'] = optimizer.param_groups[0]['lr']
            metric_info['train/loss'] = train_loss
            metric_info['train/acc'] = train_acc
            metric_info['val/loss'] = val_loss
            metric_info['val/acc'] = val_acc
            metric_info['best/acc'] = best_acc
            
            for i, (_, param) in enumerate(model.named_parameters()):
                metric_info[f'weight/{i}th weight norm'] = param.norm().item()
                
            if cfg.trainer.dfa:
                for key in grad_alignment.keys():
                    metric_info[f"grad_align/{key}"] = grad_alignment[key]
                    
                for i in range(len(weight_alignment['layers'])):
                    metric_info[f"weight_align/layer{i+2}"] = weight_alignment['layers'][i]
            
            
        if cfg.trainer.bp_update:
            with torch.no_grad():
                bp_model.load_state_dict(origin_state) 
            bp_model.to(device)
            bp_model.train()
            if cfg.trainer.optimizer.optim =='sgd':
                bp_optimizer = torch.optim.SGD(bp_model.parameters(), lr = cfg.trainer.optimizer.lr, weight_decay = cfg.trainer.optimizer.weight_decay)
            else:
                bp_optimizer = torch.optim.AdamW(bp_model.parameters(), lr = cfg.trainer.optimizer.lr, weight_decay = cfg.trainer.optimizer.weight_decay)
                
            for bp_epoch in range(cfg.trainer.bp_update):
                bp_train_loss = 0.
                bp_train_acc = 0.
                
                
                for bp_data in bp_train_loader:
                    bp_imgs, bp_target = bp_data[0].to(device), bp_data[1].to(device)
                    
                    bp_optimizer.zero_grad()
                    bp_output = bp_model(bp_imgs)
                    bp_loss = criterion(bp_output, bp_target)
                    bp_loss.backward()
                    bp_optimizer.step()
                    
                    _, bp_preds = torch.max(bp_output.data, 1)
                    bp_train_loss += bp_loss.item()
                    bp_train_acc += (bp_preds == bp_target).sum().item()

            
                bp_train_loss = bp_train_loss/len(bp_train_loader)
                bp_train_acc = 100. * bp_train_acc/(len(train_loader.dataset))
                
                bp_val_loss, bp_val_acc  = validate(bp_model, bp_val_loader, device, criterion)
                print(f"bp_update {epoch}")
                print(f" {' '*len(str(epoch))} BP TRAIN_LOSS : {bp_train_loss:.4f}, TRAIN_ACC : {bp_train_acc:.2f}")
                print(f" {' '*len(str(epoch))} BP VAL_LOSS   : {bp_val_loss:.4f}, VAL_ACC   : {bp_val_acc:.2f}")
                
                metric_info[f'train/bp_train_loss_{bp_epoch+1}'] =  bp_train_loss
                metric_info[f'train/bp_train_acc_{bp_epoch+1}'] =  bp_train_acc
                metric_info[f'val/bp_val_loss_{bp_epoch+1}'] = bp_val_loss
                metric_info[ f'val/bp_val_acc_{bp_epoch+1}'] =  bp_val_acc
                  
        if not cfg.code_test:      
            wandb.log(metric_info, step=epoch)  
            csvlogger.log(epoch, metric_info)
            
    if not cfg.code_test:
        csv_name = f"{os.path.join(cfg.output_path, f'{cfg.seed}.csv')}"
        csvlogger.save_to_csv(csv_name)
        print(f"save csv file {csv_name}")
        
        if cfg.trainer.dfa:
            feedback = {i: value.cpu() for i, value in enumerate(model.feedback_matrix)}
            with open(os.path.join(cfg.output_path, f"feedback{cfg.seed}.pkl"), 'wb') as f:
                pickle.dump(feedback, f)

if __name__=='__main__':
    sys.argv.append("hydra.job.chdir=False")
    main()
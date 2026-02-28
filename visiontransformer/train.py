import torch
import wandb
from tqdm import tqdm
import os
import evaluate
import hydra
import sys
import datetime
import logging
import pickle

import torch
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf
import timm

from models.vit import VisionTransformer
from models.alignment import AlignmentMeasurement
from models.utils import load_feedback
from data.utils import get_dataloader
from utils import (manual_seed, green, seed_worker, add_file_logger, CsvLogger)

def validate(cfg, model, test_loader, metric):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for data in tqdm(test_loader,leave=False):
            imgs, labels = data[0].to(cfg.device), data[1].to(cfg.device)
                
            logits, loss= model(imgs, labels)
                
            output = torch.argmax(logits,dim=1)
            val_loss += loss.item()
            
            metric.add_batch(
                    predictions=output,
                    references=labels,
                )

        val_loss = val_loss/len(test_loader)
        val_score = metric.compute()
        
    return val_loss, val_score


@hydra.main(version_base=None, config_path='conf', config_name='cfg')
def main(cfg: DictConfig) -> None:
    print(cfg)
    manual_seed(cfg.seed)
    
    execution_time = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))
    log = logging.getLogger(__name__)
    log = add_file_logger(cfg, log, execution_time)

    run_project = cfg.logger.project
    run_id = None
    wandb_resume = False
                
    if not cfg.code_test:
        wandb.init(
            entity='walk1009',
            project=run_project,
            name = cfg.logger.name,
            config = OmegaConf.to_container(cfg, resolve=True),
            resume = wandb_resume,
            id = run_id,
            mode = cfg.logger.mode
        )
        
        csvlogger = CsvLogger(cfg)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")


    # Dataloader
    log.info(green('Data preprocessing...'))
 
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    
    train_loader, val_loader = get_dataloader(cfg, train=True, seed_worker=seed_worker)
    
    log.info(green("Done!"))


    # Model
    cfg.model.num_classes = train_loader.dataset.num_classes
    cfg.model.img_size = cfg.data.size
    
    if cfg.trainer.dfa:
        log.info(green("Training DFA model"))
        cfg.model.use_dfa=True
        
        if cfg.model.feed_path:
            feed_path = os.path.join("outputs/feedback", f"{cfg.model.model_name}/{cfg.data.data_name}","feedback.pkl")
            
            assert os.path.exists(feed_path), f"{feed_path} is not exists"
            
            log.info(green(f"Using {feed_path} feedback"))
            
            feedback = load_feedback(feed_path)
        else:
            feedback = None
        
        model = VisionTransformer(log, **cfg.model, device=device, feedback=feedback)
        
    else:
        log.info(green("Training BP model"))
        model = VisionTransformer(log, **cfg.model)

    # bp weight load 
    if cfg.model.pretrained and (cfg.model.weight_matching==False):
        pretrained_model = timm.create_model(cfg.model.ckpt_path, pretrained=True)
        model_state_dict = pretrained_model.state_dict()
        
        model.load_pretrained(model_state_dict)

    ## optimizer
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.trainer.optimizer.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.,
        },
    ]
    
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg.trainer.optimizer.lr)

    metric = evaluate.load("accuracy")
    
    best_loss = 100000
    model.to(device)
    if cfg.trainer.dfa:
        alignment = AlignmentMeasurement(model=model, bp_device=device)

    for epoch in range(cfg.trainer.epoch):
        model.train()
        train_loss = 0.
        metric_info = {}
        with tqdm(train_loader, unit="batch") as pbar:
            for data in pbar:
                pbar.set_description(f"Epoch {epoch}")
                imgs, labels = data[0].to(device), data[1].to(device)
                
                optimizer.zero_grad()
                logits, loss = model(imgs, labels)
                
                loss.backward()
                optimizer.step()

                output = torch.argmax(logits,dim=1)
                train_loss += loss.item()
                
                if output.shape != labels.shape:
                    print(f"missmatch shape {output.shape} , {labels.shape}")
                    
                metric.add_batch(
                    predictions=output,
                    references=labels,
                )
                
                pbar.set_postfix({
                    'acc' :(output ==labels).sum().item(),
                    'loss': loss.item()})
                
        train_loss = train_loss/len(train_loader)
        train_score = metric.compute()
        

        if cfg.trainer.dfa:
            grad_alignment  = alignment.measure_alignment(imgs, labels)
            weight_alignment = alignment.calc_weight_alignments()

        val_loss, val_score = validate(cfg, model, val_loader, metric)
        print(f"{epoch} TRAIN_LOSS : {train_loss:.4f}, ", end="")
        for key, value in train_score.items():
            print(f"{key} : {value:.3f}", end=", ")
        print()

        print(f"{' '*len(str(epoch))} VAL_LOSS   : {val_loss:.4f}, ", end="")
        for key, value in val_score.items():
            print(f"{key} : {value:.3f}", end=", ")
        print()
    
        if not cfg.code_test:
            if best_loss > val_loss:
                best_loss = val_loss
                checkpoint = {
                    'model' : model,
                    'model_state_dict' : model.state_dict(),
                    'best_acc': val_score[list(val_score.keys())[0]],
                    'epoch' : epoch,
                    'run_id' : wandb.run.id,
                    'run_project' : wandb.run.project,
                }
                if not os.path.exists(os.path.join(cfg.output_path, 'weights')):
                    os.makedirs(os.path.join(cfg.output_path, 'weights'))
                torch.save(checkpoint, f"{os.path.join(cfg.output_path, 'weights',f'best{cfg.seed}.pth')}")
                log.info(f"{epoch}epoch save best score {val_score[list(val_score.keys())[0]]:.2f}")

            metric_info['lr/lr'] = optimizer.param_groups[0]['lr']
            metric_info['train/loss'] = round(train_loss,3)
            metric_info['val/loss'] = round(val_loss,3)
            
            for key in train_score.keys():
                metric_info[f'train/{key}'] = round(train_score[key],3)
                metric_info[f'val/{key}'] = round(val_score[key],3)
            
            for i, (name, param) in enumerate(model.named_parameters()):
                if 'weight' in name:
                    metric_info[f'weight/{name}_norm'] = round(param.norm().item(),3)
                
            if cfg.trainer.dfa:
                for name, value in grad_alignment.items():
                    metric_info[f"grad_align/{name}"] = round(value,3)
                for name, value in weight_alignment.items():
                    metric_info[f"weight_align/{name}"] = round(value,3)

        if not cfg.code_test:
            csvlogger.log(epoch, metric_info)
            wandb.log(metric_info, step=epoch)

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
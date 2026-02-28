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

from models.bert import BERT
from models.alignment import AlignmentMeasurement
from models.utils import load_feedback
from data.dataset import NLPDataLoader
from utils import (manual_seed, green, seed_worker, add_file_logger, CsvLogger)
from copy import deepcopy
from omegaconf import DictConfig, OmegaConf
import transformers

def validate(cfg, model, test_loader, metric):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for data in tqdm(test_loader,leave=False):
            labels, seqs, attn_mask, token_type_id = data['labels'].to(cfg.device), data['input_ids'].to(cfg.device), data['attention_mask'].to(cfg.device), data['token_type_ids'].to(cfg.device)
            output, loss = model(seqs, attn_mask, token_type_id, labels)
            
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
    resume_epoch = -1
    run_id = None
    wandb_resume = False
    if cfg.resume_path:
        log.info(green(f"resume_checkpoint path : {cfg.resume_path}"))
        
        assert os.path.exists(cfg.resume_path), f"resume_path {cfg.resume_path} is not exist"
        
        model_state_dict = torch.load(cfg.resume_path)
        resume_epoch = model_state_dict['epoch']
        resume_weight = model_state_dict['model_state_dict']
        if 'run_id' in model_state_dict.keys():
            run_id = model_state_dict['run_id']
            run_project = model_state_dict['run_project']
            wandb_resume = "allow"
        log.info(green(f"resume learning from {resume_epoch} epoch"))
                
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
    train_loader, val_loader = dataset.get_dataloader()
    cfg.model.out_dim = dataset.num_labels
    cfg.model.vocab_size = dataset.get_vocab_size()
    cfg.model.type_vocab_size = dataset.type_vocab_size
    cfg.model.loss = dataset.loss
    
    if cfg.trainer.bp_update:
        bp_train_loader, bp_val_loader = dataset.get_dataloader()
    
    log.info(green("Done!"))
        
    # Model
    
    if cfg.trainer.dfa:
        log.info(green("Training DFA model"))
        
        if cfg.model.feed_path:
            feed_path = os.path.join("outputs/feedback", f"{cfg.model.model_name}/{cfg.data.data_name}","feedback.pkl")
            
            assert os.path.exists(feed_path), f"{feed_path} is not exists"
            
            log.info(green(f"Using {feed_path} feedback"))
            
            feedback = load_feedback(feed_path)
        else:
            feedback = None
        
        model = BERT(log, cfg.model, use_dfa=True, feedback=feedback, device=device)
        bp_model = BERT(log, cfg.model, use_dfa=False)
        
    else:
        log.info(green("Training BP model"))
        model = BERT(log, cfg.model, use_dfa=False)
    
    
    if cfg.model.pretrained and (cfg.model.weight_matching==False):
        pretrained_model = transformers.BertModel.from_pretrained(cfg.model.ckpt_path) 
        model_state_dict = pretrained_model.state_dict()
        
        model.load_pretrained(model_state_dict)
    
    if cfg.resume_path:
        model.load_state_dict(resume_weight)
    
    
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
    
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=LR)
    
    # Get the metric function
    if cfg.data.data_name:
        metric = evaluate.load("glue", cfg.data.data_name)
    else:
        metric = evaluate.load("accuracy")
    
    best_loss = 100000
    model.to(device)
    if cfg.trainer.dfa:
        alignment = AlignmentMeasurement(model=model, bp_device=device)

    for epoch in range(EPOCHS):
        if epoch <= resume_epoch:
            continue
        origin_state = deepcopy(model.state_dict())
        model.train()
        train_loss = 0.
        metric_info = {}
        with tqdm(train_loader, unit="batch") as pbar:
            for data in pbar:
                pbar.set_description(f"Epoch {epoch}")
                labels, seqs, attn_mask, token_type_id = data['labels'].to(device), data['input_ids'].to(device), data['attention_mask'].to(device), data['token_type_ids'].to(device)
                
                optimizer.zero_grad()
                output, loss = model(seqs, attn_mask, token_type_id, labels)
                
                loss.backward()
                optimizer.step()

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
            grad_alignment  = alignment.measure_alignment(seqs, attn_mask, token_type_id, labels)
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
            
        if cfg.trainer.bp_update:
            with torch.no_grad():
                bp_model.load_state_dict(origin_state) 
            bp_model.to(device)
            bp_model.train()
            bp_optimizer = torch.optim.AdamW(bp_model.parameters(), lr=LR, weight_decay = cfg.trainer.optimizer.weight_decay)
                
            bp_train_loss = 0.
            
            for bp_data in tqdm(bp_train_loader,leave=False):
                bp_labels, bp_seqs, bp_attn_mask, bp_token_type_ids =  bp_data['labels'].to(device), bp_data['input_ids'].to(device), bp_data['attention_mask'].to(device), bp_data['token_type_ids'].to(device)
                
                bp_optimizer.zero_grad()
                bp_output, bp_loss = bp_model(bp_seqs, bp_attn_mask, bp_token_type_ids, bp_labels)
                bp_loss.backward()
                bp_optimizer.step()
                
                metric.add_batch(
                    predictions=bp_output,
                    references=bp_labels,
                )
                
                bp_train_loss += bp_loss.item()
                
            bp_train_score = metric.compute()
            
            bp_train_loss = bp_train_loss/len(bp_train_loader)
            
            bp_val_loss, bp_val_score  = validate(cfg, bp_model, bp_val_loader, metric)
            print(f"bp_update")
            
            print(f"{epoch} BP TRAIN_LOSS : {train_loss:.4f}, ", end="")
            for key, value in bp_train_score.items():
                print(f"{key} : {value:.3f}", end=", ")
            print()

            print(f"{' '*len(str(epoch))} BP VAL_LOSS   : {val_loss:.4f}, ", end="")
            for key, value in bp_val_score.items():
                print(f"{key} : {value:.3f}", end=", ")
            print()
            
            metric_info[f'train/bp_train_loss'] = bp_train_loss
            metric_info[f'train/bp_val_loss'] = bp_val_loss
            for key in train_score.keys():
                metric_info[f'train/bp_{key}'] = train_score[key]
                metric_info[f'val/bp_{key}'] = val_score[key]
                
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
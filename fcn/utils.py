import numpy as np 
import random
import torch
import os 
import logging
from collections import defaultdict
import pandas as pd

def manual_seed(seed):
    np.random.seed(seed) #1
    random.seed(seed) #2
    torch.manual_seed(seed) #3
    torch.cuda.manual_seed(seed) #4.1
    torch.cuda.manual_seed_all(seed) #4.2
    torch.backends.cudnn.benchmark = False #5 
    torch.backends.cudnn.deterministic = True #6
    
def seed_worker(worker_seed):
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    
def green(string):
    return f"{bcolors.OKGREEN}{string}{bcolors.ENDC}"

def red(string):
    return f"{bcolors.WARNING}{string}{bcolors.ENDC}"

def add_file_logger(cfg, log, execution_time):
    class FileFormatter(logging.Formatter):
        format = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
        FORMATS = {
            logging.DEBUG: format,
            logging.INFO: format,
            logging.WARNING: format,
            logging.ERROR: format,
            logging.CRITICAL: format,
        }

        def format(self, record):
            log_fmt = self.FORMATS.get(record.levelno)
            formatter = logging.Formatter(log_fmt)
            return formatter.format(record)

    folder_path = os.path.join(cfg.output_path, 'logs')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    save_name = f"{execution_time}.log"
    file_handler = logging.FileHandler(f"{os.path.join(folder_path,save_name)}")
    file_handler.setFormatter(FileFormatter())
    log.addHandler(file_handler)
    return log

class CsvLogger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.metrics = defaultdict(list)

    def log(self, epoch, metrics_dict):
        self.metrics['epoch'].append(epoch)
        for key, value in metrics_dict.items():
            self.metrics[key].append(value)

    def get_dataframe(self):
        return pd.DataFrame(self.metrics)

    def save_to_csv(self, filename):
        df = self.get_dataframe()
        df['exp_num'] = self.cfg.exp_num
        df['seed'] = self.cfg.seed
        df.to_csv(filename, index=False)
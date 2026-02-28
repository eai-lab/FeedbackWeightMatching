#!/bin/bash
START_EXP_NUM=100

trainer=bp

data=cifar10
source=cifar100

model=medium
init=kaiming
load_feed=False
weight_matching=False
pretrained=True
dropout=0.1

batch=64
lr_rate=1e-3
weight_decay=5e-4
epoch=5000

wandbmode=offline
tags='dfa_fine'

code_test=False
gpu_id=0
seed=0

echo "EXP_NUM: $START_EXP_NUM, Model: $model"

echo "Start experiment $START_EXP_NUM"
python train.py trainer=$trainer data=$data data.source=$source \
                model=$model model.init=$init model.load_feed=$load_feed model.weight_matching=$weight_matching model.pretrained=$pretrained model.dropout=$dropout \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.optimizer.weight_decay=$weight_decay trainer.epoch=$epoch \
                logger.mode=$wandbmode logger.tags=$tags \
                code_test=$code_test device=$gpu_id exp_num=$START_EXP_NUM seed=$seed
                
sleep 3
wait

echo "finish $START_EXP_NUM"

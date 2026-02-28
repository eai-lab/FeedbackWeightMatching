#!/bin/bash
START_EXP_NUM=0

trainer=bp

data=cifar10
source=cifar100

model=medium
pretrained=True
use_iden=True

lr_rate=1e-5
batch=64
epoch=3

gpu_id=0
seed=0

echo "EXP_NUM: $START_EXP_NUM, Model: $model"

echo "Start experiment $START_EXP_NUM"
python feed_train.py trainer=$trainer data=$data data.source=$source \
                model=$model model.pretrained=$pretrained use_iden=$use_iden \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.epoch=$epoch \
                device=$gpu_id exp_num=$START_EXP_NUM seed=$seed 
                
sleep 3
wait

echo "finish $START_EXP_NUM"
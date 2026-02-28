#!/bin/bash
START_EXP_NUM=3000

data=cifar10

seed=0
lr_rate=1e-4
batch=64
epoch=3
trainer=bp
pretrained=True
model=vit_base
use_iden=True

gpu_id=0

data=cifar10
model=vit_tiny


echo "EXP_NUM: $START_EXP_NUM, Model: $model"

echo "Start experiment $START_EXP_NUM"
python feedback_train.py trainer=$trainer data=$data model=$model use_iden=$use_iden \
                model.pretrained=$pretrained \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.epoch=$epoch \
                device=$gpu_id \
                exp_num=$START_EXP_NUM seed=$seed 
                
sleep 3
wait

echo "finish $START_EXP_NUM"

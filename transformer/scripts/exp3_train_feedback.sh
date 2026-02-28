#!/bin/bash
START_EXP_NUM=3000

data=glue
data_name=mrpc

seed=0
lr_rate=1e-3
batch=64
epoch=3
trainer=bp
pretrained=True
model=bert_small
max_len=512
use_iden=True

gpu_id=0

echo "EXP_NUM: $START_EXP_NUM, Model: $model"

echo "Start experiment $START_EXP_NUM"
python feedback_train.py trainer=$trainer data=$data data.data_name=$data_name model=$model use_iden=$use_iden \
                model.pretrained=$pretrained model.max_len=$max_len \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.epoch=$epoch \
                device=$gpu_id \
                exp_num=$START_EXP_NUM seed=$seed 
                
sleep 3
wait

echo "finish $START_EXP_NUM"
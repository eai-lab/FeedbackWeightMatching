#!/bin/bash
START_EXP_NUM=4000

data=glue
data_name=mrpc

wandbmode=disabled
code_test=False

seed=0
lr_rate=2e-5
weight_decay=0.01
batch=64
epoch=6
trainer=dfa
pretrained=False
model=bert_small
max_len=512
feed_path=True
weight_matching=False

gpu_id=0
tags='dfa_fwm'


echo "EXP_NUM: $START_EXP_NUM, Model: $model"

echo "Start experiment $START_EXP_NUM"
python train.py trainer=$trainer data=$data data.data_name=$data_name model=$model \
                model.pretrained=$pretrained model.max_len=$max_len model.feed_path=$feed_path model.weight_matching=$weight_matching \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.optimizer.weight_decay=$weight_decay trainer.epoch=$epoch code_test=$code_test \
                device=$gpu_id logger.tags=$tags logger.mode=$wandbmode \
                exp_num=$START_EXP_NUM seed=$seed 
                
sleep 3
wait

echo "finish $START_EXP_NUM"
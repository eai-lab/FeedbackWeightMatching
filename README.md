# FeedbackWeightMatching

## Introduction
This repository provides code for our paper: ___[ICLR 2026] Enabling Fine-Tuning of Direct Feedback Alignment via Feedback-Weight Matching___.   
__Feedback-Weight Matching__ enhances DFA’s ability and stability in fine-tuning pre-trained networks using the feedback matching and the weight matching.

## Installation
Install the following dependency
```
apt-get install libgl1-mesa-glx
pip install -r requirements.txt
```

## Source Code
- conf : Configuration files in YAML format.
- data : Data loader.
- model : Contains model the structure and backend for DFA training .
- notebook : Notebook files for plotting results.
- weights : Pretrained weights for the feedback matrix training or standard fine-tuning.
- train.py : Main training file.
- feed_train.py : Training file for the feedback matrix.    

- scripts
  - bp_fine.sh : Standard fine-tuning for backpropagation
  - dfa_fine.sh : Standard fine-tuning for DFA
  - dfa_feed.sh : Using feedback matching for DFA
  - dfa_weight.sh : Using weight matching for DFA
  - dfa_fwm.sh : Using feedback-weight matching for DFA

## Fully Connected Network
We provide all the experimental codes for training CIFAR-10 on CIFAR-100 in fcn folder.


If you want to train using feedback-weight matching, make sure you train the feedback matrix first.

### Training feedback matrix
```
bash scripts/exp3_train_feedback.sh
```


### Training model

```
bash scripts/exp3_dfa_fwm.sh
```
or
```
python train.py trainer=dfa data=cifar10 data.source=cifar100 \
                model=medium model.feed_norm=True model.load_feed=True model.weight_matching=True model.pretrained=False model.dropout=0. \
                trainer.optimizer.batch=64 trainer.optimizer.lr=1e-3 trainer.optimizer.weight_decay=5e-4 trainer.epoch=5000 \
                logger.mode=disabled \
                code_test=False device=0 exp_num=3000 seed=0
```


## BERT (transformer)
We provide all the experimental codes for training MRPC on BookCorpus and Wikipedia in transformer folder.


If you want to train using feedback-weight matching, make sure you train the feedback matrix first.

### Training feedback matrix
```
bash scripts/exp3_train_feedback.sh
```


### Training model

```
bash scripts/exp3_dfa_fwm.sh
```
or
```
python train.py trainer=dfa data=glue data.data_name=mrpc model=bert_small \
                model.pretrained=False model.max_len=512 model.feed_path=True model.weight_matching=True \
                trainer.optimizer.batch=64 trainer.optimizer.lr=2e-5 trainer.optimizer.weight_decay=0.01 trainer.epoch=6 code_test=False \
                device=0 logger.mode=disabled \
                exp_num=3000 seed=0
```

## ViT (vision transformer)
We provide all the experimental codes for training CIFAR-10 on ImageNet-21k in visiontransformer folder.


If you want to train using feedback-weight matching, make sure you train the feedback matrix first.

### Training feedback matrix
```
bash scripts/exp3_train_feedback.sh
```


### Training model

```
bash scripts/exp3_dfa_fwm.sh
```
or
```
python train.py trainer=$trainer data=$data model=$model \
                model.pretrained=$pretrained model.feed_path=$feed_path model.weight_matching=$weight_matching \
                trainer.optimizer.batch=$batch trainer.optimizer.lr=$lr_rate trainer.optimizer.weight_decay=$weight_decay trainer.epoch=$epoch code_test=$code_test \
                device=$gpu_id logger.tags=$tags logger.mode=$wandbmode \
                exp_num=$START_EXP_NUM seed=$seed 
```

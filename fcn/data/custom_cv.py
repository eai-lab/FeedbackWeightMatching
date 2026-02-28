import os
import numpy as np
from PIL import Image
import cv2

import torch
from torch.utils.data import Dataset
    
class TinyImageNet(Dataset):
    def __init__(self,
                 root="~/data",
                 train=True,
                 transform=None,
                 tt=False):
        self.train = train
        self.tt = tt
        self.transform = transform
        
        root = os.path.expanduser(root)
        base_path = os.path.join(root, 'tiny-imagenet-200')
        
        # First load wnids
        wnids_file = os.path.join(base_path, "wnids.txt")
        with open(wnids_file, 'r') as f:
            wnids = [x.strip() for x in f]
        # Map wnids to integer labels
        self.wnid_to_label = {wnid: i for i, wnid in enumerate(wnids)}

        # Use words.txt to get names for each class
        words_file = os.path.join(base_path, "words.txt")
        with open(words_file, 'r') as f:
            self.wnid_to_words = dict(line.split('\t') for line in f)
            
        for wnid, words in self.wnid_to_words.items():
            self.wnid_to_words[wnid] = [w.strip() for w in words.split(',')]
        self.class_names = [self.wnid_to_words[wnid] for wnid in wnids]

        self.data = []
        self.labels = []
        if self.train:
            # training data.
            for i, wnid in enumerate(wnids):
                # To figure out the filenames we need to open the boxes file
                boxes_file = os.path.join(base_path, 'train', wnid, '%s_boxes.txt' % wnid)
                with open(boxes_file, 'r') as f:
                    img_names = [x.split('\t')[0] for x in f]
                
                for j, img_file in enumerate(img_names):
                    img_path = os.path.join(base_path, 'train', wnid, 'images', img_file)
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
                    
                    img = cv2.resize(img,(32,32))
                    
                    self.data.append(Image.fromarray(img.reshape(32,32,3)))
                    self.labels.append(self.wnid_to_label[wnid])

            self.labels = np.array(self.labels)

        else:
            # validation data
            with open(os.path.join(base_path, 'val', 'val_annotations.txt'), 'r') as f:
                img_names = []
                val_label = []
                for line in f:
                    # Select only validation images in chosen wnids set
                    if line.split()[1] in wnids:
                        img_file, wnid = line.split('\t')[:2]
                        img_names.append(img_file)
                        val_label.append(wnid)
                self.labels = np.array([self.wnid_to_label[wnid] for wnid in val_label])
                

            for i, img_file in enumerate(img_names):
                img_file = os.path.join(base_path, 'val', 'images', img_file)
                img = cv2.imread(img_file)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (32,32))
                
                self.data.append(Image.fromarray(img.reshape(32,32,3)))

        if self.tt==False:
            imgs = []
            for i in self.data:
                imgs.append(self.transform(i))
            self.data = torch.stack(imgs)
        
        self.labels = torch.tensor(self.labels)
            
    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.labels[index]

        # Doing this so that it is consistent with all other datasets
        # to return a PIL Image

        if self.tt:
            img = self.transform(img)

        return img, target

        
    def __len__(self):
        return len(self.labels)

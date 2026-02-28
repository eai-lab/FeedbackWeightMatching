import torch
import os 
import pickle

def remove_indices(array, indices):
    # From: https://stackoverflow.com/questions/11303225/how-to-remove-multiple-indexes-from-a-list-at-the-same-time
    return [e for i, e in enumerate(array) if i not in set(indices)]

def keep_indices(array, indices):
    return [e for i, e in enumerate(array) if i in set(indices)]

def SVD(matrix, rank = 10):
    """
        numpy : a = u*s @ v
        pytorch : a = u*s @ v.T
    """
    
    ## torch
    M = matrix.detach()
    u, s, v = torch.svd(M)
    u = u[:,:rank]
    s = s[:rank]
    v = v[:,:rank]
    return u*s, v.T

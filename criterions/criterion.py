import torch
import numpy as np
import torch.nn.functional as F
from torch import nn
from scipy.optimize import linear_sum_assignment
from itertools import combinations

class MasterCriterion(nn.Module):
    """The master criterion for calculating the total loss.

    Args:
        cfg (omegaconf.DictConfig): Configuration object.
    """
    def __init__(self, cfg) -> None:
        """Initializes the MasterCriterion.

        Args:
            cfg (omegaconf.DictConfig): Configuration object.
        """
        super().__init__()
        self.cfg = cfg
        self.loss_keys = cfg.criterion.keys()
        
        self.mod_dict = {}
        self.mod_dict['l1_loss'] = L1_loss(cfg)
        self.mod_dict['cross_entropy'] = Cross_entropy(cfg)

    def forward(self, pred_dict, gt_dict, phase):
        """Calculates the total loss.

        Args:
            pred_dict (dict): A dictionary of predictions.
            gt_dict (dict): A dictionary of ground truth values.
            phase (str): The current phase ('train', 'val', or 'test').

        Returns:
            dict: A dictionary of losses.
        """
        
        loss_dict = {}
        total_loss = 0
        
        for loss_key in self.loss_keys:
            mod_key = self.cfg.criterion[loss_key].mod
            alpha = self.cfg.criterion[loss_key].alpha
            
            loss = self.mod_dict[mod_key](pred_dict, gt_dict)
            loss_dict[f'{phase}-{loss_key}'] = loss
            total_loss += (alpha * loss)
        
        loss_dict[f'{phase}-total_loss'] = total_loss

        return loss_dict

class L1_loss(nn.Module):
    """Calculates the L1 loss.

    Args:
        cfg (omegaconf.DictConfig): Configuration object.
    """
    def __init__(self,cfg) -> None:
        """Initializes the L1_loss module.

        Args:
            cfg (omegaconf.DictConfig): Configuration object.
        """
        super().__init__()
        self.cfg = cfg
        self.L1 = nn.L1Loss()

    def forward(self, pred_dict, gt_dict):
        """Calculates the L1 loss.

        Args:
            pred_dict (dict): A dictionary of predictions.
            gt_dict (dict): A dictionary of ground truth values.

        Returns:
            torch.Tensor: The L1 loss.
        """
        loss = self.L1(pred_dict['y_hat'], gt_dict['y'])

        return loss
    
class Cross_entropy(nn.Module):
    """Calculates the cross-entropy loss.

    Args:
        cfg (omegaconf.DictConfig): Configuration object.
    """
    def __init__(self,cfg) -> None:
        """Initializes the Cross_entropy module.

        Args:
            cfg (omegaconf.DictConfig): Configuration object.
        """
        super().__init__()
        self.cfg = cfg
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, pred_dict, gt_dict):
        """Calculates the cross-entropy loss.

        Args:
            pred_dict (dict): A dictionary of predictions.
            gt_dict (dict): A dictionary of ground truth values.

        Returns:
            torch.Tensor: The cross-entropy loss.
        """
        loss = self.cross_entropy(pred_dict['y_hat'], gt_dict['y'])

        return loss
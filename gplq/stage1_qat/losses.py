# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""
Implements the knowledge distillation loss
"""
import torch
from torch.nn import functional as F

from utils.torch_load_compat import torch_load_checkpoint
import torch.nn as nn

from gplq.stage1_qat.pca import *
from gplq.stage1_qat.TCS import *

class SwinDistillationLoss(torch.nn.Module):
    """
    This module wraps a standard criterion and adds an extra knowledge distillation loss by
    taking a teacher model prediction and using it as additional supervision.
    """
    def __init__(self, base_criterion: torch.nn.Module, teacher_model: torch.nn.Module,
                 distillation_type: str, alpha: float, tau: float):
        super().__init__()
        self.base_criterion = base_criterion
        self.teacher_model = teacher_model
        assert distillation_type in ['none', 'soft', 'hard']
        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau

    def forward(self, inputs, outputs, labels):
        # print('using this loss')
        """
        Args:
            inputs: The original inputs that are feed to the teacher model
            outputs: the outputs of the model to be trained. It is expected to be
                either a Tensor, or a Tuple[Tensor, Tensor], with the original output
                in the first position and the distillation predictions as the second output
            labels: the labels for the base criterion
        """

        if not isinstance(outputs, torch.Tensor):
            output_feature, outputs = outputs
        # print('cal base loss')
        # print('outputs.shape', outputs.shape)
        # print('labels.shape', labels.shape)
        base_loss = self.base_criterion(outputs, labels)
        # print('base loss finish')
        # print('self.distillation_type', self.distillation_type)
        if self.distillation_type == 'none':
            return base_loss
        
        # print('base_loss', base_loss)

        if outputs is None:
            raise ValueError("When knowledge distillation is enabled, the model is "
                             "expected to return a Tuple[Tensor, Tensor] with the output of the "
                             "class_token and the dist_token")
        with torch.no_grad():
            # print('teacher cal')
            teacher_outputs = self.teacher_model(inputs)
            # print('teacher cal finish')

        if self.distillation_type == 'soft':
            T = self.tau
            distillation_loss = F.kl_div(
                F.log_softmax(outputs / T, dim=1),
                F.log_softmax(teacher_outputs / T, dim=1),
                reduction='sum',
                log_target=True
            ) * (T * T) / outputs.numel()
        elif self.distillation_type == 'hard':
            # print('teacher_outputs.shape',teacher_outputs.shape)
            # print('outputs.shape',outputs.shape)
            # print('teacher_outputs',teacher_outputs)
            # print('outputs',outputs)    
            distillation_loss = F.cross_entropy(outputs, teacher_outputs.argmax(dim=1))

        loss = base_loss * (1 - self.alpha) + distillation_loss * self.alpha
        return loss

class SwinDistillationTCSLoss(torch.nn.Module):
    """
    TCS distillation loss with feature alignment.
    """
    def __init__(self, base_criterion: torch.nn.Module, teacher_model: torch.nn.Module,
                 distillation_type: str, alpha: float, tau: float, pca_whitener=None):
        super().__init__()
        self.base_criterion = base_criterion
        self.teacher_model = teacher_model
        assert distillation_type in ['none', 'soft', 'hard', 'tcs']
        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau
        self.pca_whitener = pca_whitener

    def forward(self, inputs, outputs, labels):
        if isinstance(outputs, tuple):
            student_features, student_logits = outputs[0], outputs[1]
        else:
            student_features, student_logits = outputs, outputs

        base_loss = self.base_criterion(student_logits, labels)
        
        if self.distillation_type == 'tcs':
            with torch.no_grad():
                # import pdb; pdb.set_trace()
                teacher_features, teacher_logits = self.teacher_model(inputs)

            student_features_pca = self.pca_whitener.transform(student_features)
            teacher_features_pca = self.pca_whitener.transform(teacher_features)

            # print('student_features_pca.shape', student_features_pca.shape)
            # print('teacher_features_pca.shape', teacher_features_pca.shape)

            distillation_loss = F.mse_loss(student_features_pca, teacher_features_pca)
            
            # print('distillation_loss', distillation_loss)
            # print('base_loss', base_loss)
            
            loss = base_loss + self.alpha * distillation_loss
        else:
            loss = base_loss
        
        return loss

class SwinDistillationTCS_NO_teacher_Loss(torch.nn.Module):
    """
    TCS distillation loss using precomputed teacher features.
    """
    def __init__(self, base_criterion: torch.nn.Module, feature_path: str,
                 distillation_type: str, alpha: float, tau: float, pca_whitener=None):
        super().__init__()
        self.base_criterion = base_criterion
        self.teacher_features = torch_load_checkpoint(feature_path, map_location='cpu')
        assert distillation_type in ['none', 'soft', 'hard', 'tcs']
        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau
        self.pca_whitener = pca_whitener

    def forward(self, inputs, outputs, labels, indices):
        if isinstance(outputs, tuple):
            student_features, student_logits = outputs[0], outputs[1]
        else:
            student_features, student_logits = outputs, outputs

        base_loss = self.base_criterion(student_logits, labels)
        
        if self.distillation_type == 'tcs':
            teacher_features = self.teacher_features[indices].to(student_features.device)
            
            student_features_pca = self.pca_whitener.transform(student_features)
            teacher_features_pca = self.pca_whitener.transform(teacher_features)

            distillation_loss = F.mse_loss(student_features_pca, teacher_features_pca)

            # print('distillation_loss value', distillation_loss)
            # print('base_loss value', base_loss)
            loss = base_loss + self.alpha * distillation_loss
        else:
            loss = base_loss
        
        return loss
#!/usr/bin/env python3
"""
Segmentation metrics, following the Ref-AVS evaluation protocol.

Ported from the reference implementation so that reported numbers are
comparable:
    https://github.com/GeWu-Lab/Ref-AVS/blob/main/utils/metric/utility.py

    mask_iou             Jaccard index (J), thresholded at 0.4
    Eval_Fmeasure        F-score (F), beta^2 = 0.3, max over 255 thresholds
    metric_s_for_null    sqrt of the predicted area fraction, for the Null set
                         (thresholded at 0.5; lower is better)

All three take logit masks of shape (NF, B, H, W) and binary ground truth of
the same shape.
"""

import torch


def metric_s_for_null(pred):
    """Null-set metric: the square root of the fraction of pixels predicted."""
    NF, bsz, H, W = pred.shape
    pred = pred.view(NF * bsz, H, W)
    num_pixels = pred.view(-1).shape[0]
    binary = (torch.sigmoid(pred) > 0.5).int()
    return torch.sqrt(binary.view(-1).sum() / num_pixels)


def mask_iou(pred, target, eps=1e-7):
    """
    Jaccard index averaged over frames.

    A frame whose ground truth is empty is scored on correctly predicted
    background against the whole frame, rather than as a zero intersection.
    """
    NF, bsz, H, W = pred.shape
    pred = pred.view(NF * bsz, H, W)
    target = target.view(NF * bsz, H, W)
    assert pred.shape == target.shape

    N = pred.size(0)
    num_pixels = H * W
    no_obj_flag = (target.sum(2).sum(1) == 0)

    pred = (torch.sigmoid(pred) > 0.4).int()
    inter = (pred * target).sum(2).sum(1)
    union = torch.max(pred, target).sum(2).sum(1)

    inter_no_obj = ((1 - target) * (1 - pred)).sum(2).sum(1)
    inter[no_obj_flag] = inter_no_obj[no_obj_flag]
    union[no_obj_flag] = num_pixels

    return torch.sum(inter / (union + eps)) / N


def _eval_pr(y_pred, y, num):
    prec = torch.zeros(num, device=y_pred.device)
    recall = torch.zeros(num, device=y_pred.device)
    thlist = torch.linspace(0, 1 - 1e-10, num, device=y_pred.device)
    for i in range(num):
        y_temp = (y_pred >= thlist[i]).float()
        tp = (y_temp * y).sum()
        prec[i] = tp / (y_temp.sum() + 1e-20)
        recall[i] = tp / (y.sum() + 1e-20)
    return prec, recall


def Eval_Fmeasure(pred, gt, pr_num=255):
    """
    F-score at the best threshold of the frame-averaged precision-recall curve.
    Frames with empty ground truth are skipped; if every frame is empty the
    score is zero.
    """
    pred = torch.sigmoid(pred)
    beta2 = 0.3
    avg_f, img_num = 0.0, 0
    score = torch.zeros(pr_num)

    for img_id in range(pred.size(0)):
        if torch.mean(gt[img_id]) == 0.0:
            continue
        prec, recall = _eval_pr(pred[img_id], gt[img_id], pr_num)
        f_score = (1 + beta2) * prec * recall / (beta2 * prec + recall)
        f_score[f_score != f_score] = 0  # NaN where precision and recall are 0
        avg_f = avg_f + f_score
        img_num += 1
        score = avg_f / img_num

    return score.max().item()
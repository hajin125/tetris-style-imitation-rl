"""Candidate policy output contract shared by extensible architectures."""
import torch
import torch.nn.functional as F


def candidate_policy(logits, mask, target=None, label_smoothing=0.):
    if logits.shape != mask.shape or not mask.any(-1).all():
        raise ValueError('Each state must contain at least one valid candidate')
    logits = logits.masked_fill(~mask, -torch.inf)
    output = {'logits': logits, 'probs': F.softmax(logits, -1)}
    if target is not None:
        if ((target < 0) | (target >= logits.shape[-1])).any() or not mask.gather(1, target[:, None]).all():
            raise ValueError('Target must identify a valid, unmasked candidate')
        if label_smoothing:
            log_probs = F.log_softmax(logits, -1)
            nll = -log_probs.gather(1, target[:, None]).squeeze(1)
            smooth = -log_probs.masked_fill(~mask, 0.).sum(-1) / mask.sum(-1)
            output['loss'] = ((1 - label_smoothing) * nll + label_smoothing * smooth).mean()
        else:
            output['loss'] = F.cross_entropy(logits, target)
    return output

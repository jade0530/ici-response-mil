"""Fixed-schedule adaptation with no query-time model selection."""
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.sampling import bag_rng, collate


STRATEGIES = ("T3-1", "T3-2", "T3-3", "T3-4")


def parameter_groups(model, strategy, options):
    model.requires_grad_(False)
    classifier = model.classifier.requires_grad_(True)
    groups = [dict(params=list(classifier.parameters()), lr=options["classifier_lr"])]
    if strategy in {"T3-2", "T3-3", "T3-4"}:
        encoder = model.transfer_tail() if strategy == "T3-2" else model.encoder
        encoder.requires_grad_(True)
        groups.append(dict(params=list(encoder.parameters()), lr=options["encoder_lr"]))
    return groups


def adapt(model, support, config, options, seed, strategy, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    groups = parameter_groups(model, strategy, options)
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    objective = nn.BCEWithLogitsLoss(reduction="sum")
    keys = list(support.groups)
    ordering = np.random.default_rng(seed)
    history = []
    size = config["patients_per_batch"]
    for epoch in range(1, options["adaptation_epochs"] + 1):
        model.train()
        if strategy in {"T3-1", "T3-2"}:
            model.encoder.eval()
        shuffled = ordering.permutation(keys)
        total = 0.0
        for start in range(0, len(keys), size):
            bags = [support.bag(key, bag_rng(seed, key, epoch), config["cells_per_bag"],
                                config["sampling"]) for key in shuffled[start:start + size]]
            cells, mask, labels = collate(bags, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(cells, mask)
            loss = objective(logits, labels)
            (loss / size).backward()
            optimizer.step()
            total += loss.item()
        history.append(dict(epoch=epoch, support_bce=total / len(keys)))
    return pd.DataFrame(history)

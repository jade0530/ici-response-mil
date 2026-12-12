import logging
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.sampling import bag_rng, collate
from ..evaluation.metrics import metrics
from ..evaluation.predict import predict
from ..models.s0 import S0


def train(training, validation, config, seed, device, output, genes, split_hash, model_factory=S0):
    start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = model_factory(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    objective = nn.BCEWithLogitsLoss(reduction="sum")
    keys = list(training.groups)
    ordering = np.random.default_rng(seed)
    batch_size = config["patients_per_batch"]
    best, history = -float("inf"), []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        shuffled = ordering.permutation(keys)
        total_loss = 0.0
        for offset in range(0, len(keys), batch_size):
            batch = shuffled[offset:offset + batch_size]
            bags = [training.bag(key, bag_rng(seed, key, epoch), config["cells_per_bag"],
                                 config["sampling"]) for key in batch]
            cells, mask, labels = collate(bags, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(cells, mask)
            loss = objective(logits, labels)
            (loss / batch_size).backward()
            optimizer.step()
            total_loss += loss.detach().item()
        predictions, _, _ = predict(model, validation, config, device)
        scores = metrics(predictions.label, predictions.probability, config.get("threshold", 0.5))
        history.append(dict(epoch=epoch, train_bce=total_loss / len(keys), **scores))
        logging.info("seed=%d epoch=%d train_bce=%.6f validation_ap=%.6f",
                     seed, epoch, history[-1]["train_bce"], scores["auprc"])
        checkpoint = dict(model=model.state_dict(), config=config, genes=list(genes),
                          seed=seed, epoch=epoch, split_sha256=split_hash,
                          validation_auprc=scores["auprc"])
        if scores["auprc"] > best:
            best = scores["auprc"]
            torch.save(checkpoint, output / "best_checkpoint.pt")
    torch.save(checkpoint, output / "final_checkpoint.pt")
    pd.DataFrame(history).to_csv(output / "training_history.tsv", sep="\t", index=False)
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                training_seconds=time.perf_counter() - start, device=str(device),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device)
                if device.type == "cuda" else None)

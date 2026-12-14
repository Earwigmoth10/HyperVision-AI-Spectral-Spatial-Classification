"""Training loop with validation, scheduling, early stopping and checkpointing."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_proba(model, dataset, device, batch_size: int = 256) -> np.ndarray:
    """Class probabilities for every item in a PatchDataset, in order."""
    model.eval()
    out = [torch.softmax(model(a.to(device), b.to(device)), 1).cpu()
           for a, b, _ in DataLoader(dataset, batch_size=batch_size)]
    return torch.cat(out).numpy()


def _run_epoch(model, loader, loss_fn, device, optimizer=None):
    model.train(optimizer is not None)
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for a, b, y in loader:
            a, b, y = a.to(device), b.to(device), y.to(device)
            logits = model(a, b)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
    return total / n, correct / n


def train_model(model, train_set, val_set, loss_fn, cfg: dict, device, seed: int, log=print):
    """Train and return (best model, history). The best epoch has the lowest validation loss."""
    generator = torch.Generator().manual_seed(seed)
    bs = cfg["batch_size"]
    # BatchNorm cannot train on a batch of one sample.
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, generator=generator,
                              drop_last=len(train_set) % bs == 1)
    val_loader = DataLoader(val_set, batch_size=256)
    model.to(device)
    loss_fn.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg["scheduler_factor"], patience=cfg["scheduler_patience"])
    best, best_state, wait, history, start = float("inf"), None, 0, [], time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        lr = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = _run_epoch(model, train_loader, loss_fn, device, opt)
        va_loss, va_acc = _run_epoch(model, val_loader, loss_fn, device)
        sched.step(va_loss)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_accuracy": tr_acc, "val_accuracy": va_acc,
                        "learning_rate": lr})
        if va_loss < best - 1e-5:
            best, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if epoch % 10 == 0 or epoch == 1:
            log(f"epoch {epoch:3d} train {tr_loss:.4f}/{tr_acc:.3f} val {va_loss:.4f}/{va_acc:.3f}")
        if wait >= cfg["early_stopping_patience"]:
            log(f"early stop at epoch {epoch}")
            break
    if best_state is None:
        raise RuntimeError("Validation loss was never finite; check data and learning rate")
    model.load_state_dict(best_state)
    log(f"trained {len(history)} epochs in {time.time() - start:.1f}s")
    return model, history

"""Label-smoothed training, SWA, and held-out evaluation."""
import json

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            for sequence, label in batch:
                logits = model(to_device(sequence, device))
                correct += int(logits.argmax().item() == label)
                total += 1
    return correct / total


def to_device(sequence, device):
    return [(tokens.to(device), coords.to(device), gap, time)
            for tokens, coords, gap, time in sequence]


def fit(model, loaders, device, num_classes, epochs, swa_start, output):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.07)
    cycle_epochs = min(epochs, swa_start)
    train_loader = loaders["train"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=cycle_epochs * len(train_loader))
    averaged = AveragedModel(model) if swa_start < epochs else None
    best = -1.0
    checkpoint = output / "best.pt"
    for epoch in range(epochs):
        model.train()
        if epoch >= swa_start:
            for group in optimizer.param_groups:
                group["lr"] = 1e-5
        for batch in train_loader:
            optimizer.zero_grad()
            for sequence, label in batch:
                logits = model(to_device(sequence, device))
                target = torch.full_like(logits, .1 / (num_classes - 1))
                target[label] = .9
                (-torch.dot(target, F.log_softmax(logits, dim=-1)) / len(batch)).backward()
            optimizer.step()
            if epoch < swa_start:
                scheduler.step()
        candidate = model
        if epoch >= swa_start:
            averaged.update_parameters(model)
            candidate = averaged.module
        accuracy = evaluate(candidate, loaders["val"], device)
        line = json.dumps(dict(epoch=epoch, val_top1=accuracy, swa=candidate is not model))
        print(line, flush=True)
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(line + "\n")
        if accuracy > best:
            best = accuracy
            torch.save(candidate.state_dict(), checkpoint)
    summary = {"best_val_top1": best}
    if "test" in loaders:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        summary["test_top1"] = evaluate(model, loaders["test"], device)
    (output / "result.json").write_text(json.dumps(summary, indent=2))


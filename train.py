"""A LeNet-inspired classifier trained on procedurally generated patterns."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class PatternCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 3),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def dataset(count, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 3
    images = torch.rand(count, 1, 24, 24, generator=generator) * 0.25
    for index, label in enumerate(labels.tolist()):
        # A three-pixel diagonal spans rows 4–19. Keep both endpoints in bounds.
        min_center = 9 if label == 2 else 8
        center = int(torch.randint(min_center, 16, (1,), generator=generator))
        if label == 0:
            images[index, 0, 3:21, center - 1 : center + 2] += 0.75
        elif label == 1:
            images[index, 0, center - 1 : center + 2, 3:21] += 0.75
        else:
            offset = center - 12
            for row in range(4, 20):
                col = row + offset
                images[index, 0, row, col - 1 : col + 2] += 0.75
    index = torch.randperm(count, generator=generator)
    return TensorDataset(images[index].clamp(0, 1), labels[index])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = PatternCNN()
    train, test = dataset(1200, 1), dataset(240, 2)
    loader = DataLoader(
        train, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        losses.append(round(total / len(train), 6))
        print(f"Epoch {epoch + 1}: loss={losses[-1]:.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        logits = model(test.tensors[0])
        accuracy = (logits.argmax(1) == test.tensors[1]).float().mean().item()
        examples = []
        for sample, target in zip(*test[:12]):
            outputs = model(sample.unsqueeze(0))
            feature = model.features[0](sample.unsqueeze(0)).relu()[0, 0]
            examples.append(
                {
                    "image": sample[0].tolist(),
                    "feature": feature.tolist(),
                    "target": int(target),
                    "prediction": int(outputs.argmax(1)),
                    "probabilities": outputs.softmax(1)[0].tolist(),
                }
            )
    results = {
        "model": "LeNet-inspired CNN",
        "dataset": "synthetic 24x24 line patterns",
        "seed": 42,
        "train_samples": len(train),
        "test_samples": len(test),
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": losses,
        "accuracy": accuracy,
        "examples": examples,
    }
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()

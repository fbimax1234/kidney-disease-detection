"""Command line interface.

Examples:
    python -m kidney_detection generate
    python -m kidney_detection train --epochs 12 --seed 5
    python -m kidney_detection evaluate
    python -m kidney_detection predict --sample-class Stone
    python -m kidney_detection predict --image samples/stone.png
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from .cnn import SimpleCNN
from .data import CLASSES, generate_dataset, generate_image, train_test_split
from .metrics import confusion_matrix, format_report
from .preprocess import normalise, prepare_batch, resize_bilinear

DATA_PATH = os.path.join("data", "dataset.npz")
MODEL_PATH = "model.npz"
INPUT_SIZE = 32


def _load_or_generate(path=DATA_PATH, per_class=250):
    if os.path.exists(path):
        data = np.load(path)
        return data["X"], data["y"]
    X, y = generate_dataset(per_class=per_class)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, X=X, y=y)
    return X, y


def cmd_generate(args):
    X, y = generate_dataset(per_class=args.per_class, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"Generated {len(y)} synthetic images "
          f"({args.per_class} per class x {len(CLASSES)} classes) "
          f"-> {args.out}")
    print("Reminder: synthetic data only, no real patient images.")


def cmd_train(args):
    X, y = _load_or_generate(args.data)
    X_train, y_train, X_test, y_test = train_test_split(X, y)
    # Without --seed, keep the original seeds (augment 3, weights 0, shuffle 1).
    seeds = (3, 0, 1) if args.seed is None else (args.seed,) * 3
    augment_seed, model_seed, shuffle_seed = seeds
    rng = np.random.default_rng(augment_seed)
    Xtr = prepare_batch(X_train, INPUT_SIZE, rng=rng)  # with augmentation
    Xte = prepare_batch(X_test, INPUT_SIZE)
    model = SimpleCNN(n_classes=len(CLASSES), seed=model_seed)
    print(f"Training on {len(y_train)} images, validating on {len(y_test)}")
    history = model.fit(Xtr, y_train, epochs=args.epochs, lr=args.lr,
                        seed=shuffle_seed, X_val=Xte, y_val=y_test,
                        verbose=True)
    model.save(args.out)
    train_acc = (model.predict(Xtr) == y_train).mean()
    print(f"Final train accuracy: {train_acc:.3f}")
    print(f"Final val accuracy:   {history[-1]['val_accuracy']:.3f}")
    print(f"Model saved -> {args.out}")


def cmd_evaluate(args):
    X, y = _load_or_generate(args.data)
    _, _, X_test, y_test = train_test_split(X, y)
    model = SimpleCNN.load(args.model, n_classes=len(CLASSES))
    preds = model.predict(prepare_batch(X_test, INPUT_SIZE))
    print(format_report(y_test, preds, CLASSES))
    if args.confusion_csv:
        counts = confusion_matrix(y_test, preds, len(CLASSES))
        with open(args.confusion_csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual/predicted", *CLASSES])
            for label, row in zip(CLASSES, counts):
                writer.writerow([label, *row])


def cmd_predict(args):
    model = SimpleCNN.load(args.model, n_classes=len(CLASSES))
    if args.image:
        try:
            from PIL import Image
        except ImportError:
            raise SystemExit("Pillow is needed for --image; "
                             "use --sample-class instead")
        img = np.asarray(Image.open(args.image).convert("L"),
                         dtype=np.float32) / 255.0
        source = args.image
    else:
        label = CLASSES.index(args.sample_class)
        rng = np.random.default_rng(args.seed)
        img = generate_image(label, rng)
        source = f"synthetic {args.sample_class} sample (seed {args.seed})"
    batch = normalise(resize_bilinear(img, INPUT_SIZE, INPUT_SIZE))
    probs = model.predict_proba(batch[None, :, :, None])[0]
    print(f"Input: {source}")
    for name, p in sorted(zip(CLASSES, probs), key=lambda t: -t[1]):
        print(f"  {name:<8} {p:.3f}")
    print(f"Prediction: {CLASSES[int(np.argmax(probs))]}")
    print("Note: synthetic-data demo only. Not a medical device, "
          "not for diagnosis.")


def seed(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("seed must be 0 or higher")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kidney_detection")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate synthetic dataset")
    p.add_argument("--per-class", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=DATA_PATH)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train the CNN")
    p.add_argument("--data", default=DATA_PATH)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=seed, default=None,
                   help="seed for weights, augmentation and batch order")
    p.add_argument("--out", default=MODEL_PATH)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate on the test split")
    p.add_argument("--data", default=DATA_PATH)
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--confusion-csv", metavar="PATH",
                   help="write confusion matrix counts with actual rows and predicted columns")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="predict one image")
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--image", default=None, help="path to a grayscale image")
    p.add_argument("--sample-class", choices=CLASSES, default="Normal")
    p.add_argument("--seed", type=int, default=99)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()


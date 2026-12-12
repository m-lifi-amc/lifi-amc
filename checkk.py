import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from configg import (
    DEVICE, MODULATIONS, BATCH_SIZE, EPOCHS,
    LABEL_SMOOTHING, LEARNING_RATE_MAX, LEARNING_RATE_MIN, WEIGHT_DECAY
)
from signall import generate_dataset
from modeels import get_model
from trainn import train_model, evaluate
from svmBaseline import run_cumulant_svm
from onTheFly import (OnTheFlyTrainDataset, generate_fixed_snr_dataset, compute_macs_flops, benchmark_latency_protocol,
                      mean_and_ci95,)


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def compute_per_modulation_accuracy(model, test_loader, model_name=None, save_path=None):
    model.eval()                                          # disable dropout
    class_prediction = {mod: 0 for mod in MODULATIONS}    # counts of correct
    class_samples    = {mod: 0 for mod in MODULATIONS}    # counts of total
    with torch.no_grad():                                 # no gradients needed
        for X, y, snr in test_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)             # move to XPU (faster)
            outputs = model(X)                            # logits per class
            _, preds = torch.max(outputs, 1)
            for label, pred in zip(y.cpu().numpy(), preds.cpu().numpy()):
                mod = MODULATIONS[label]                  # label -> name
                class_samples[mod] += 1                   # next sample
                if label == pred:                         # correct prediction
                    class_prediction[mod] += 1

    mod_names  = list(class_prediction.keys())
    accuracies = [class_prediction[m] / max(class_samples[m], 1) for m in mod_names]

    if model_name is not None and save_path is not None:
        fig, ax = plt.subplots(figsize=(12, 6))           # bar chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(mod_names)))
        bars = ax.bar(mod_names, accuracies, color=colors,
                      edgecolor='black', linewidth=0.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Accuracy')
        ax.set_xlabel('Modulation Type')
        ax.set_title(f'{model_name} - Accuracy per Modulation')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        for bar, acc in zip(bars, accuracies):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{save_path}/{model_name.replace(" ", "_")}_mod_acc.png',
                    dpi=300, bbox_inches='tight')
        plt.close()

    return {mod: float(acc) for mod, acc in zip(mod_names, accuracies)}


def plot_modulation_accuracy_multiseed(per_seed_mod_accs, model_name, save_path=None):
    mod_names = list(per_seed_mod_accs[0].keys())
    means, ci95s = [], []
    for mod in mod_names:
        vals = [d[mod] for d in per_seed_mod_accs]
        m, c = mean_and_ci95(vals)
        means.append(m)
        ci95s.append(c)
    if save_path is not None:
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.Set3(np.linspace(0, 1, len(mod_names)))
        bars = ax.bar(mod_names, means, yerr=ci95s, color=colors,
                      edgecolor='black', linewidth=0.5, capsize=5,
                      error_kw={'elinewidth': 1.5, 'ecolor': 'black'})
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Accuracy')
        ax.set_xlabel('Modulation Type')
        ax.set_title(f'{model_name} - Accuracy per Modulation '
                     f'(mean ± 95% CI over {len(per_seed_mod_accs)} seeds)')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        for bar, m, c in zip(bars, means, ci95s):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + c + 0.01,
                    f'{m:.3f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{save_path}/{model_name.replace(" ", "_")}_mod_acc_multiseed.png',
                    dpi=300, bbox_inches='tight')
        plt.close()

    return dict(zip(mod_names, means)), dict(zip(mod_names, ci95s))

def run_cumulant_baseline_experiment():
    print("\n=== [A] Running Cumulants + SVM Baseline ===")
    # Use a moderate dataset size for fast baseline run (4800 signals, 200 samples/combo), 20% test, 80% train
    X, y, _ = generate_dataset(num_samples_per_combo=200)
    # Per-frame z-score normalize to match CNN input
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True)
    X_norm = (X - mean) / (std + 1e-8)
    X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=42, stratify=y)
    acc, cap_pair_acc, _ = run_cumulant_svm(X_train, y_train, X_test, y_test)
    return {"cumulant_svm_acc": float(acc), "cumulant_svm_cap_pair_acc": float(cap_pair_acc)}


def run_multiseed_and_benchmarks(seeds=(42, 101, 202), steps_per_epoch=141):
    print("\n=== [B] Fixed Multi-SNR Test Set & On-the-Fly Multi-Seed Training ===")
    os.makedirs("fyp/results", exist_ok=True)
    fixed_test_ds = generate_fixed_snr_dataset(
        snr_points=(-6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0),
        n_per_mod_snr=100,  # 9 SNRs * 8 mods * 100 = 7,200 fixed test samples
        seed=1234
    )
    fixed_val_ds = generate_fixed_snr_dataset(
        snr_points=(-3.0, 0.0, 6.0, 12.0, 18.0),
        n_per_mod_snr=100,  # 5 * 8 * 100 = 4,000 fixed validation samples
        seed=5678
    )
    val_loader = DataLoader(fixed_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(fixed_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class LimitedIterable:           # limit and stop onTheFly loop
        def __init__(self, iterable_ds, steps, batch_size):
            self.iterable_ds = iterable_ds
            self.steps = steps
            self.batch_size = batch_size

        def __iter__(self):
            it = iter(self.iterable_ds)
            for _ in range(self.steps):
                xs, ys, snrs = [], [], []
                for _ in range(self.batch_size):
                    x, y, s = next(it)
                    xs.append(x)
                    ys.append(y)
                    snrs.append(s)
                yield torch.stack(xs), torch.stack(ys), torch.stack(snrs)

        def __len__(self):
            return self.steps

    model_names = ["Lightweight CNN", "1D CNN", "Robust CNN"]
    summary = {}

    for name in model_names:
        seed_accs         = []
        low_snr_accs      = []   # -6 and -3 dB combined
        high_snr_accs     = []   # 15 and 18 dB combined
        per_seed_mod_accs = []

        for s in seeds:
            set_all_seeds(s)
            model = get_model(name)
            train_ds = OnTheFlyTrainDataset(snr_min=-6.0, snr_max=18.0, augment=True, seed=s)
            train_loader = LimitedIterable(train_ds, steps=steps_per_epoch, batch_size=BATCH_SIZE)

            _, _ = train_model(model, train_loader, val_loader, f"{name}_seed{s}")
            ckpt = f"fyp/models/best_{f'{name}_seed{s}'.replace(' ', '_')}.pth"
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
            model.to(DEVICE)

            criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
            _, test_acc = evaluate(model, test_loader, criterion, DEVICE)
            seed_accs.append(test_acc)

            mod_acc = compute_per_modulation_accuracy(model, test_loader)
            per_seed_mod_accs.append(mod_acc)
            compute_per_modulation_accuracy(model, test_loader, model_name=f"{name}_seed{s}", save_path="fyp/results")
            
            # Per-SNR breakdown on fixed_test_ds
            model.eval()
            all_X, all_y, all_snr = fixed_test_ds.tensors
            preds_list = []
            with torch.no_grad():
                for i in range(0, len(all_X), BATCH_SIZE):
                    xb = all_X[i:i+BATCH_SIZE].to(DEVICE)
                    out = model(xb)
                    preds_list.append(out.argmax(dim=1).cpu().numpy())
            preds = np.concatenate(preds_list)
            y_np = all_y.numpy()
            snr_np = all_snr.numpy()

            low_mask = np.isin(snr_np, [-6.0, -3.0])
            high_mask = np.isin(snr_np, [15.0, 18.0])
            low_snr_accs.append(float(np.mean(preds[low_mask] == y_np[low_mask])))
            high_snr_accs.append(float(np.mean(preds[high_mask] == y_np[high_mask])))

        mod_mean, mod_ci = plot_modulation_accuracy_multiseed(per_seed_mod_accs, name, save_path="fyp/results")
        
        # MACs / FLOPs & Latency (measured once per architecture)
        bench_model = get_model(name).to(DEVICE)
        macs, flops, params = compute_macs_flops(bench_model)
        lat = benchmark_latency_protocol(bench_model, batch_size=BATCH_SIZE, warmup_runs=50, timed_runs=100)

        mean_all, ci_all = mean_and_ci95(seed_accs)
        mean_low, ci_low = mean_and_ci95(low_snr_accs)
        mean_high, ci_high = mean_and_ci95(high_snr_accs)

        summary[name] = {
            "params": params,
            "macs": macs,
            "flops": flops,
            "latency": lat,
            "overall_test_acc_mean": mean_all,
            "overall_test_acc_ci95": ci_all,
            "low_snr_acc_mean": mean_low,
            "low_snr_acc_ci95": ci_low,
            "high_snr_acc_mean": mean_high,
            "high_snr_acc_ci95": ci_high,
            "per_seed_test_acc": [float(x) for x in seed_accs],
            "per_modulation_acc_mean": mod_mean,
            "per_modulation_acc_ci95": mod_ci,
            "per_seed_modulation_acc": per_seed_mod_accs,
        }
        print(
            f"{name}: Overall={mean_all:.4f} ± {ci_all:.4f} | "
            f"Low SNR(-6,-3dB)={mean_low:.4f} ± {ci_low:.4f} | "
            f"High SNR(15,18dB)={mean_high:.4f} ± {ci_high:.4f} | "
            f"Latency={lat['batch_ms_mean']:.3f} ms/batch"
        )
        print(f"  Per-modulation acc (mean ± 95% CI over {len(seeds)} seeds):")
        for mod in mod_mean:
            print(f"    {mod:<6s} {mod_mean[mod]:.4f} ± {mod_ci[mod]:.4f}")

    os.makedirs("fyp/results", exist_ok=True)
    with open("fyp/results/new_experiments.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    os.makedirs("fyp/models", exist_ok=True)
    os.makedirs("fyp/results", exist_ok=True)
    svm_res = run_cumulant_baseline_experiment()
    cnn_res = run_multiseed_and_benchmarks(seeds=(42, 101, 202), steps_per_epoch=50)
    with open("fyp/results/svm_baseline.json", "w") as f:
        json.dump(svm_res, f, indent=2)
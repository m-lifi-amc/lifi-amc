import time
import numpy as np
import torch
from torch.utils.data import IterableDataset, TensorDataset, DataLoader
from configg import (
    SAMPLE_LENGTH, MODULATIONS, NUM_CLASSES, DISTANCES,
    SNR_MIN, SNR_MAX, BATCH_SIZE, DEVICE
)
from signall import MODULATION_GEN, apply_channel, clean_signal


def normalize_frame(x):
    mean = np.mean(x)
    std = np.std(x)
    return ((x - mean) / (std + 1e-8)).astype(np.float32)


def augment_tensor(x):
    """shift + scale + small noise augmentation."""
    if np.random.random() > 0.5:
        shift = int(np.random.randint(-16, 16))
        x = torch.roll(x, shifts=shift, dims=-1)
        scale = float(np.random.uniform(0.85, 1.15))
        x = x * scale
        if np.random.random() > 0.5:
            x = x + torch.randn_like(x) * 0.01
    return x


class OnTheFlyTrainDataset(IterableDataset):
    """Generates fresh synthetic training waveforms on the fly."""
    def __init__(self, snr_min=SNR_MIN, snr_max=SNR_MAX, augment=True, seed=42):
        super().__init__()
        self.snr_min = snr_min
        self.snr_max = snr_max
        self.augment = augment
        self.rng = np.random.default_rng(seed)   # seed (pseudo random generator)

    def __iter__(self):
        while True:
            mod_idx = int(self.rng.integers(0, NUM_CLASSES))
            mod_name = MODULATIONS[mod_idx]
            dist = float(self.rng.choice(DISTANCES))
            snr_db = float(self.rng.uniform(self.snr_min, self.snr_max))

            clean = MODULATION_GEN[mod_name]()
            noisy = apply_channel(clean, dist, snr_db)
            noisy = clean_signal(noisy)
            norm_x = normalize_frame(noisy)

            x_t = torch.from_numpy(norm_x)
            if self.augment:
                x_t = augment_tensor(x_t)

            yield x_t, torch.tensor(mod_idx, dtype=torch.long), torch.tensor(snr_db, dtype=torch.float32)


def generate_fixed_snr_dataset(snr_points=(-6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0),
                              n_per_mod_snr=300, seed=1234):
    """Generate a deterministic evaluation set at fixed discrete SNR points."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    X_list, y_list, snr_list = [], [], []
    for snr_db in snr_points:
        for mod_idx, mod_name in enumerate(MODULATIONS):
            gen_fn = MODULATION_GEN[mod_name]
            for _ in range(n_per_mod_snr):
                dist = float(rng.choice(DISTANCES))
                clean = gen_fn()
                noisy = apply_channel(clean, dist, float(snr_db))
                noisy = clean_signal(noisy)
                X_list.append(normalize_frame(noisy))
                y_list.append(mod_idx)
                snr_list.append(float(snr_db))

    X_t = torch.tensor(np.array(X_list), dtype=torch.float32)
    y_t = torch.tensor(np.array(y_list), dtype=torch.long)
    snr_t = torch.tensor(np.array(snr_list), dtype=torch.float32)
    return TensorDataset(X_t, y_t, snr_t)


def compute_macs_flops(model, input_len=SAMPLE_LENGTH):
    """Compute MACs and FLOPs for a single 1D input [1, input_len]."""
    dummy = torch.randn(1, input_len, device=next(model.parameters()).device)
    try:
        from thop import profile
        macs, params = profile(model, inputs=(dummy,), verbose=False)
        flops = 2.0 * macs
        return int(macs), int(flops), int(params)
    except ImportError:
        params = sum(p.numel() for p in model.parameters())
        return None, None, params


def benchmark_latency_protocol(model, batch_size=BATCH_SIZE, warmup_runs=50, timed_runs=100):
    """Measure batch and per-sample inference latency with explicit warm-up and timed runs."""
    model.eval()
    x_dummy = torch.randn(batch_size, SAMPLE_LENGTH, device=DEVICE)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(x_dummy)
        if DEVICE.type == "xpu":
            torch.xpu.synchronize()

        latencies_ms = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = model(x_dummy)
            if DEVICE.type == "xpu":
                torch.xpu.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_batch_ms = float(np.mean(arr))
    std_batch_ms = float(np.std(arr, ddof=1))
    mean_sample_ms = mean_batch_ms / batch_size
    return {
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "batch_size": batch_size,
        "batch_ms_mean": mean_batch_ms,
        "batch_ms_std": std_batch_ms,
        "sample_ms_mean": mean_sample_ms,
    }


def mean_and_ci95(values):
    """Return mean and 95% confidence interval (CI) half-width across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, 0.0
    sd = float(np.std(arr, ddof=1))
    ci95 = 1.96 * sd / np.sqrt(len(arr))
    return mean, ci95
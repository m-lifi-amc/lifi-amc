import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
from scipy.signal import welch
from configg import SAMPLE_LENGTH, SYMBOL_LENGTH, MODULATIONS, DISTANCES
from signall import (
    MODULATION_GEN, apply_path_loss, apply_led_nonlinearity,
    apply_photodiode_response, apply_bandwidth_limit,
    apply_clock_jitter, apply_awgn, clean_signal
)


def ber_ook_theory(snr_db):
    """Theoretical BER for unipolar OOK with optimal threshold at half-amplitude (1/2) under AWGN."""
    snr_lin = 10.0 ** (snr_db / 10.0)    # linear SNR
    return 0.5 * erfc(np.sqrt(snr_lin / 2.0))   # the Q function probability; area where the noise & BER exist 


def ber_4pam_theory(snr_db):
    """Approximate symbol/bit BER for M=4 PAM over AWGN"""
    M = 4
    snr_lin = 10.0 ** (snr_db / 10.0)
    ser = 2.0 * (1.0 - 1.0 / M) * 0.5 * erfc(np.sqrt((3.0 * snr_lin) / (2.0 * (M**2 - 1))))
    return ser / np.log2(M)    # SER: symbol error rate


def check_ber_ook(snr_grid=(-4, 0, 2, 4, 6, 8, 10, 12), n_frames=500):
    """Check simulated OOK threshold detection BER vs theoretical curve in pure AWGN."""
    sim_bers = []
    for snr_db in snr_grid:
        errs, total_bits = 0, 0
        n_syms = SAMPLE_LENGTH // SYMBOL_LENGTH
        for _ in range(n_frames):
            bits = np.random.randint(0, 2, n_syms)
            clean = np.repeat(bits, SYMBOL_LENGTH).astype(np.float32)
            # for accurate SNR, remove the mean (AC component), add the noise, then add the mean back
            ac = clean - np.mean(clean)      
            noisy_ac = apply_awgn(ac, snr_db) + np.mean(clean)
            
            centers = np.arange(SYMBOL_LENGTH // 2, SAMPLE_LENGTH, SYMBOL_LENGTH)  # center the samples
            hat_bits = (noisy_ac[centers] >= 0.5).astype(int)  # decision, if > 0.5 -> 1
            errs += np.sum(hat_bits != bits)
            total_bits += n_syms
        sim_bers.append(errs / total_bits)

    snr_arr = np.array(snr_grid, dtype=float)
    plt.figure(figsize=(8, 5))
    plt.semilogy(snr_arr, sim_bers, 'o-', label='Simulated OOK (AWGN)')
    plt.semilogy(snr_arr, ber_ook_theory(snr_arr), '--', label='Theoretical OOK')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Bit Error Rate (BER)')
    plt.title('Simulator Sanity Check: OOK BER vs. SNR')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('fyp/results/figures/sanity_ber_ook.png', dpi=300)
    plt.close()


def check_dco_ofdm_psd(fs=1e6, n_frames=200):
    """Compare DCO-OFDM PSD before and after bandwidth limitation."""
    psd_before, psd_after = None, None
    for _ in range(n_frames):
        sig = MODULATION_GEN['DCO-OFDM']()
        sig_bw = apply_bandwidth_limit(sig.copy())
        f, p1 = welch(sig, fs=fs, nperseg=256)     # welch: calculate Power Spectral Density
        _, p2 = welch(sig_bw, fs=fs, nperseg=256)
        psd_before = p1 if psd_before is None else psd_before + p1
        psd_after = p2 if psd_after is None else psd_after + p2

    psd_before /= n_frames
    psd_after /= n_frames

    plt.figure(figsize=(8, 5))
    plt.semilogy(f / 1e3, psd_before, label='Before Bandwidth Filter')
    plt.semilogy(f / 1e3, psd_after, label='After Bandwidth Filter')
    plt.xlabel('Normalized / Nominal Frequency (kHz, fs=1 MHz reference)')
    plt.ylabel('PSD')
    plt.title('DCO-OFDM Power Spectral Density Check')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('fyp/results/figures/sanity_dco_ofdm_psd.png', dpi=300)
    plt.close()


def generate_ablation_dataset(stage, n_per_combo=400, snr_range=(0.0, 18.0)):
    X, y = [], []
    for mod_idx, mod_name in enumerate(MODULATIONS):
        gen_fn = MODULATION_GEN[mod_name]
        for dist in DISTANCES:
            for _ in range(n_per_combo):
                s = gen_fn()
                snr_db = np.random.uniform(*snr_range)
                if stage == 'awgn_only':
                    x = apply_awgn(s, snr_db)
                elif stage == 'awgn_nonlin_bw':
                    x = apply_path_loss(s, dist)
                    x = apply_led_nonlinearity(x)
                    x = apply_photodiode_response(x)
                    x = apply_bandwidth_limit(x)
                    x = apply_awgn(x, snr_db)
                    x = np.clip(x, 0, 1)
                elif stage == 'full_channel':
                    x = apply_path_loss(s, dist)
                    x = apply_led_nonlinearity(x)
                    x = apply_photodiode_response(x)
                    x = apply_bandwidth_limit(x)
                    x = apply_clock_jitter(x)
                    x = apply_awgn(x, snr_db)
                    x = np.clip(x, 0, 1)
                else:
                    raise ValueError(f"Unknown stage: {stage}")
                x = clean_signal(x)
                mean = np.mean(x)
                std = np.std(x)
                x = (x - mean) / (std + 1e-8)
                X.append(x.astype(np.float32))
                y.append(mod_idx)
    return np.array(X), np.array(y)


if __name__ == '__main__':
    import os
    os.makedirs('fyp/results/figures', exist_ok=True)
    check_ber_ook()
    check_dco_ofdm_psd()
    print("Sanity check figures saved to fyp/results/figures/")
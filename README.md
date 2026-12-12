#CNN-based Modulation Prediction in Li-Fi Systems

#Overview
This project implements three 1D CNN architectures for automatic modulation classification (AMC) in Li-Fi systems.

# Contents
- `report.pdf` - Full FYP report
- `1req.txt` - Pytorch libraries and dependencies
- `configg.py` - Configuration parameters
- `signall.py` - Signal generation + channel model
- `dattaset.py` - PyTorch dataset and data loaders
- `modeels.py` - CNN architectures (Lightweight, 1D, Robust)
- `trainn.py` - Training pipeline
- `resultss.py` - Visualization and evaluation
- `mainn.py` - Main script
- `svmBaseline.py` - script that adds a SVM test reference
- `onTheFly.py` - adding on-the-fly generated data
- `validation.py` - add MACs/FLOPs complexity metrics
- `checkk.py` - apply SVM test reference and on-the-fly data

#Key Results: test accuracy at [0:18dB]

Lightweight 1D CNN | 83.8% | 45 KB | 9.5 ms per batch | 11.5k parameters |
Standard 1D CNN | 85.0% | 559 KB | 29.8 ms per batch | 143k parameters |
Robust 1D CNN | 84.2% | 1,179 KB | 52.3 ms per batch | 302k parameters |

# Contact

For questions, please contact: majd75connect@proton.me

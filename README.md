# Ranked Right, Called Wrong

**Voice Deepfake Detection from Scratch on a Small GPU**

Three voice deepfake detectors, trained from scratch on a single 4 GB GPU (GTX 1050 Ti), compared on the same speaker-disjoint split, with fusion, an external benchmark and a Streamlit demo.

No pretrained speech models are used. Everything here, from the MFCC baseline to the raw-waveform network, is trained on the data in this repo's splits.

![Streamlit app](docs/app_screenshot.png)

---

## What's in this project

| Model | Input | Architecture | Parameters |
| :--- | :--- | :--- | ---: |
| **M1** | 20 MFCCs, mean + std over the whole clip (40 features) | L2 logistic regression | 41 |
| **M2** | 128-band log-mel spectrogram of a 3 s crop (128 × 188) | 4-block 2D CNN, global average pooling | 97,521 |
| **M3** | Raw 16 kHz waveform, 3 s crop (48,000 samples) | Strided 1D stem, 4 residual 1D blocks, BiGRU (RawNet-style) | 227,745 |

On top of these:

- **RawBoost-style + µ-law augmentation** (`-RB` variants). Band-pass colouring with saturation, impulsive noise, coloured additive noise, G.711 µ-law companding and a telephone band-pass. This is our own simplified implementation inspired by RawBoost, not the original code.
- **Score fusion.** Platt/isotonic averaging, and a stacked logistic regression fitted on validation log-odds.
- **Unsupervised threshold adaptation.** A 2-component GMM fitted to unlabeled target scores in log-odds space (needs a batch of target audio).
- **Streamlit app.** Upload a file or record from the microphone and see every detector's score against its own cutoff.

## Results

### Held-out test (3,162 clips, at validation cutoffs)

| Model | Accuracy % | AUC [95% CI] | EER % | Real / fake caught % |
| :--- | ---: | :---: | ---: | :---: |
| M1 MFCC + LogReg | 78.59 | 0.898 [0.886, 0.910] | 15.62 | 96.5 / 60.7 |
| M2 2D CNN | 91.05 | 0.963 [0.955, 0.969] | 8.41 | 99.7 / 82.4 |
| M2-RB | 92.47 | 0.958 [0.950, 0.965] | 8.73 | 97.8 / 87.2 |
| M3 RawNet-Lite | 89.91 | 0.960 [0.954, 0.966] | 10.47 | 92.5 / 87.3 |
| M3-RB | 88.96 | 0.952 [0.944, 0.959] | 11.13 | 92.2 / 85.7 |
| **Stacked M2-RB + M3-RB** (app default) | 92.28 | 0.963 | **7.81** | – |

The two deep models beat MFCC clearly and are statistically tied with each other in AUC (paired bootstrap).

![Test ROC curves](results/comparison/roc_curves_test.png)

### External benchmark: DEEP-VOICE (8 real / 56 fake)

| System | AUC | EER % | Accuracy at val. cutoff % | Fake caught % |
| :--- | ---: | ---: | ---: | ---: |
| M1 | 0.770 | 26.79 | 12.50 | 0.0 |
| M2 | 0.895 | 23.21 | 26.56 | 16.1 |
| M2-RB | 0.951 | 6.25 | 53.12 | 46.4 |
| M3 | 0.797 | 36.61 | 28.12 | 17.9 |
| M3-RB | 0.877 | 15.18 | 31.25 | 21.4 |
| Stacked M2-RB + M3-RB | 0.960 | 7.14 | 39.06 | 30.4 |

This is where the title comes from. Every model still **ranks** DEEP-VOICE clips above chance (ranked right), but the **cutoffs learned on validation data do not transfer** (called wrong). All of them call most fakes real, and none beats the 87.5% you'd get by always answering "fake". The GMM cutoff, fitted to the unlabeled DEEP-VOICE scores, brings the stacked system to 85.94% accuracy (86.6% balanced; 7/8 real and 48/56 fake correct).

![DEEP-VOICE score distributions](results/fusion_adaptation_rawboost/deepvoice_score_distributions_rawboost.png)

> **Read these numbers with care.** DEEP-VOICE has only 8 real recordings, and the 56 fakes are conversions of those same 8. The augmentation, fusion and GMM steps were added *after* the first DEEP-VOICE results were seen, so the external figures for the final system are optimistic. All results come from single training runs.

## Datasets

The audio is **not** included in this repo. Download it from the original sources:

| Dataset | Role | Link |
| :--- | :--- | :--- |
| In-the-Wild (Müller et al., 2022) | train / val / test, split by speaker | [Kaggle copy](https://www.kaggle.com/datasets/abdallamohamed312/in-the-wild-audio-deepfake) |
| adarsh-deepfake (8 TTS generators) | train / val / test, split by file | [Kaggle](https://www.kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset) |
| Fake Audio Dataset (ElevenLabs & Respeecher) | train / val / test, fake only | [Mendeley Data](https://data.mendeley.com/datasets/79g59sp69z/1) |
| DEEP-VOICE (Bird & Lotfi, 2023) | external evaluation only | [Kaggle](https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition) |

| Split | Total | In-the-Wild (R / F) | adarsh (R / F) | ElevenLabs (F) |
| :--- | ---: | :---: | :---: | ---: |
| Train | 20,506 | 8,557 / 8,035 | 1,696 / 1,738 | 480 |
| Validation | 4,000 | 1,861 / 1,805 | 139 / 148 | 47 |
| Test | 3,162 | 1,533 / 1,303 | 48 / 218 | 60 |

Every split is balanced 50/50 real/fake. Place the datasets like this:

```
datasets/
├── in_the_wild/            # must contain meta.csv (used for the speaker split)
├── adarsh-deepfake/        # real_samples/ + one folder per generator
├── elevenlabs_respeech/
└── deep_voice/             # KAGGLE/AUDIO/{REAL,FAKE}/
```

## Repository layout

```
app/app.py                          Streamlit application
src/01_build_splits.py              build balanced, speaker-disjoint splits
src/02_train_mfcc.py                M1  MFCC + logistic regression
src/03_train_cnn.py                 M2  2D CNN on log-mel
src/04_train_rawnet.py              M3  RawNet-Lite on raw waveform
src/05_compare.py                   comparison table, ROC curves
src/06_calibration_fusion_adapt.py  fusion + GMM for the base models
src/07_train_rawboost_m2_m3.py      M2-RB and M3-RB
src/08_eval_rawboost_fusion_adapt.py fusion + GMM for the augmented models
src/09_eval_mixed_fusion.py         ablation: M2-RB + non-augmented M3
src/rawboost_aug.py                 RawBoost-style + µ-law augmentation
splits/                             train / val / test / DEEP-VOICE CSVs
results/                            checkpoints, metrics, plots, fusion models
```

The trained checkpoints are in `results/`, so **the app runs without retraining**.

## Running it

Tested on Windows 11, Python 3.13, PyTorch 2.14 (CUDA 12.6) with a GTX 1050 Ti. A CPU is enough for the app.

```bash
git clone https://github.com/PrabhavaUV/voice-deepfake-detection-from-scratch.git
cd voice-deepfake-detection-from-scratch
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt # install the CUDA build of PyTorch from pytorch.org if you want GPU training
```

### Demo app

```bash
streamlit run app/app.py
```

The default detector is the stacked M2-RB + M3-RB system. There's also an option to score overlapping 3 s windows (1.5 s hop) for longer clips. Each run is logged to `results/app_test_history.csv`.

### Reproducing the experiments

> The training and evaluation scripts in `src/` use a hard-coded project root (`BASE_DIR` / `SPLITS_DIR` / `DATASETS_DIR = C:\Users\Admin\Desktop\DL_Final...`) near the top of each file. Change it to your own path first. The CSVs in `splits/` also store absolute Windows paths, so run step 1 again to regenerate them for your machine.

```bash
python src/01_build_splits.py
python src/02_train_mfcc.py
python src/03_train_cnn.py
python src/04_train_rawnet.py
python src/05_compare.py
python src/06_calibration_fusion_adapt.py
python src/07_train_rawboost_m2_m3.py
python src/08_eval_rawboost_fusion_adapt.py
python src/09_eval_mixed_fusion.py
```

Training time on the GTX 1050 Ti was about 25–67 minutes per deep model (12 epochs, batch size 32, mixed precision), roughly 3 hours for all four.

## Limitations

- In-the-Wild is split by speaker. adarsh and ElevenLabs/Respeecher are split only by file, and the real adarsh clips come from a single source.
- M1 sees the whole clip, while M2 and M3 see one 3 s window (the centre crop at test time). M2 and M3 also use different losses (BCE vs. focal), so their comparison is between full training recipes.
- The GMM cutoff is transductive. It can't be used on a single upload, which is why the app uses fixed validation cutoffs.
- The app's verdict is not a forensic judgement. On audio from a new source, the fixed cutoff can be badly off.

## Paper

P. Upadhyaya V and D. T L, "Ranked Right, Called Wrong: Voice Deepfake Detection from Scratch on a Small GPU," *Journal Publication of International Research for Engineering and Management (JOIREM)*, vol. 4, no. 11, Nov. 2026.

Department of MCA, R V College of Engineering, Bengaluru.

## Acknowledgements

The datasets belong to their authors: Müller et al. (In-the-Wild), adarshsingh0903 (adarsh-deepfake), M. Beltran and D. M. Ballesteros L. (ElevenLabs & Respeecher), and J. J. Bird and A. Lotfi (DEEP-VOICE). The augmentation is inspired by RawBoost (Tak et al., ICASSP 2022), and M3 follows the RawNet2 / RawNetLite line of raw-waveform detectors.

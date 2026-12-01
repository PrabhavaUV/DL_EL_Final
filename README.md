# Real or Fake Detection

Voice deepfake detection trained from scratch on a single 4 GB GPU (GTX 1050 Ti). It compares three models on the same data split, combines them with score fusion, and includes a Streamlit app for testing your own audio.

No pretrained speech models are used.

## Models

| Model | Input | Architecture | Parameters |
| :--- | :--- | :--- | ---: |
| **M1** | 20 MFCCs, mean + std over the clip | Logistic regression | 41 |
| **M2** | 128-band log-mel spectrogram, 3 s crop | 2D CNN | 97,521 |
| **M3** | Raw 16 kHz waveform, 3 s crop | 1D residual CNN + BiGRU (RawNet-style) | 227,745 |

The `-RB` variants of M2 and M3 are trained with RawBoost-style noise and µ-law telephone augmentation. The app's default detector is a stacked logistic regression over **M2-RB + M3-RB**.

## Results (held-out test, 3,162 clips)

| Model | Accuracy % | AUC | EER % |
| :--- | ---: | ---: | ---: |
| M1 MFCC + LogReg | 78.59 | 0.898 | 15.62 |
| M2 2D CNN | 91.05 | 0.963 | 8.41 |
| M2-RB | 92.47 | 0.958 | 8.73 |
| M3 RawNet-Lite | 89.91 | 0.960 | 10.47 |
| M3-RB | 88.96 | 0.952 | 11.13 |
| **Stacked M2-RB + M3-RB** | 92.28 | 0.963 | **7.81** |

On the external DEEP-VOICE set (8 real / 56 fake), the stacked model still ranks clips well (AUC 0.960). Its fixed cutoff doesn't transfer to the new source, though, and it misses many of the fakes. Treat the app's verdict on audio from a new source with caution.

## Datasets

The audio isn't included. Download it from:

- [In-the-Wild](https://www.kaggle.com/datasets/abdallamohamed312/in-the-wild-audio-deepfake) (split by speaker)
- [adarsh audio deepfake dataset](https://www.kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset)
- [Fake Audio Dataset (ElevenLabs & Respeecher)](https://data.mendeley.com/datasets/79g59sp69z/1)
- [DEEP-VOICE](https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition) (evaluation only)

Then place them like this:

```
datasets/
├── in_the_wild/          # must contain meta.csv
├── adarsh-deepfake/
├── elevenlabs_respeech/
└── deep_voice/
```

## Repository layout

```
app/app.py                            Streamlit app
src/01_build_splits.py                build train / val / test splits
src/02_train_mfcc.py                  M1
src/03_train_cnn.py                   M2
src/04_train_rawnet.py                M3
src/05_compare.py                     comparison and ROC curves
src/06_calibration_fusion_adapt.py    fusion for the base models
src/07_train_rawboost_m2_m3.py        M2-RB and M3-RB
src/08_eval_rawboost_fusion_adapt.py  fusion for the augmented models
src/09_eval_mixed_fusion.py           fusion ablation
src/rawboost_aug.py                   augmentation
splits/                               split CSVs
results/                              trained models, metrics and plots
```

## Setup

```bash
git clone https://github.com/PrabhavaUV/real-or-fake-detection.git
cd real-or-fake-detection
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org).

## Run the app

```bash
streamlit run app/app.py
```

Upload an audio file or record from the microphone. The app shows every detector's fake probability against its own threshold.

## Retrain from scratch

The scripts in `src/` have the project path hard-coded near the top (`C:\Users\Admin\Desktop\DL_Final`). Change it to your own folder first, then run:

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

On a GTX 1050 Ti, training the four deep models takes about 3 hours in total.

## Credits

The datasets belong to their original authors. The augmentation is inspired by RawBoost (Tak et al., 2022).

Prabhava Upadhyaya V, Department of MCA, R V College of Engineering, Bengaluru.

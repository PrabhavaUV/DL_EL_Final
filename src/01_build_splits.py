import glob
import os
import random
import numpy as np
import pandas as pd

SEED = 42
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

DATASETS_DIR = r"C:\Users\Admin\Desktop\DL_Final\datasets"
SPLITS_DIR = r"C:\Users\Admin\Desktop\DL_Final\splits"


def find_audio_files(root_dir):
    """Collect all audio file paths recursively while skipping hidden/macOS files."""
    found = []
    if not os.path.isdir(root_dir):
        return found
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(AUDIO_EXT) and not fname.startswith("._"):
                found.append(os.path.join(dirpath, fname))
    return sorted(found)


def collect_in_the_wild(itw_dir, rng):
    """Load In-the-Wild metadata and split speakers 80/10/10 so speakers never overlap."""
    records = []
    meta_matches = glob.glob(os.path.join(itw_dir, "**", "meta.csv"), recursive=True)
    if not meta_matches:
        print("[WARN] meta.csv not found in in_the_wild; falling back to folder scan.")
        for p in find_audio_files(itw_dir):
            low = p.lower()
            label = 0 if ("bona" in low or "real" in low) else 1
            records.append({"path": p, "label": label, "source": "in_the_wild", "speaker": "unknown"})
        speakers = sorted({r["speaker"] for r in records})
        rng.shuffle(speakers)
        n_sp = len(speakers)
        train_sp = set(speakers[: int(0.80 * n_sp)])
        val_sp = set(speakers[int(0.80 * n_sp) : int(0.90 * n_sp)])
        for r in records:
            sp = r["speaker"]
            r["split"] = "train" if sp in train_sp else ("val" if sp in val_sp else "test")
            del r["speaker"]
        return records

    meta_path = meta_matches[0]
    base_dir = os.path.dirname(meta_path)
    df_meta = pd.read_csv(meta_path)

    # Detect file, speaker, and label column names flexibly
    file_col = next((c for c in df_meta.columns if c.lower() in ("file", "path", "filename", "audio")), df_meta.columns[0])
    spk_col = next((c for c in df_meta.columns if "speaker" in c.lower()), None)
    lbl_col = next((c for c in df_meta.columns if "label" in c.lower() or "target" in c.lower()), None)

    for _, row in df_meta.iterrows():
        rel_or_abs = str(row[file_col]).strip()
        audio_path = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(base_dir, rel_or_abs)
        if not os.path.exists(audio_path):
            candidate = os.path.join(base_dir, "wav", os.path.basename(rel_or_abs))
            if os.path.exists(candidate):
                audio_path = candidate
            else:
                continue

        if lbl_col is not None:
            lbl_text = str(row[lbl_col]).strip().lower()
            label = 0 if ("bona" in lbl_text or "real" in lbl_text or lbl_text == "0") else 1
        else:
            label = 0 if "real" in audio_path.lower() else 1

        speaker = str(row[spk_col]).strip() if spk_col is not None else os.path.basename(os.path.dirname(audio_path))
        records.append({"path": audio_path, "label": label, "source": "in_the_wild", "speaker": speaker})

    # Group by speaker so one person never appears in both train and test
    speakers = sorted({r["speaker"] for r in records})
    rng.shuffle(speakers)
    n_sp = len(speakers)
    n_train = max(1, int(0.80 * n_sp))
    n_val = max(1 if n_sp > 2 else 0, int(0.10 * n_sp))
    train_sp = set(speakers[:n_train])
    val_sp = set(speakers[n_train : n_train + n_val])

    for r in records:
        sp = r["speaker"]
        if sp in train_sp:
            r["split"] = "train"
        elif sp in val_sp:
            r["split"] = "val"
        else:
            r["split"] = "test"
        del r["speaker"]

    return records


def collect_adarsh(adarsh_dir, rng):
    """Map adarsh-deepfake real_samples as 0 and all 8 modern TTS folders as 1."""
    records = []
    for p in find_audio_files(adarsh_dir):
        parts = [part.lower() for part in os.path.relpath(p, adarsh_dir).split(os.sep)]
        label = 0 if any("real" in part or "bona" in part for part in parts) else 1
        records.append({"path": p, "label": label, "source": "adarsh_deepfake"})

    # Shuffle deterministically and split 80/10/10 per class
    by_label = {0: [r for r in records if r["label"] == 0], 1: [r for r in records if r["label"] == 1]}
    out = []
    for _, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        i1, i2 = int(0.80 * n), int(0.90 * n)
        for idx, item in enumerate(items):
            item["split"] = "train" if idx < i1 else ("val" if idx < i2 else "test")
            out.append(item)
    return out


def collect_elevenlabs(el_dir, rng):
    """Load ElevenLabs & Respeecher synthetic clips (label=1) and split 80/10/10."""
    files = find_audio_files(el_dir)
    rng.shuffle(files)
    n = len(files)
    i1, i2 = int(0.80 * n), int(0.90 * n)
    out = []
    for idx, p in enumerate(files):
        split = "train" if idx < i1 else ("val" if idx < i2 else "test")
        out.append({"path": p, "label": 1, "source": "elevenlabs_respeech", "split": split})
    return out


def collect_deepvoice(dv_dir):
    """Collect DEEP-VOICE files into a separate unseen evaluation list (never trained on)."""
    kaggle_audio = os.path.join(dv_dir, "KAGGLE", "AUDIO")
    scan_root = kaggle_audio if os.path.isdir(kaggle_audio) else dv_dir
    records = []
    for p in find_audio_files(scan_root):
        parts = [part.lower() for part in os.path.relpath(p, scan_root).split(os.sep)]
        if "demonstration" in parts:
            continue
        if "real" in parts:
            records.append({"path": p, "label": 0, "source": "deep_voice", "split": "unseen"})
        elif "fake" in parts:
            records.append({"path": p, "label": 1, "source": "deep_voice", "split": "unseen"})
    return records


def balance_split(df_split, max_per_class, rng):
    """Downsample the majority class if needed so real and fake counts are balanced."""
    real_rows = df_split[df_split["label"] == 0]
    fake_rows = df_split[df_split["label"] == 1]
    if len(real_rows) == 0 or len(fake_rows) == 0:
        return df_split.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n_keep = min(len(real_rows), len(fake_rows))
    if max_per_class is not None and max_per_class > 0:
        n_keep = min(n_keep, max_per_class)

    real_idx = rng.sample(list(real_rows.index), n_keep)
    fake_idx = rng.sample(list(fake_rows.index), n_keep)
    combined = pd.concat([df_split.loc[real_idx], df_split.loc[fake_idx]], ignore_index=True)
    return combined.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    rng = random.Random(SEED)
    np.random.seed(SEED)

    itw_records = collect_in_the_wild(os.path.join(DATASETS_DIR, "in_the_wild"), rng)
    adarsh_records = collect_adarsh(os.path.join(DATASETS_DIR, "adarsh-deepfake"), rng)
    el_records = collect_elevenlabs(os.path.join(DATASETS_DIR, "elevenlabs_respeech"), rng)
    dv_records = collect_deepvoice(os.path.join(DATASETS_DIR, "deep_voice"))

    all_df = pd.DataFrame(itw_records + adarsh_records + el_records)
    if all_df.empty:
        raise RuntimeError("No audio files found across in_the_wild, adarsh-deepfake, and elevenlabs_respeech.")

    # Balance train (up to 12,000/class), val (up to 2,000/class), and test (up to 2,000/class)
    train_df = balance_split(all_df[all_df["split"] == "train"], max_per_class=12000, rng=rng)
    val_df = balance_split(all_df[all_df["split"] == "val"], max_per_class=2000, rng=rng)
    test_df = balance_split(all_df[all_df["split"] == "test"], max_per_class=2000, rng=rng)

    train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLITS_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)

    print("=== SPLIT SUMMARY ===")
    for name, frame in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n_real = int((frame["label"] == 0).sum())
        n_fake = int((frame["label"] == 1).sum())
        print(f"{name:5s}: total={len(frame):5d} | real={n_real:5d} | fake={n_fake:5d}")
        src_counts = frame.groupby(["source", "label"]).size().to_dict()
        print(f"       sources={src_counts}")

    if dv_records:
        dv_df = pd.DataFrame(dv_records).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        dv_df.to_csv(os.path.join(SPLITS_DIR, "deepvoice_unseen.csv"), index=False)
        print(f"unseen deep_voice: total={len(dv_df):5d} | real={int((dv_df['label']==0).sum()):5d} | fake={int((dv_df['label']==1).sum()):5d}")


if __name__ == "__main__":
    main()
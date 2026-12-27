# AVDD

This repository includes code for : [Audio Visual Dataset Distillation (TMLR 2024)](https://openreview.net/pdf?id=IJlbuSrXmk).

## Contents

- [Create env](#create-env)
- [Inference code](#inference-code)
- [Audio-visual retrieval](#audio-visual-retrieval)
- [Classwise training](#recommended-classwise-training)
- [Training](#training)
- [Citation](#-citation)

## Create env
```bash
conda create -n avdd python=3.9 -y
conda activate avdd
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118

git clone https://github.com/sakshamsingh1/AVDD
cd AVDD
pip install -r requirements.txt
```

## Inference code
Download and unzip VGG-10k distilled and real data.
```bash
bash scripts/download_vgg_subset.sh
```

**Evaluate VGG-10k data.** The code will evaluate 3 distilled data for 5 times.  
```bash
bash scripts/vgg10k_evaluate.sh
```
Note: Please uncomment different commands in the file to test different IPC settings \
Similar scripts are present for other datasets.

**Visualization** \
You can visualize the distilled data using the `visualize_data.ipynb` notebook. 

## Audio-visual retrieval

Train and evaluate **one IPC=20 distilled experiment** for class-wise audio-to-visual
and visual-to-audio retrieval. Reuse the environment above. No real training data
is required: the inputs are the released distilled tensors and the fixed
[five-per-class retrieval test subsets](https://huggingface.co/datasets/sakshamsingh1/AVDD_data/tree/main/retrieval_data).

Download VGGs-10K (`VGG_subset`), experiment 0:

```bash
bash scripts/download_retrieval_data.sh VGG_subset 0
```

The existing distilled ZIP is about 2.05 GB; the script keeps only the selected
experiment's final audio/image tensors and deletes the ZIP. The retained inputs,
including the retrieval subset, occupy about 158 MB. `AVE` and `VGG` are also
supported. MUSIC-21's original retrieval test subset has not been recovered.
An optional third argument sets the download directory (default: `data`).

Train, then evaluate the saved model:

```bash
python train_retrieval.py --dataset VGG_subset \
  --syn-data data/syn_data/VGG_subset_ipc20 --experiment 0 \
  --output outputs/retrieval/vgg_subset_exp0.pt

python evaluate_retrieval.py \
  --checkpoint outputs/retrieval/vgg_subset_exp0.pt \
  --test-data data/retrieval_data/vgg_subset_5_per_class.pt \
  --output outputs/retrieval/metrics.json
```

Defaults: seed `178645`, 30 epochs, batch size 32, factor-two decoding,
128-dimensional embeddings and a shared ArcFace classifier. The paper's
Appendices C/E specify audio/visual/classifier learning rates `1e-3/1e-4/1e-4`,
decay by `0.1` every 10 epochs, ArcFace scale `3.0` and margin `0.2`.
The scripts use CUDA when available; set `--device cpu` or `--device cuda:1`
to choose a device. Newly saved checkpoints use `.pt`; the loader accepts the
existing distilled `.pth` files. Training saves its configuration and loss history
beside the checkpoint. Evaluation reports R@1, R@5 (%) and median rank in both
directions, using cosine distance and the first same-class match.

VGGs-10K validation with the defaults above (experiment 0, PyTorch 2.1.1):

| Direction | This single run: R@1 / R@5 / MedR | Paper Table 6 means |
|---|---:|---:|
| A→V | 12.00 / 52.00 / 4.50 | 19.33 / 59.33 / 3.66 |
| V→A | 22.00 / 50.00 / 5.50 | 27.33 / 59.33 / 3.83 |

The end-to-end check passes, but this run falls below the paper's reported
averages; numerical reproduction remains unresolved. The recovered experimental
script had different defaults (including classifier learning rate and margin)
and did not call its learning-rate decay function. This release uses the
paper's stated values above. No test-set tuning or seed search was performed.

Visualize a query's top-5 results:

```bash
python visualize_retrieval.py \
  --checkpoint outputs/retrieval/vgg_subset_exp0.pt \
  --test-data data/retrieval_data/vgg_subset_5_per_class.pt \
  --direction a2v --query-index 0 --output outputs/retrieval/a2v.png

python visualize_retrieval.py \
  --checkpoint outputs/retrieval/vgg_subset_exp0.pt \
  --test-data data/retrieval_data/vgg_subset_5_per_class.pt \
  --direction v2a --query-index 0 --output outputs/retrieval/v2a.png
```

Green titles mark same-class results; red titles mark other classes. Audio is
shown as log-mel spectrograms because the released tensors contain no waveforms.

## [Recommended] Classwise Training
<details style="margin-top: -5px;">  
  <summary> More </summary>
  <ul>
    <li>Synthetic data can be learned independently for each class.</li>
    <li>Training all classes together with high class counts and images-per-class (IPC) may lead to out-of-memory (OOM) issues.</li>
    <li>This approach allows parallel training for each class.</li>
  </ul>
</details>

### Download classwise training data
```bash
# Open the script and uncomment the datasets you wish to download 
bash scripts/download_classwise_train_data.sh
```
Alternatively, you can generate class-wise data from the full training set using: ` python preprocess/create_classwise_data.py`

### Pre-saving real mean embeddings
```bash
# Basically we can pre-save real mean embeddings with ipc=1
bash scripts/create_classwise_buffer.sh
```
Alternatively, you can download pre-extracted embeddings from [huggingface](https://huggingface.co/datasets/sakshamsingh1/AVDD_data/tree/main/buffers)

### Learn synthetic data classwise
Now you can learn the synthetic data classwise with different IPCs
```bash
bash scripts/train_classwise.sh
```

### Evaluate classwise trained data
```bash
bash scripts/classwise_evaluate.sh
```

## Training

### Prepare data
Download preprocessed training data from huggingface
```bash
# Open the script and uncomment the datasets you wish to download
bash scripts/download_train_data.sh
```
<details style="margin-top: -8px;">
  <summary>Preparing preprocessed training/testing data (For eg. AVE)</summary>
  <ul>
    <li>Download <a href="https://drive.google.com/file/d/1FjKwe79e0u96vdjIVwfRQ1V6SoDHe7kK/view" target="_blank">AVE</a> dataset </li>
    <li>Extract audio/frames <code>preprocess/extract_audio_and_frames.py</code> </li>
    <li>Create training/testing dataset (.pt) file <code>preprocess/AVE_input_data.py</code> ( for VGG-subset see:  <code>preprocess/VGG_subset_input_data.py</code>) </li>
    <li>These scripts can be modified to support other datasets. </li>
    <li>We also provide metadata in <code>preprocess/meta_data</code> . </li>
  </ul>
</details>

### Herding
We provide the precomputed herding indices in `data/herding_data`

<details style="margin-top: -10px;">  
  <summary> More </summary>
  <ul>
  <li>The synthetic data is initialised with herding selected method.</li>
  <li> To compute herding data, we follow the pseudocode mentioned <a href="https://github.com/VICO-UoE/DatasetCondensation/issues/15#issuecomment-1242561403" target="_blank"> here </a>.</li>
  </ul>
</details>

### Launch training
Download preprocessed training data from huggingface
```bash
# Please open the script and refer to some examples here.
bash scripts/train_avdd.sh
```

## TODO

- [x] Inference code
- [x] Training code
- [x] Parallelized training code
- [x] Retrieval code

## 🤗 Citation

```
@article{kushwahaaudio,
  title={Audio-Visual Dataset Distillation},
  author={Kushwaha, Saksham Singh and Vasireddy, Siva Sai Nagender and Wang, Kai and Tian, Yapeng},
  journal={Transactions on Machine Learning Research}
}
```

The code is based on [Distribution Matching](https://github.com/VICO-UoE/DatasetCondensation), [AV-robustness](https://github.com/YapengTian/AV-Robustness-CVPR21)

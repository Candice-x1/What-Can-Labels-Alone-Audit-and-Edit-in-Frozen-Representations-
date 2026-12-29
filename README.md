# What Can Labels Alone Audit and Edit in Frozen Representations?

Use Python 3.10 and install the dependencies with `python -m pip install -r requirements.txt`. Use a CUDA-enabled PyTorch installation for GPU extraction.

## Frozen features

Place torchvision CelebA in `data/celeba`, Waterbirds images and metadata.csv in `data/waterbirds`, and the four PACS domain folders and splits/ in `data/pacs`. For PACS/ResNet-18, use the train and crossval lists for fitting and evaluation. Supply the four `*_test_kfold.txt` image lists to match the frozen encoder batch order (batch size 128, evaluation mode). Only crossval rows are saved for evaluation. With train and crossval lists alone, extraction batches the crossval images directly. Batch order can affect predictions near ties. The text scripts use Google Civil Comments.

```sh
python resnet_features.py data --output data
python clip_features.py data
python openclip_features.py --waterbirds_root data/waterbirds --batch_size 16
python sentence_features.py --model_name sentence-transformers/all-mpnet-base-v2 --backbone_tag all_mpnet_base_v2
python sentence_features.py --model_name BAAI/bge-large-en-v1.5 --backbone_tag bge_large_en_v1_5
python decoder_features.py --model_name Qwen/Qwen2.5-1.5B --backbone_tag qwen2_5_1_5b_last --pooling last
```

Each encoder writes `data/feature_cache/{dataset}_{train|test}_{backbone}_pt1.npz` containing features X, task labels y and environment labels e. With existing features, start below.

CelebA and Waterbirds use train for ResNet-18 and train plus validation for CLIP ViT-B/32. The source splits retain identical content across splits. Among CelebA test images, 11 match training files byte for byte (13 with validation included). In the sampled CivilComments cohorts, 28 test texts also occur in training.

## Experiments

Reference CPU settings for the cached-feature runs on Windows are 24 OpenBLAS threads and 32 OpenMP threads. Set `OPENBLAS_NUM_THREADS=24` and `OMP_NUM_THREADS=32` before launching Python. The runner uses one thread for PACS/ResNet-18. PCA after whitening and auditor scores can be sensitive to the numerical library and thread count.

```sh
python run.py --data data --out results
```

Use `--dataset`, `--backbone` or `--experiment` to select a subset.

```sh
python run.py --dataset pacs --backbone resnet18 --experiment main
python run.py --dataset civilcomments --experiment paired
python run.py --experiment synthetic
```

| Experiment | Paper |
| --- | --- |
| main | Tables 1–4 and Figure 2 |
| paired | Tables 5–6, paired estimates and percentile intervals |
| sensitivity | Table 6, rank, shrinkage and probe families |
| diagnostics | Tables 7–11 and Figures 3–4 |
| spectra | Figure 5 |
| synthetic | Figure 6 |

For Tables 1–4, use `main_seeds.csv` with `--experiment main` or `summary_seeds.csv` with the default run. CelebA, Waterbirds, and PACS/CLIP use per-seed values recorded to four decimal places. Compute the mean and sample standard deviation across the ten seeds, round each summary to four decimal places, then round to three for display. For PACS/ResNet-18, round the full-precision summaries directly to three decimal places. The CSV files retain full precision.

For Table 5, use `seed_mean` (the mean across fitting seeds) for Qwen and `bootstrap_mean` (the mean across bootstrap draws) for the other three encoders. Use `lower` and `upper` for the 95% interval endpoints in all four rows.

## License

MIT (code). Datasets and pretrained backbones retain their own licenses.

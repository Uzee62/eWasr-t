# eWaSR - an embedded-compute-ready maritime obstacle detection network

**[Luxonis](https://luxonis.com), [ViCOS](https://www.vicos.si/)**
 

Matija Teršek, Lojze Žust, Matej Kristan

[[`paper`](https://www.mdpi.com/1424-8220/23/12/5386)] [[`BibTeX`](#citation)] [[`weights`](#pretrained-models)]

The official PyTorch implementation of the **e**mbedded-compute **WaSR (eWaSR)** network [[1](#ref-ewasr)]. Repository contains scripts for training and running the network and weights pretrained on the MaSTr1325 [[2](#ref-mastr)] dataset. 

<p align="center">
    <img src="figures/examples.png" alt="eWaSR example" width="960px">
</p>

## About eWaSR

**eWaSR** is an embedded-compute-ready variant of WaSR [[3](#ref-wasr)], that follows the most recent advancements of transformer-based lightweight networks. Compared to WaSR, iit is able to reduce the inference time by more than 10x at insignificant loss in detection accuracy.

<p align="center">
    <img src="figures/ewasr.png" alt="eWaSR Architecture" width="960px">
</p>

## Setup

**Requirements**: Python >= 3.6, PyTorch, PyTorch Lightning (for training)

Install the dependencies provided in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Pretrained models

Currently available pretrained model weights. All models are trained on the MaSTr1325 [[2](#ref-mastr)] dataset.

| model              | backbone   | IMU | url                                                                                       |
|--------------------|------------|-----|-------------------------------------------------------------------------------------------|
| ewasr_resnet18_imu     | ResNet-18  | ✓ | [weights](https://github.com/tersekmatija/eWaSR/releases/tag/0.1.0) |
| ewasr_resnet18     | ResNet-18  |  | [weights](https://github.com/tersekmatija/eWaSR/releases/tag/0.1.0) |

## Export

You can export the pre-trained model to ONNX and blob compatible with OAK-D device.

```
python3 export.py \
--architecture ewasr_resnet18_imu \
--weights-file pretrained/ewasr_resnet18_imu.pth \
--output_dir output
```

Use `--onnx_only` to export only the ONNX file.

## Model training

1. Download and prepare the [MaSTr1325 dataset](https://box.vicos.si/borja/viamaro/index.html#mastr1325) (images and GT masks). If you plan to use the IMU-enabled model also download the IMU masks.
2. Edit the dataset configuration (`configs/mastr1325_train.yaml`, `configs/mastr1325_val.yaml`) files so that they correctly point to the dataset directories.
3. Use the `train.py` to train the network.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 # GPUs to use
python train.py \
--train_config configs/mastr1325_train.yaml \
--val_config configs/mastr1325_val.yaml \
--model_name my_ewasr \
--validation \
--batch_size 4 \
--epochs 50
```

### Model architectures

By default the ResNet-18, IMU-enabled version of the eWaSR is used in training. To select a different model architecture use the `--model` argument. Repository also supports training the models from the official WaSR implementation. Currently implemented model architectures:

| model              | backbone   | IMU |
|--------------------|------------|-----|
| ewasr_resnet18_imu | ResNet-18  | ✓   |
| ewasr_resnet18     | ResNet-18  |     |
| wasr_resnet101_imu | ResNet-101 | ✓   |
| wasr_resnet101     | ResNet-101 |     |
| wasr_resnet50_imu  | ResNet-50  | ✓   |
| wasr_resnet50      | ResNet-50  |     |
| deeplab            | ResNet-101 |     |

### Logging and model weights

A log dir with the specified model name will be created inside the `output` directory. Model checkpoints and training logs will be stored here. At the end of the training the model weights are also exported to a `weights.pth` file inside this directory.

Logged metrics (loss, validation accuracy, validation IoU) can be inspected using tensorboard.

```bash
tensorboard --logdir output/logs/model_name
```

## Temporal ResNet-18 with a WaSR-T-style decoder

The temporal model adds a Temporal Context Module (TCM) to the ResNet-18
backbone. This repository provides two temporal variants:

| `--arch` | Decoder | Description |
|---|---|---|
| `ewasr_t` | eWaSR decoder | ResNet-18 + TCM + the existing eWaSR decoder (default). |
| `wasrt_r18` | WaSR-T-style decoder | ResNet-18 + TCM + an ARM/FFM/ASPP decoder adapted to ResNet-18 feature sizes. |

`wasrt_r18` is a separate model option; it does not replace the eWaSR decoder
for the other architectures. The original WaSR-T uses a wider, dilated
ResNet-101. This implementation adapts the decoder widths and upsamples the
deep ResNet-18 feature before fusing it with the `skip2` feature. The eWaSR
checkpoint initializes the ResNet backbone only; the WaSR-T-style decoder and
TCM are initialized for this training run.

The TCM aggregates the current deep feature with recent frame features.
`--hist_len 5` uses five historical frames plus the current frame. Use
`--tcm_mode concat` for WaSR-T-style concatenation. `residual` is an alternative
mode in this repository, not the original WaSR-T aggregation.

Temporal context gives the model evidence from neighboring frames, which may
make predictions more stable and reduce frame-to-frame flicker. This is an
intended benefit, not a guarantee; compare validation metrics and predictions
with the eWaSR-decoder variant.

### Step-by-step training

1. **Prepare the temporal dataset.** In addition to images, masks, and an image
   list, provide an `image_hist_dir` containing the ordered context images for
   each training frame. The temporal dataset looks for files named
   `<frame_name>_0.jpg`, `<frame_name>_1.jpg`, and so on. Configure both training
   and validation YAML files with the required paths and `image_hist_len`.
   Keep `image_hist_len` equal to `--hist_len`. For example:

   ```yaml
   image_dir: /path/to/images
   mask_dir: /path/to/masks
   image_hist_dir: /path/to/images_hist
   image_hist_len: 5
   image_list: train_images.txt
   ```

   The provided temporal examples are
   [`configs/mastr1325_train_t.yaml`](configs/mastr1325_train_t.yaml) and
   [`configs/mastr1325_val_t.yaml`](configs/mastr1325_val_t.yaml); edit their
   paths for your environment.

2. **Install dependencies** as described in [Setup](#setup), and make sure
   PyTorch Lightning is available in the active Python environment.

3. **Download/check the initialization weights.** The official
   `ewasr_resnet18.pth` release asset can initialize the ResNet backbone:

   ```bash
   mkdir -p pretrained
   wget -O pretrained/ewasr_resnet18.pth \
     https://github.com/tersekmatija/eWaSR/releases/download/0.1.0/ewasr_resnet18.pth
   ```

   The official asset is 241,331,095 bytes. If a download or copy is interrupted,
   replace it before training. Only the matching backbone tensors are loaded
   into `wasrt_r18`; the eWaSR decoder weights are not used.

4. **Start training.** Update the config paths below to your train/validation
   YAML files. In Colab, mount Google Drive and set `OUT` in a notebook cell
   before running the training cell:

   ```python
   %env OUT=/content/drive/MyDrive/ewasr_t_out
   !python train_t.py \
     --train_config configs/mastr1325_train_t.yaml \
     --val_config configs/mastr1325_val_t.yaml \
     --arch wasrt_r18 \
     --tcm_mode concat \
     --model_name abl_wasrt \
     --output_dir "$OUT" \
     --batch_size 4 \
     --epochs 50 \
     --workers 2 \
     --hist_len 5 \
     --backbone_grad_steps 2 \
     --init_weights pretrained/ewasr_resnet18.pth
   ```

   The provided YAML examples contain machine-specific paths, so edit them for
   Colab before running. Use a GPU runtime for practical training speed and
   check the startup logs to confirm a GPU is available; CPU training can be
   substantially slower.

5. **Find the results.** Lightning logs and checkpoints are written below
   `$OUT/logs/abl_wasrt/`. At the end of training, `ModelExporter` writes
   `weights.pth` in the run's version directory. Validation IoU and loss are
   logged during training and can be viewed with TensorBoard:

   ```bash
   tensorboard --logdir "$OUT/logs/abl_wasrt"
   ```

### Run the trained temporal model on frames

The current [`predict_video.py`](predict_video.py) accepts a folder of ordered
JPG frames (not an MP4 file). It carries TCM state sequentially through the
frames and writes overlaid PNGs:

```bash
python predict_video.py \
  --image_dir path/to/ordered_jpg_frames \
  --weights "$OUT/logs/abl_wasrt/version_0/weights.pth" \
  --output_dir output/wasrt_predictions \
  --arch wasrt_r18 \
  --mode concat \
  --hist_len 5 \
  --max_frames 1000
```

Use the same architecture, TCM mode, and history length as training. Replace
`version_0` with the run's actual Lightning version directory if needed. To
test an MP4 with this `wasrt_r18` model, first extract its frames to an ordered
JPG folder; the separate `predict_video1.py` MP4 helper currently constructs
the `ewasr_t` architecture, not `wasrt_r18`.

For a fuller description of the decoder wiring and temporal module, see
[`WASRT_RESNET18_INTEGRATION.md`](WASRT_RESNET18_INTEGRATION.md).

## Model inference

To run model inference using pretrained weights use the `predict.py` script. A sample dataset config file (`configs/examples.yaml`) is provided to run examples from the `examples` directory.

```bash
# export CUDA_VISIBLE_DEVICES=-1 # CPU only
export CUDA_VISIBLE_DEVICES=0 # GPU to use
python predict.py \
--dataset mastr \
--dataset_config configs/examples.yaml \
--model ewasr_resnet18 \
--weights path/to/model/weights.pth \
--output_dir output/predictions
```

Predictions will be stored as color-coded masks to the specified output directory.

For direct MP4 inference with the existing eWaSR-T model, use `predict_video1.py`:

```bash
CUDA_VISIBLE_DEVICES=-1 python predict_video1.py \
  --video path/to/input.mp4 \
  --weights pretrained/ewasr_resnet18.pth \
  --output output/annotated.mp4 \
  --size 512 384 \
  --show-blobs \
  --max_frames 90
```

This video helper uses the `ewasr_t` architecture. It does not load the
`wasrt_r18` decoder; use the ordered-frame workflow above for that model.
`--size WIDTH HEIGHT` sets the inference resolution while preserving the source
video dimensions in the output. `--show-blobs` outlines connected obstacle
regions. Omit `--max_frames` to process the entire video. The output contains
overlaid frames but no audio. Remove the `CUDA_VISIBLE_DEVICES=-1` prefix to use
an available GPU.


## Citation

If you use eWaSR code or pretrained weights in your work, please cite our paper:

```bib
@article{tersek2023ewasr,
  author = {Ter\v{s}ek, Matija and \v{Z}ust, Lojze and Kristan, Matej},
  title = {eWaSR -- An Embedded-Compute-Ready Maritime Obstacle Detection Network},
  journal = {Sensors},
  year = {2023},
  volume = {23},
  number = {12},
  pages = {5386},
  doi = {10.3390/s23125386},
}
```

## References

<a name="ref-ewasr"></a>[1] Teršek, M., Žust, L., Kristan, M. (2023). eWaSR -- an embedded-compute-ready maritime obstacle detection network

<a name="ref-mastr"></a>[2] Bovcon, B., Muhovič, J., Perš, J., & Kristan, M. (2019). The MaSTr1325 dataset for training deep USV obstacle detection models. 2019 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)

<a name="ref-wasr"></a>[3] Bovcon, B., & Kristan, M. (2021). WaSR--A Water Segmentation and Refinement Maritime Obstacle Detection Network. IEEE Transactions on Cybernetics

## Code

Code based on the following amazing repositories:
* [WaSR](https://github.com/lojzezust/WaSR)
* [TopFormer](https://github.com/hustvl/TopFormer)
* [PoolFormer](https://github.com/sail-sg/poolformer)

All repositories included are Apache-2.0 licensed. Please refer to each repository for the individual licenses.

## License and usage

The code in this repository and the pretrained eWaSR model weights provided here are licensed under the [Apache License 2.0](LICENSE).

You may use, modify, and redistribute the code and weights, including in commercial applications and proprietary products, subject to the license terms. No separate permission from the authors is required for uses permitted by the license.

When redistributing the code or weights, include a copy of the license, preserve applicable notices, and indicate changes to modified files, as required by Apache-2.0.

Third-party dependencies and datasets remain subject to their respective licenses.

If you use eWaSR in research, an application, or a product, please cite our paper using the entry in the [Citation](#citation) section.

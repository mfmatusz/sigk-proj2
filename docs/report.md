# Project Report: Exposure Synthesis for HDR Reconstruction

Engineering notes and evaluation results of the exposure synthesizer. Usage instructions are in the [README](../README.md).

## 1. Goal

Generate two additional exposures (−2.7 EV and +2.7 EV) from a single LDR image (0 EV) with a neural network, then merge the three images into an HDR image with the Debevec algorithm (OpenCV).

## 2. Dataset handling (HDR-Eye)

- For each scene in `Bracketed_images` the loader has to pick a triplet: the reference image (0 EV), one underexposed and one overexposed frame.
- Of about 33 scene sets, 17 had no EXIF `ExposureTime` (tag 33434) or contained pre-cropped files, so they cannot be used. This leaves **16 scenes for training** and **3 scenes for testing (C40, C41, C43)**. Scenes C42 and C44–C46 were dropped from evaluation for the same reason.
- To be independent of file names, `HDRDataset` reads exposure times from EXIF, sorts the frames by exposure time, takes the middle one as the 0 EV reference, and selects the frames closest to ±2.7 EV using `EV_diff = log2(target_exp / base_exp)`.
- Images are pre-scaled so that the longer side is at most 1024 px (`preprocess_dataset.py` was used locally; OpenCV's `imwrite` drops EXIF data, so PIL is used to keep it).
- Training uses random crops (e.g. 128 or 256 px), random flips and 90° rotations; evaluation is deterministic and runs on full images with tiled inference (`infer_tiled`, 256 px tiles with 32 px overlap) to avoid out-of-memory errors.

## 3. Model

- U-Net (5 levels, 64 → 1024 channels, batch normalisation, transposed-convolution upsampling, padding before skip connections so arbitrary image sizes work), about 30 M parameters.
- One network with a **6-channel output**: channels 0–2 are the −2.7 EV image, channels 3–5 the +2.7 EV image; sigmoid keeps outputs in [0, 1].
- Loss: L1 (default) or MSE in `train.py`; `losses/losses.py` also contains a combined L1 + LPIPS loss.

## 4. Evaluation pipeline

`evaluate.py` splits the 6-channel output into two images, reads the exposure times from the EXIF data of the originals, merges the three frames with `cv2.createMergeDebevec()`, and reports:

- PSNR and LPIPS of the generated exposures against the real bracketed frames,
- dynamic range in EV (`log2(L_max / L_min)` of the luminance) of the reconstructed HDR versus the reference HDR from the dataset,
- montages of input, target and prediction (`results/images/`), and CSV tables (`results/tables/`, not tracked in git).

## 5. Results

Test scenes C40, C41, C43.

| Generated exposure | PSNR (dB) | LPIPS |
|---|---|---|
| Underexposed (−2.7 EV) | 15.78 | 0.555 |
| Overexposed (+2.7 EV) | 18.60 | 0.573 |

| Scene | Dynamic range, reference HDR (EV) | Dynamic range, reconstructed HDR (EV) |
|---|---|---|
| C40 | 18.74 | 3.89 |
| C41 | 19.67 | 4.27 |
| C43 | 24.89 | 3.87 |

The reconstructed HDR images have a dynamic range of about 4 EV, whereas the reference HDR images have about 19–25 EV. The generated exposures are not accurate enough to recover the missing dynamic range.

## 6. Observations and limitations

- **Very small dataset.** 16 training scenes were the main limitation. The model overfitted within roughly the first 100 epochs: the validation loss diverged from the training loss, and validation PSNR stayed around 15–18 dB.
- **Mitigations explored:** lower learning rate (1e-5), weight decay (1e-5), smaller crops (128 px) combined with larger batches, and saving the best checkpoint by validation PSNR.
- **Model capacity.** The U-Net is large compared with the data. A lighter variant (32 → 512 channels) with `Dropout2D` (0.2–0.3) was identified as a next step but was **not implemented or evaluated**.
- The generated frames show colour casts and artefacts around high-contrast edges (see `results/images/`), which lowers the dynamic range recovered by the Debevec merge.
- Only three test scenes were available, so the numbers above are indicative and not statistically meaningful.

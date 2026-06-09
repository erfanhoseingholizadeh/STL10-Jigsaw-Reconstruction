# STL-10 Jigsaw Puzzle Reconstruction

A convolutional encoder-decoder with attention-based permutation to reconstruct 96×96 images from 9 scrambled 28×28 patches.

## Key Results
- **Validation MAE:** 0.0419 (target: ≤ 0.06) ✓
- **Improvement:** 77% over baseline (0.1826 → 0.0419)
- **Model size:** 2,243,507 trainable parameters (< 6M limit)

## Architecture: Jigsaw U-Net

1. **Shared convolutional encoder** — processes 9 patches (28×28 each) with weight sharing
2. **Self-attention permutation stage** — learns where each patch belongs (soft 9×9 assignment)
3. **Soft assembly** — reorders patches and inpaints eroded borders
4. **Convolutional U-Net decoder** — reconstructs the full 96×96 image with skip connections

## Training
- **Optimizer:** Adam (initial lr = 1e-3)
- **Loss:** MAE (image) + SparseCategoricalCrossentropy (permutation supervision)
- **Epochs:** 20 with ReduceLROnPlateau and EarlyStopping
- **Batch size:** 64
- **Dataset:** STL-10 unlabeled (80k train / 10k val / 10k test)

## Usage

**To train from scratch:**
```python
DO_TRAIN = True
# Runtime → Run all (takes ~3.5 hours on T4 GPU)
```

**To evaluate with pre-trained weights:**
```python
DO_TRAIN = False
# Runtime → Run all (downloads weights, runs evaluation)
```

## Files
- `stl10_jigsaw_solution.ipynb` — Complete solution (Keras, runs on Google Colab)

## References
- STL-10 dataset: http://ai.stanford.edu/~acoates/stl10/

# Automatic Image Colorization

> **An end-to-end hybrid deep learning pipeline for grayscale-to-color image translation using a ResNet34-backed Attention U-Net, PatchGAN Discriminator, and VGG16 Perceptual Loss in CIE LAB space.**

---

## Abstract

Automatic image colorization is an inherently ill-posed inverse problem: a single grayscale luminance signal can correspond to many plausible color realizations. Rather than treating colorization as a simple pixel-wise regression task—which often produces desaturated, brownish averages—this project implements a **hybrid conditional GAN pipeline** operating in the **CIE LAB** color space. By conditioning on the luminance channel (**L**) and predicting only the chrominance channels (**A**, **B**), the network preserves structural detail while focusing capacity on semantic color synthesis.

The core contribution of this repository is the **complete, modular training and inference pipeline**—combining transfer-learned feature extraction (ResNet34), spatial attention gating on U-Net skip connections, local texture realism via a PatchGAN discriminator, and semantic consistency via VGG16 perceptual loss—rather than a heavily tuned production checkpoint. Due to hardware constraints (low-power CPU-bound training), the included training run is intentionally limited in scale; however, the pipeline demonstrates visible progressive improvement across epochs and is designed to scale directly to larger datasets and GPU compute for substantially sharper, more vivid results.

---

## System Architecture

### 1. Color Space Representation (`CIE LAB`)
- **Input (`L` channel)**: 1-channel grayscale luminance normalized to `[0, 1]` in `ColorizationDataset`.
- **Output (`AB` channels)**: 2-channel chrominance (`a`: green–red, `b`: blue–yellow) predicted by the generator with `Tanh` activation (`[-1, 1]`).
- **Reconstruction**: Predicted `AB` channels are concatenated with the input `L` channel (`torch.cat([L, AB], dim=1)`) and converted back to RGB for visualization, evaluation, and export.

### 2. End-to-End Pipeline Diagram

```text
Grayscale Image (L) [1×256×256]
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                HybridUNetGenerator (G)                    │
│                                                           │
│  ResNet34 Encoder (Pretrained)                            │
│   e0 (64) ─▶ e1 (64) ─▶ e2 (128) ─▶ e3 (256) ─▶ e4 (512)  │
│                │          │           │            │      │
│                ▼          ▼           ▼            ▼      │
│             [Att2]     [Att3]      [Att4]         up4     │
│                │          │           │            │      │
│                ▼          ▼           ▼            ▼      │
│               up1 ◀───── up2 ◀────── up3 ◀─────────┘      │
│                │                                          │
│                ▼                                          │
│         ConvTranspose2d + Tanh ──▶ Fake AB [2×256×256]    │
└───────────────────────────────────────────────────────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
Concat [L, Fake AB]             Concat [L, Real AB]
        │                              │
        ├──────────────┬───────────────┤
        ▼              ▼               ▼
┌──────────────┐ ┌───────────────────────────┐
│ PatchGAN (D) │ │   VGGPerceptualLoss       │
│ Real vs Fake │ │ (VGG16 conv1_2..conv4_3)  │
└──────────────┘ └───────────────────────────┘
```

### 3. Generator: `HybridUNetGenerator` (`unet_gan.py`)
- **Pretrained ResNet34 Encoder**:
  - `layer0` adapts ResNet34's stem to accept a 1-channel `L` input (`Conv2d(1, 64, k=7, s=2, p=3)` + BatchNorm + ReLU + MaxPool).
  - `layer1` (64 ch), `layer2` (128 ch), `layer3` (256 ch), and `layer4` (512 ch) extract multi-scale semantic representations.
- **Attention-Gated U-Net Decoder**:
  - Upsampling blocks (`ConvTranspose2d` with `kernel_size=2, stride=2`, `BatchNorm2d`, `ReLU`) progressively restore spatial resolution (`512 → 256 → 128 → 64`).
  - **Attention Gates (`AttentionBlock`)** filter encoder skip connections (`e3`, `e2`, `e1`) using gating signals from the decoder (`d4`, `d3`, `d2`) via `1×1` convolutions and a `Sigmoid` spatial attention mask, suppressing irrelevant background activations before concatenation.
  - Final `ConvTranspose2d(64, 2, k=2, s=2)` + `Tanh()` outputs the 2-channel `AB` chrominance map.

### 4. Discriminator: `PatchDiscriminator` (`unet_gan.py`)
- Takes 3-channel LAB images (`L + AB`) and outputs a spatial grid of patch-level real/fake logits rather than a single global scalar.
- Architecture: 4 convolutional layers (`3 → 64 → 128 → 256 → 1`) with `4×4` kernels, `LeakyReLU(0.2)`, and `BatchNorm2d` (on intermediate layers), encouraging crisp local color boundaries.

### 5. Composite Loss Function (`unet_gan.py`)
The generator is optimized against three complementary objectives:

$$\mathcal{L}_G = \mathcal{L}_{\text{adv}} + 100 \cdot \mathcal{L}_{L1} + 10 \cdot \mathcal{L}_{\text{perceptual}}$$

- **Adversarial Loss ($\mathcal{L}_{\text{adv}}$)**: `BCEWithLogitsLoss` against `PatchDiscriminator` predictions to encourage realistic, vibrant color distributions.
- **Pixel-wise Reconstruction Loss ($\mathcal{L}_{L1}$)**: `L1Loss` between predicted and ground-truth `AB` channels (weighted by `100`) to anchor global color accuracy.
- **Perceptual Loss ($\mathcal{L}_{\text{perceptual}}$)**: `VGGPerceptualLoss` computes `L1Loss` across frozen pretrained **VGG16** feature slices (`conv1_2`, `conv2_2`, `conv3_3`, `conv4_3`, inputs interpolated to `224×224`, weighted by `10`) to enforce structural and semantic consistency.

The discriminator minimizes the averaged binary cross-entropy over real and fake LAB pairs:

$$\mathcal{L}_D = \frac{1}{2}\left(\text{BCE}(D(x_{\text{real}}), 1) + \text{BCE}(D(x_{\text{fake}}), 0)\right)$$

---

## Project Structure

```text
Automatic_Image_Colourization/
├── dataloader/
│   ├── __init__.py
│   ├── colorization_dataset.py   # ColorizationDataset: loads images, converts RGB -> LAB
│   └── dataloaders.py            # get_dataloader() helper wrapping DataLoader
├── app.py                        # Streamlit web app for single/batch image colorization
├── inference.py                  # Standalone batch/single-image inference script
├── train.py                      # Training entry point (80/20 split, Adam, 30 epochs)
├── unet_gan.py                   # Generator, AttentionBlock, PatchDiscriminator, VGGPerceptualLoss, training loop
├── utils.py                      # LAB-to-RGB conversion, sample grid visualization, loss plotting
└── README.md
```

---

## How to Run

### 1. Installation

- **Python 3.8+**

```bash
git clone https://github.com/Akash-2615/Automatic_Image_Colourization.git
cd Automatic_Image_Colourization

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install torch torchvision opencv-python numpy matplotlib scikit-learn scikit-image Pillow streamlit tqdm
```

### 2. Training

1. Place your RGB training images (`.jpg`, `.jpeg`, `.png`) inside a `Dataset/` directory in the project root.
2. Run the training script:

```bash
python train.py
```

### 3. Inference

Both inference modes expect a trained checkpoint at `saved_models_and_samples/best_generator.pth`.

#### Streamlit Web App (`app.py`)

```bash
streamlit run app.py
```

- Upload one or multiple `.jpg`, `.jpeg`, or `.png` images
- View side-by-side **Grayscale** vs. **Colorized** previews
- Download individual colorized PNGs or all results as a `.zip` archive

#### Standalone Script (`inference.py`)

Update `input_path` at the bottom of `inference.py` to point to a single image or a folder of images, then run:

```bash
python inference.py
```

Or call `process_input` directly from Python:

```python
from inference import process_input

process_input("path/to/image_or_folder", output_dir="results")
```

Colorized outputs are saved to `results/` with a `colorized_` filename prefix.

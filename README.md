# ImconfuseNet

Code for Implicit Continuous Full-spectrum Response Network for Visible to Infrared Image Translation

## Project Structure

```text
.
├── train.py                         # training entry
├── test.py                          # testing/inference entry
├── P_N_V2.mat                       # RGB spectral response file
├── SRF_thermal.mat                  # thermal spectral response file
├── VEDAI/                           # dataset root
│   ├── trainA/                      # RGB training images
│   ├── trainB/                      # infrared training images
│   ├── testA/                       # RGB test images
│   ├── testB/                       # infrared test images
│   ├── valA/
│   └── valB/
├── data/                            # dataset loaders and transforms
├── models/                          # model and network definitions
├── options/                         # command-line options
└── util/                            # visualization, HTML, image pool utilities
```

## Environment

This repository does not currently include a dependency lock file. Install the packages used by the code:

```bash
pip install torch torchvision numpy scipy pillow opencv-python dominate requests beautifulsoup4 tensorboardX
```

Use a CUDA-enabled PyTorch build for GPU training. To run on CPU, pass:

```bash
--gpu_ids -1
```

## Data Layout

The default dataset mode is `unaligned`. Put images under:

```text
VEDAI/
├── trainA/   # RGB images
├── trainB/   # infrared/grayscale images
├── testA/
├── testB/
├── valA/
└── valB/
```

For full training, replace any sample images with the complete dataset.

## Required Resource Files

The current model loads these files from the project root:

```text
P_N_V2.mat
SRF_thermal.mat
```

`P_N_V2.mat` is used for RGB spectral response projection. `SRF_thermal.mat` is used for thermal spectral response projection.

## Training

Run training from the project root:

```bash
python -u train.py \
  --dataroot VEDAI \
  --name cycle_gan_hsi_INR \
  --sr_H 128 \
  --sr_W 128 \
  --image_size 128 \
  --model cycle_gan_hsi_INR_cycle \
  --serial_batches \
  --no_flip \
  --preprocess resize
```

Checkpoints and option logs are saved under:

```text
checkpoints/cycle_gan_hsi_INR/
```

Useful training options:

```text
--dataroot          dataset root; must contain trainA/trainB for training
--name              experiment name and checkpoint folder
--model             model name; current custom model is cycle_gan_hsi_INR_cycle
--sr_H, --sr_W      INR query/output height and width
--image_size        square input resize size and LIIF coordinate scale
--input_nc          number of RGB input channels, default 3
--output_nc         number of infrared output channels, default 1
--batch_size        batch size, default 8
--lr_G              generator learning rate
--lr_D              discriminator learning rate
--n_epochs          epochs before learning-rate decay
--n_epochs_decay    epochs used to linearly decay learning rate
--serial_batches    read A/B images in deterministic order
--no_flip           disable random horizontal flip augmentation
--gpu_ids           GPU ids, or -1 for CPU
```

## Testing

After training, run inference from the project root:

```bash
python -u test.py \
  --dataroot VEDAI \
  --name cycle_gan_hsi_INR \
  --sr_H 128 \
  --sr_W 128 \
  --image_size 128 \
  --model cycle_gan_hsi_INR_cycle \
  --epoch 200 \
  --serial_batches \
  --no_flip \
  --preprocess resize
```

The test script loads checkpoints from:

```text
checkpoints/cycle_gan_hsi_INR/
```

Results are written under:

```text
results/cycle_gan_hsi_INR/
```

Use `--epoch latest` to load `latest_net_*.pth`, or pass a specific epoch number such as `--epoch 100`.

## Current Model

The current custom model is defined in:

```text
models/cycle_gan_hsi_INR_cycle_model.py
```

It uses:

- `G_A`: RGB image to 25-band HSI INR.
- `G_B`: infrared image to 25-band HSI INR.
- fixed spectral response projection from HSI to RGB and infrared.
- `D_A1`: RGB discriminator.
- `D_A2`: infrared discriminator.
- L1, GAN, cycle, identity, and HSI smoothness losses.

## Acknowledgements and Citation

This project is built on and modified from CycleGAN and the PyTorch implementation `pytorch-CycleGAN-and-pix2pix`. We sincerely thank the original authors for their excellent work and open-source codebase.

Original CycleGAN paper:

```bibtex
@inproceedings{CycleGAN2017,
  title={Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks},
  author={Zhu, Jun-Yan and Park, Taesung and Isola, Phillip and Efros, Alexei A.},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision},
  year={2017}
}
```

Original PyTorch implementation:

```text
https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
```


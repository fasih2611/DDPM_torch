# DDPM PyTorch Implementation

This is a PyTorch implementation of the DDPM paper with some simplifications:
- The BPD (bits per dimension) evaluation does not use a binned Gaussian.
- The FID score uses a simple classifier.
- The UNet architecture does not use attention.

CUDA SIFT - GPU-ACCELERATED IMAGE REGISTRATION
===============================================

WHAT IT DOES
------------
Feature detection: ORB (CPU, 10000 keypoints, cross-check matching)
Homography:        RANSAC on rescaled keypoints (CPU, OpenCV)
Warp:              Inverse perspective warp via PyTorch grid_sample (CUDA GPU)
Canvas:            Auto-expands output canvas to prevent cropping of warped image


REQUIREMENTS
------------
- NVIDIA CUDA-capable GPU (required - all warp ops are hardcoded to .cuda())
- CUDA 12.1 toolkit (adjust pytorch-cuda version in environment.yml if needed)


SETUP
-----
conda env create -f environment.yml
conda activate cuda_sift


RUN
---
Edit the filenames at the bottom of cuda_sift.py:
    INPUT_IMG = "A (2).jpg"    # image to warp
    REF_IMG   = "A (1).JPG"   # reference / anchor

Then:
    python cuda_sift.py

Output saved as: final_full_canvas.jpg


KEY PARAMETERS (inside register_images_final_complete)
------------------------------------------------------
scale=0.5    downsample factor for ORB detection (0.5 = 50% res, faster)
             increase toward 1.0 for more keypoints / better accuracy
nfeatures    ORB keypoint limit (default 10000)


NOTES
-----
- The function warps INPUT onto the coordinate space of REF (not a full mosaic)
- If your CUDA version differs from 12.1, edit pytorch-cuda=X.X in environment.yml
  and re-create the env. Check your version with: nvidia-smi
- No CUDA GPU? Replace all .cuda() calls with .to(device) and set
  device = torch.device("cpu") at the top of the function

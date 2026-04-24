import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def register_images_final_complete(input_path, target_path, scale=0.5):
    """
    input_path: A2.jpg (Image to be warped)
    target_path: A1.jpg (Reference anchor)
    scale: 0.5 (Downsamples for feature detection to ensure speed)
    """
    # 1. Load Images
    img_in = cv2.imread(input_path)
    img_tar = cv2.imread(target_path)
    if img_in is None or img_tar is None:
        raise FileNotFoundError("Check filenames in sidebar (A1.jpg and A2.jpg)")

    h_in, w_in = img_in.shape[:2]
    h_tar, w_tar = img_tar.shape[:2]

    # 2. Downsample for ORB detection (Fast & Carpet-friendly)
    img_in_small = cv2.resize(img_in, (0,0), fx=scale, fy=scale)
    img_tar_small = cv2.resize(img_tar, (0,0), fx=scale, fy=scale)

    # 3. Feature Detection (ORB is robust for repetitive patterns)
    orb = cv2.ORB_create(nfeatures=10000)
    kp1, desc1 = orb.detectAndCompute(img_in_small, None)
    kp2, desc2 = orb.detectAndCompute(img_tar_small, None)

    # 4. Cross-Check Matching (Ensures high-quality alignment)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc1, desc2)
    matches = sorted(matches, key=lambda x: x.distance)

    # 5. Extract and Rescale Points back to Original Resolution
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2) / scale
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2) / scale

    # RANSAC Filter
    M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

    # 6. Calculate New Canvas Dimensions (Prevents Cropping)
    corners = np.float32([[0, 0], [0, h_in], [w_in, h_in], [w_in, 0]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, M)
    target_corners = np.float32([[0, 0], [0, h_tar], [w_tar, h_tar], [w_tar, 0]]).reshape(-1, 1, 2)

    # Combine and find bounding box
    all_pts = np.concatenate((warped_corners, target_corners), axis=0).reshape(-1, 2)
    [x_min, y_min] = np.int32(all_pts.min(axis=0) - 0.5)
    [x_max, y_max] = np.int32(all_pts.max(axis=0) + 0.5)

    # Shift transform to keep everything in positive coordinates
    translation_dist = [-x_min, -y_min]
    H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])
    M_final = H_translation @ M

    new_w, new_h = (x_max - x_min), (y_max - y_min)

    # 7. High-Speed GPU Warp (PyTorch)
    t_in = torch.from_numpy(cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().divide(255).unsqueeze(0).cuda()

    # Create the expanded coordinate grid
    y, x = torch.meshgrid(torch.linspace(0, new_h - 1, new_h), torch.linspace(0, new_w - 1, new_w), indexing='ij')
    grid = torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(-1, 3).cuda()

    # Inverse mapping for the warp
    M_inv = torch.from_numpy(np.linalg.inv(M_final)).cuda().float()
    warped_coords = grid @ M_inv.T

    # Normalize to [-1, 1] relative to the INPUT image dimensions
    warped_x = (warped_coords[:, 0] / (warped_coords[:, 2] + 1e-10) / (w_in - 1)) * 2 - 1
    warped_y = (warped_coords[:, 1] / (warped_coords[:, 2] + 1e-10) / (h_in - 1)) * 2 - 1

    final_grid = torch.stack([warped_x, warped_y], dim=-1).reshape(1, new_h, new_w, 2)

    # Bilinear sampling on GPU
    output = F.grid_sample(t_in, final_grid, mode='bilinear', padding_mode='zeros', align_corners=True)

    return output.squeeze(0).permute(1, 2, 0).cpu().numpy()

# --- EXECUTION ---

# Update names to your sidebar files
INPUT_IMG = "A (2).jpg"
REF_IMG = "A (1).JPG"

try:
    print(f"Running full-canvas registration for {INPUT_IMG}...")
    final_result = register_images_final_complete(INPUT_IMG, REF_IMG)

    # Visualization
    plt.figure(figsize=(20, 15))
    plt.imshow(final_result)
    plt.title("Registration Result: Entire Scene Captured")
    plt.axis('off')
    plt.show()

    # Save the full-res output
    out_bgr = (final_result * 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_bgr, cv2.COLOR_RGB2BGR)
    cv2.imwrite("final_full_canvas.jpg", out_bgr)
    print("Success! Result saved as 'final_full_canvas.jpg'")

except Exception as e:
    print(f"Failed: {e}")
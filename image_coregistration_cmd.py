# image co-registration
# MSEN 8813 - assignment
#
# spent a lot of time on this. started with just SIFT which worked ok,
# then added ORB because SIFT was too slow when i was testing a lot.
# also tried template matching at first but it completely failed on these
# images because the viewpoint change is too large for it to handle.
# ended up with 5 methods that actually work.
#
# methods:
#   sift      - best quality classical, slow (~3s), scale+rotation invariant
#   orb       - fast (~0.5s), binary descriptors, good enough for most cases
#   ecc       - intensity based, no keypoints, good when images are close
#   phase     - translation only, basically instant, limited but useful
#   lightglue - deep learning matcher (SuperPoint + LightGlue, ICCV 2023)
#               much better than classical methods on hard cases
#               needs torch installed separately (see install below)
#
# speed flags:
#   --fast    runs ORB at 50% resolution with FLANN matcher and 1000 keypoints
#             gets it under 200ms while keeping good alignment quality
#   --preview shows result in a window instead of saving files (much faster for testing)
#   --save-one saves only the warped result, skips overlay/checkerboard/sidebyside
#
# how to run:
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method sift
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method orb
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method orb --fast
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method orb --preview
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method orb --fast --preview
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method ecc
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method phase
#   python image_coregistration.py --ref ref.jpg --target target.jpg --method lightglue
#   python image_coregistration.py --ref ref.jpg --target target.jpg --compare
#
# resolution handling:
#   the target image keeps its original resolution throughout.
#   the reference is upsampled to match the target before any processing.
#   this is per the assignment spec ("do not reduce target resolution").
#
# install:
#   pip install opencv-contrib-python numpy
#   # for lightglue (deep learning method):
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#   pip install lightglue

import cv2
import numpy as np
import argparse
import os
import time


# -------------------------------------------------------
# helpers
# -------------------------------------------------------

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"could not read: {path}")
    return img


def upsample_ref(ref, target):
    # resize the reference to match target resolution
    # only ever upsampling here so INTER_CUBIC is appropriate
    th, tw = target.shape[:2]
    rh, rw = ref.shape[:2]
    if rh == th and rw == tw:
        return ref.copy()
    interp = cv2.INTER_CUBIC if (tw >= rw or th >= rh) else cv2.INTER_AREA
    return cv2.resize(ref, (tw, th), interpolation=interp)


def compute_ssim_score(img1, img2):
    # simple quality metric - higher is better, 1.0 = identical
    # manual implementation to avoid skimage dependency
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    s1  = cv2.GaussianBlur(g1**2,   (11, 11), 1.5) - mu1_sq
    s2  = cv2.GaussianBlur(g2**2,   (11, 11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(g1*g2,   (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2*mu1_mu2 + C1)*(2*s12 + C2)) / ((mu1_sq + mu2_sq + C1)*(s1 + s2 + C2))
    return float(np.mean(ssim_map))


def make_overlay_viz(img1, img2, alpha=0.5):
    return cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)


def make_checkerboard_viz(img1, img2, tile=64):
    h, w = img1.shape[:2]
    out = img1.copy()
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if (y // tile + x // tile) % 2 == 0:
                out[y:y+tile, x:x+tile] = img2[y:y+tile, x:x+tile]
    return out


def show_preview(result, method):
    # show result in window instead of saving - much faster during testing
    # press any key to close, q to quit entirely
    ref_up = result["ref_up"]
    warped = result["warped"]

    # show at 30% size so it fits on screen
    scale = 0.3
    h, w = ref_up.shape[:2]
    small_ref    = cv2.resize(ref_up, (int(w*scale), int(h*scale)))
    small_warped = cv2.resize(warped, (int(w*scale), int(h*scale)))
    small_overlay = cv2.resize(make_overlay_viz(ref_up, warped), (int(w*scale), int(h*scale)))

    cv2.imshow(f"[{method.upper()}] reference", small_ref)
    cv2.imshow(f"[{method.upper()}] warped", small_warped)
    cv2.imshow(f"[{method.upper()}] overlay (check alignment)", small_overlay)

    if result["vis_matches"] is not None:
        mh, mw = result["vis_matches"].shape[:2]
        small_matches = cv2.resize(result["vis_matches"], (int(mw*0.2), int(mh*0.2)))
        cv2.imshow(f"[{method.upper()}] matches", small_matches)

    print("  press any key in image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -------------------------------------------------------
# METHOD 1: SIFT
# scale and rotation invariant, works well even with viewpoint changes
# uses BFMatcher with L2 norm + Lowe's ratio test + RANSAC homography
# -------------------------------------------------------

def register_sift(ref, target):
    t0 = time.time()
    ref_up = upsample_ref(ref, target)

    gray_ref = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY)
    gray_tgt = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=4000)
    kp1, desc1 = sift.detectAndCompute(gray_ref, None)
    kp2, desc2 = sift.detectAndCompute(gray_tgt, None)
    print(f"  keypoints: ref={len(kp1)}, target={len(kp2)}")

    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print(f"  matches after ratio test: {len(good)}")

    if len(good) < 4:
        raise RuntimeError("SIFT: not enough matches")

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_tgt = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_tgt, pts_ref, cv2.RANSAC, 5.0)
    n_inliers = int(mask.sum())
    print(f"  RANSAC inliers: {n_inliers} / {len(good)}")

    h, w = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, H, (w, h), flags=cv2.INTER_CUBIC)

    inliers = [good[i] for i in range(len(good)) if mask[i]]
    vis_matches = cv2.drawMatches(
        ref_up, kp1, target, kp2, inliers[:50], None,
        matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return {
        "warped": warped, "ref_up": ref_up, "H": H,
        "n_matches": len(good), "n_inliers": n_inliers,
        "vis_matches": vis_matches, "time": time.time() - t0
    }


# -------------------------------------------------------
# METHOD 2: ORB
# binary descriptor (hamming distance), much faster than SIFT
# fewer inliers but usually good enough, great for quick tests
#
# fast mode (--fast flag):
#   3 changes to get under 200ms:
#   1. only 1000 keypoints instead of 5000
#   2. match at 50% resolution, scale H back up for full res warp
#   3. FLANN with LSH index instead of BFMatcher (3-4x faster matching)
#   quality stays nearly the same, output is still full resolution
# -------------------------------------------------------

def register_orb(ref, target, fast=False):
    t0 = time.time()
    ref_up = upsample_ref(ref, target)

    if fast:
        # downscale to 50% for detection and matching
        # warp still happens on full res target at the end
        SCALE = 0.5
        gray_ref = cv2.cvtColor(
            cv2.resize(ref_up, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        gray_tgt = cv2.cvtColor(
            cv2.resize(target, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        print("  fast mode: matching at 50% resolution with FLANN")
    else:
        gray_ref = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY)
        gray_tgt = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    # 1000 keypoints in fast mode, 5000 in normal mode
    n_kp = 1000 if fast else 5000
    orb = cv2.ORB_create(nfeatures=n_kp)
    kp1, desc1 = orb.detectAndCompute(gray_ref, None)
    kp2, desc2 = orb.detectAndCompute(gray_tgt, None)
    print(f"  keypoints: ref={len(kp1)}, target={len(kp2)}")

    if fast:
        # FLANN with LSH index - approximate but 3-4x faster than BFMatcher
        index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        matcher = cv2.FlannBasedMatcher(index_params, dict(checks=32))
    else:
        # BFMatcher with hamming distance - exact, slower
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = matcher.knnMatch(desc1, desc2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print(f"  matches after ratio test: {len(good)}")

    if len(good) < 4:
        raise RuntimeError("ORB: not enough matches")

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_tgt = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_tgt, pts_ref, cv2.RANSAC, 5.0)
    n_inliers = int(mask.sum())
    print(f"  RANSAC inliers: {n_inliers} / {len(good)}")

    if fast:
        # H was computed at 50% scale, need to scale it back up
        # translation components scale linearly
        # perspective components scale inversely
        H[0, 2] /= SCALE
        H[1, 2] /= SCALE
        H[2, 0] *= SCALE
        H[2, 1] *= SCALE

    # warp always happens on full resolution target regardless of fast mode
    h, w = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, H, (w, h), flags=cv2.INTER_CUBIC)

    inliers = [good[i] for i in range(len(good)) if mask[i]]
    # draw on full res for normal mode, on small images for fast mode
    vis_matches = cv2.drawMatches(
        gray_ref if fast else ref_up,
        kp1,
        gray_tgt if fast else target,
        kp2,
        inliers[:50], None,
        matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return {
        "warped": warped, "ref_up": ref_up, "H": H,
        "n_matches": len(good), "n_inliers": n_inliers,
        "vis_matches": vis_matches, "time": time.time() - t0
    }


# -------------------------------------------------------
# METHOD 3: ECC (Enhanced Correlation Coefficient)
# intensity based, no keypoints at all
# works by iteratively adjusting a warp matrix to maximize
# the correlation between the two images
# good when images are already close to aligned
# runs on downscaled images for speed, then scales H back up
# -------------------------------------------------------

def register_ecc(ref, target):
    t0 = time.time()
    ref_up = upsample_ref(ref, target)

    gray_ref = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY)
    gray_tgt = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    scale = 0.25
    small_ref = cv2.resize(gray_ref, None, fx=scale, fy=scale)
    small_tgt = cv2.resize(gray_tgt, None, fx=scale, fy=scale)

    warp_matrix = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-6)

    print("  running ECC optimization...")
    try:
        cc, warp_matrix = cv2.findTransformECC(
            small_ref, small_tgt, warp_matrix, cv2.MOTION_HOMOGRAPHY, criteria
        )
    except cv2.error as e:
        raise RuntimeError(f"ECC did not converge: {e}")

    print(f"  correlation coefficient: {cc:.4f}")

    warp_matrix[0, 2] /= scale
    warp_matrix[1, 2] /= scale
    warp_matrix[2, 0] *= scale
    warp_matrix[2, 1] *= scale

    h, w = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, warp_matrix, (w, h),
                                 flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP)

    return {
        "warped": warped, "ref_up": ref_up, "H": warp_matrix,
        "ecc_score": float(cc), "vis_matches": None,
        "time": time.time() - t0
    }


# -------------------------------------------------------
# METHOD 4: Phase Correlation
# frequency domain, translation only, very fast
# -------------------------------------------------------

def register_phase(ref, target):
    t0 = time.time()
    ref_up = upsample_ref(ref, target)

    gray_ref = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_tgt = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)

    (dx, dy), response = cv2.phaseCorrelate(gray_ref, gray_tgt)
    print(f"  estimated shift: dx={dx:.2f}px, dy={dy:.2f}px")
    print(f"  response: {response:.4f}", end="")

    if response < 0.02:
        print("  (low - result may be unreliable)")
    else:
        print()

    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    h, w = ref_up.shape[:2]
    warped = cv2.warpAffine(target, M, (w, h), flags=cv2.INTER_CUBIC)

    return {
        "warped": warped, "ref_up": ref_up, "H": M,
        "shift": (dx, dy), "response": response,
        "vis_matches": None, "time": time.time() - t0
    }


# -------------------------------------------------------
# METHOD 5: LightGlue (SuperPoint + LightGlue)
# deep learning based feature matching - published at ICCV 2023
# https://github.com/cvg/LightGlue
# -------------------------------------------------------

def register_lightglue(ref, target):
    t0 = time.time()

    try:
        import torch
        from LightGlue.lightglue import LightGlue, SuperPoint
        from LightGlue.lightglue.utils import rbd
    except ImportError:
        raise ImportError(
            "lightglue not installed.\n"
            "run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
            "then: pip install lightglue"
        )

    ref_up = upsample_ref(ref, target)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  using device: {device}")

    def img_to_tensor(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t = torch.from_numpy(gray).float() / 255.0
        return t.unsqueeze(0).unsqueeze(0).to(device)

    img0 = img_to_tensor(ref_up)
    img1 = img_to_tensor(target)

    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher   = LightGlue(features="superpoint").eval().to(device)

    with torch.no_grad():
        feats0    = extractor.extract(img0)
        feats1    = extractor.extract(img1)
        result_lg = matcher({"image0": feats0, "image1": feats1})
        feats0, feats1, result_lg = [rbd(x) for x in [feats0, feats1, result_lg]]

    kpts0   = feats0["keypoints"].cpu().numpy()
    kpts1   = feats1["keypoints"].cpu().numpy()
    matches = result_lg["matches"].cpu().numpy()

    print(f"  SuperPoint keypoints: ref={len(kpts0)}, target={len(kpts1)}")
    print(f"  LightGlue matches: {len(matches)}")

    if len(matches) < 4:
        raise RuntimeError("lightglue: not enough matches for homography")

    pts_ref = kpts0[matches[:, 0]].reshape(-1, 1, 2).astype(np.float32)
    pts_tgt = kpts1[matches[:, 1]].reshape(-1, 1, 2).astype(np.float32)

    H, mask = cv2.findHomography(pts_tgt, pts_ref, cv2.RANSAC, 5.0)
    n_inliers = int(mask.sum()) if mask is not None else 0
    print(f"  RANSAC inliers: {n_inliers} / {len(matches)}")

    h, w = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, H, (w, h), flags=cv2.INTER_CUBIC)

    inlier_idx = np.where(mask.ravel())[0]
    vis = np.hstack([ref_up.copy(), target.copy()])
    offset = ref_up.shape[1]
    for i in inlier_idx[:60]:
        p0 = tuple(np.int32(kpts0[matches[i, 0]]))
        p1 = tuple(np.int32(kpts1[matches[i, 1]]) + np.array([offset, 0]))
        cv2.line(vis, p0, p1, (0, 255, 0), 1)
        cv2.circle(vis, p0, 3, (0, 255, 0), -1)
        cv2.circle(vis, p1, 3, (0, 255, 0), -1)

    return {
        "warped": warped, "ref_up": ref_up, "H": H,
        "n_matches": len(matches), "n_inliers": n_inliers,
        "vis_matches": vis, "time": time.time() - t0
    }


# -------------------------------------------------------
# dispatch + save outputs
# -------------------------------------------------------

def run_method(ref_path, target_path, method, output_dir,
               fast=False, preview=False, save_one=False):
    ref    = load_image(ref_path)
    target = load_image(target_path)

    print(f"\n[{method.upper()}{' FAST' if fast else ''}]")
    print(f"  ref resolution:    {ref.shape[1]}x{ref.shape[0]}")
    print(f"  target resolution: {target.shape[1]}x{target.shape[0]}")

    if method == "sift":
        result = register_sift(ref, target)
    elif method == "orb":
        result = register_orb(ref, target, fast=fast)
    elif method == "ecc":
        result = register_ecc(ref, target)
    elif method == "phase":
        result = register_phase(ref, target)
    elif method == "lightglue":
        result = register_lightglue(ref, target)
    else:
        raise ValueError(f"unknown method '{method}'")

    warped = result["warped"]
    ref_up = result["ref_up"]

    ssim = compute_ssim_score(ref_up, warped)
    result["ssim"] = ssim
    print(f"  SSIM (ref vs warped): {ssim:.4f}  (1.0 = perfect)")
    print(f"  time: {result['time']:.2f}s")

    if preview:
        # show in window, no files written at all
        show_preview(result, method)
        return result

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(target_path))[0]
    tag  = f"{method}_fast" if fast else method

    # always save the warped result at full res
    p = os.path.join(output_dir, f"{base}_warped_{tag}.jpg")
    cv2.imwrite(p, warped, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  saved: {p}")

    if not save_one:
        # save a 25% preview for quick checking instead of full res overlay
        # writing full res overlay was adding ~2s of I/O time
        preview_size = 0.25
        ref_small    = cv2.resize(ref_up, None, fx=preview_size, fy=preview_size)
        warped_small = cv2.resize(warped,  None, fx=preview_size, fy=preview_size)
        overlay_small = make_overlay_viz(ref_small, warped_small)
        checker_small = make_checkerboard_viz(ref_small, warped_small, tile=32)

        p = os.path.join(output_dir, f"{base}_overlay_{tag}_preview.jpg")
        cv2.imwrite(p, overlay_small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  saved: {p}  (25% preview)")

        p = os.path.join(output_dir, f"{base}_checkerboard_{tag}_preview.jpg")
        cv2.imwrite(p, checker_small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  saved: {p}  (25% preview)")

        if result["vis_matches"] is not None:
            # matches image is already small enough
            p = os.path.join(output_dir, f"{base}_matches_{tag}.jpg")
            cv2.imwrite(p, result["vis_matches"], [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"  saved: {p}")

    return result


def run_compare(ref_path, target_path, output_dir, fast=False):
    print("\nrunning all methods for comparison...")
    results = {}
    for m in ["sift", "orb", "ecc", "phase"]:
        try:
            results[m] = run_method(ref_path, target_path, m, output_dir,
                                    fast=(m == "orb" and fast), save_one=True)
        except Exception as e:
            print(f"  {m} failed: {e}")
            results[m] = None

    try:
        results["lightglue"] = run_method(ref_path, target_path, "lightglue",
                                          output_dir, save_one=True)
    except ImportError:
        print("  lightglue skipped (torch/lightglue not installed)")
        results["lightglue"] = None
    except Exception as e:
        print(f"  lightglue failed: {e}")
        results["lightglue"] = None

    print("\n" + "-"*65)
    print(f"  {'method':<12}  {'time':>6}  {'SSIM':>6}  {'inliers':<16}  notes")
    print("-"*65)
    for m, r in results.items():
        if r is None:
            print(f"  {m:<12}  {'---':>6}  {'---':>6}  {'---':<16}  FAILED")
            continue
        t    = f"{r['time']:.2f}s"
        ssim = f"{r['ssim']:.3f}"
        if "n_inliers" in r:
            inl = f"{r['n_inliers']}/{r['n_matches']}"
        elif "ecc_score" in r:
            inl = f"ECC={r['ecc_score']:.3f}"
        elif "shift" in r:
            inl = f"dx={r['shift'][0]:.1f} dy={r['shift'][1]:.1f}"
        else:
            inl = "---"
        notes = {
            "sift":      "best classical quality",
            "orb":       "fastest classical",
            "ecc":       "no keypoints needed",
            "phase":     "translation only",
            "lightglue": "deep learning, best overall"
        }.get(m, "")
        print(f"  {m:<12}  {t:>6}  {ssim:>6}  {inl:<16}  {notes}")
    print("-"*65)

    # save comparison image at 25% resolution to keep I/O fast
    ref    = load_image(ref_path)
    target = load_image(target_path)
    ref_up = upsample_ref(ref, target)

    strips = [ref_up]
    labels = ["REFERENCE"]
    for m in ["sift", "orb", "ecc", "phase", "lightglue"]:
        if results.get(m) is not None:
            strips.append(results[m]["warped"])
            labels.append(m.upper())

    labeled = []
    for img, label in zip(strips, labels):
        strip = img.copy()
        cv2.putText(strip, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 4)
        cv2.putText(strip, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        labeled.append(strip)

    h_min   = min(s.shape[0] for s in labeled)
    resized = [cv2.resize(s, (int(s.shape[1]*h_min/s.shape[0]), h_min)) for s in labeled]

    # save at 25% to avoid massive file
    comparison = np.hstack(resized)
    comparison = cv2.resize(comparison, None, fx=0.25, fy=0.25)

    p = os.path.join(output_dir, "comparison_all_methods.jpg")
    cv2.imwrite(p, comparison, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\n  saved comparison image: {p}")


# -------------------------------------------------------
# CLI
# -------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="image co-registration")
    parser.add_argument("--ref",      required=True,  help="reference image")
    parser.add_argument("--target",   required=True,  help="target image to warp")
    parser.add_argument("--method",   default="sift",
                        choices=["sift", "orb", "ecc", "phase", "lightglue"])
    parser.add_argument("--output",   default="output")
    parser.add_argument("--compare",  action="store_true", help="run all methods")
    parser.add_argument("--fast",     action="store_true",
                        help="fast ORB mode: 50%% scale + FLANN + 1000 kp, target <200ms")
    parser.add_argument("--preview",  action="store_true",
                        help="show result in window instead of saving files")
    parser.add_argument("--save-one", action="store_true",
                        help="save only the warped result, skip overlay/checkerboard")
    args = parser.parse_args()

    if args.compare:
        run_compare(args.ref, args.target, args.output, fast=args.fast)
    else:
        run_method(args.ref, args.target, args.method, args.output,
                   fast=args.fast, preview=args.preview, save_one=args.save_one)
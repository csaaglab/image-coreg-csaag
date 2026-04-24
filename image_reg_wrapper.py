# coregistration.py
# importable library for image co-registration
# use this file in your own scripts by importing from it
#
# quick example:
#   from coregistration import register, compare_all
#   result = register("ref.jpg", "target.jpg", method="sift")
#   result.summary()
#   result.save("output/")
#   result.show()

import cv2
import numpy as np
import os
import time


# -------------------------------------------------------
# result object - returned by every register() call
# -------------------------------------------------------

class RegistrationResult:
    """
    Holds everything from a registration run.

    Attributes:
        warped      : aligned target image (full resolution numpy array)
        ref_up      : reference upsampled to target resolution
        H           : transformation matrix (3x3 homography or 2x3 affine)
        method      : method name used
        time        : seconds taken
        ssim        : quality score 0-1 (1.0 = perfect)
        n_matches   : total matches found (feature methods only)
        n_inliers   : inliers after RANSAC (feature methods only)
        ecc_score   : correlation score (ECC only)
        shift       : (dx, dy) translation in pixels (phase only)
        vis_matches : match visualization image (feature methods only)
    """

    def __init__(self, **kwargs):
        self.warped      = kwargs.get("warped")
        self.ref_up      = kwargs.get("ref_up")
        self.H           = kwargs.get("H")
        self.method      = kwargs.get("method", "unknown")
        self.time        = kwargs.get("time", 0.0)
        self.ssim        = kwargs.get("ssim", None)
        self.n_matches   = kwargs.get("n_matches", None)
        self.n_inliers   = kwargs.get("n_inliers", None)
        self.ecc_score   = kwargs.get("ecc_score", None)
        self.shift       = kwargs.get("shift", None)
        self.vis_matches = kwargs.get("vis_matches", None)

    def save(self, output_dir="output", save_all=True, quality=90):
        """
        Save result images to disk.

        Args:
            output_dir : folder to save into (created if not exists)
            save_all   : if True saves warped + overlay + checkerboard + matches
                         if False saves only the warped result
            quality    : JPEG quality 0-100 (default 90)
        """
        os.makedirs(output_dir, exist_ok=True)
        tag = self.method.lower()

        p = os.path.join(output_dir, f"warped_{tag}.jpg")
        cv2.imwrite(p, self.warped, [cv2.IMWRITE_JPEG_QUALITY, quality])
        print(f"  saved: {p}")

        if save_all:
            s = 0.25
            r = cv2.resize(self.ref_up, None, fx=s, fy=s)
            w = cv2.resize(self.warped, None, fx=s, fy=s)

            p = os.path.join(output_dir, f"overlay_{tag}_preview.jpg")
            cv2.imwrite(p, _overlay(r, w), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"  saved: {p}  (25% preview)")

            p = os.path.join(output_dir, f"checkerboard_{tag}_preview.jpg")
            cv2.imwrite(p, _checkerboard(r, w), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"  saved: {p}  (25% preview)")

            if self.vis_matches is not None:
                p = os.path.join(output_dir, f"matches_{tag}.jpg")
                cv2.imwrite(p, self.vis_matches, [cv2.IMWRITE_JPEG_QUALITY, 85])
                print(f"  saved: {p}")

    def show(self, scale=0.3):
        """
        Show result in OpenCV windows. Press any key to close.

        Args:
            scale : display scale (default 0.3)
        """
        h, w = self.ref_up.shape[:2]
        sz   = (int(w*scale), int(h*scale))

        cv2.imshow(f"[{self.method}] reference", cv2.resize(self.ref_up, sz))
        cv2.imshow(f"[{self.method}] warped",    cv2.resize(self.warped, sz))
        cv2.imshow(f"[{self.method}] overlay",   cv2.resize(_overlay(self.ref_up, self.warped), sz))

        if self.vis_matches is not None:
            mh, mw = self.vis_matches.shape[:2]
            cv2.imshow(f"[{self.method}] matches",
                       cv2.resize(self.vis_matches, (int(mw*0.2), int(mh*0.2))))

        print("  press any key in window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def summary(self):
        """Print a short summary of the result."""
        print(f"\n  method  : {self.method}")
        print(f"  time    : {self.time:.2f}s")
        if self.ssim      is not None: print(f"  SSIM    : {self.ssim:.4f}")
        if self.n_inliers is not None: print(f"  inliers : {self.n_inliers}/{self.n_matches}")
        if self.ecc_score is not None: print(f"  ECC     : {self.ecc_score:.4f}")
        if self.shift     is not None: print(f"  shift   : dx={self.shift[0]:.1f} dy={self.shift[1]:.1f}")


# -------------------------------------------------------
# internal helpers
# -------------------------------------------------------

def _load(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"could not read: {path}")
    return img

# def _upsample_ref(ref, target):
#     th, tw = target.shape[:2]
#     rh, rw = ref.shape[:2]
#     if rh == th and rw == tw:
#         return ref.copy()
#     interp = cv2.INTER_CUBIC if (tw >= rw or th >= rh) else cv2.INTER_AREA
#     return cv2.resize(ref, (tw, th), interpolation=interp)

def _upsample_ref(ref, target):
    th, tw = target.shape[:2]
    rh, rw = ref.shape[:2]

    if rh == th and rw == tw:
        return ref.copy()

    # Scale to fit entirely inside target while preserving aspect ratio
    scale = min(tw / rw, th / rh)
    new_w = max(1, int(round(rw * scale)))
    new_h = max(1, int(round(rh * scale)))

    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(ref, (new_w, new_h), interpolation=interp)

    # Center pad to exactly target size
    pad_left = (tw - new_w) // 2
    pad_right = tw - new_w - pad_left
    pad_top = (th - new_h) // 2
    pad_bottom = th - new_h - pad_top

    return cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

def _ssim(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    C1, C2 = 6.5025, 58.5225
    mu1 = cv2.GaussianBlur(g1, (11,11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11,11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    s1  = cv2.GaussianBlur(g1**2, (11,11), 1.5) - mu1_sq
    s2  = cv2.GaussianBlur(g2**2, (11,11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(g1*g2, (11,11), 1.5) - mu1_mu2
    m   = ((2*mu1_mu2+C1)*(2*s12+C2)) / ((mu1_sq+mu2_sq+C1)*(s1+s2+C2))
    return float(np.mean(m))

def _overlay(img1, img2, alpha=0.5):
    return cv2.addWeighted(img1, alpha, img2, 1-alpha, 0)

def _checkerboard(img1, img2, tile=64):
    h, w = img1.shape[:2]
    out  = img1.copy()
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if (y//tile + x//tile) % 2 == 0:
                out[y:y+tile, x:x+tile] = img2[y:y+tile, x:x+tile]
    return out

def _draw_matches(img1, img2, kp1, kp2, good, mask):
    inliers = [good[i] for i in range(len(good)) if mask[i]]
    # return cv2.drawMatches(img1, kp1, img2, kp2, inliers[:50], None,
    return cv2.drawMatches(img1, kp1, img2, kp2, inliers[:500], None,
                           matchColor=(0,255,0),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

def _ransac(pts_ref, pts_tgt):
    H, mask = cv2.findHomography(pts_tgt, pts_ref, cv2.RANSAC, 5.0)
    return H, mask


# -------------------------------------------------------
# individual method functions (can import these directly too)
# -------------------------------------------------------

def register_sift(ref, target):
    t0 = time.time()
    ref_up = _upsample_ref(ref, target)
    g_ref  = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY)
    g_tgt  = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    sift       = cv2.SIFT_create(nfeatures=4000)
    kp1, d1    = sift.detectAndCompute(g_ref, None)
    kp2, d2    = sift.detectAndCompute(g_tgt, None)
    print(f"  SIFT keypoints: ref={len(kp1)}, target={len(kp2)}")
    print(f'Time after sift: {time.time()-t0:.2f}s')

    flann  = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    raw  = flann.knnMatch(d1, d2, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.75*n.distance]
    print(f"  good matches: {len(good)}")
    if len(good) < 4: raise RuntimeError("SIFT: not enough matches")
    print(f'Time after matching: {time.time()-t0:.2f}s')

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    pts_tgt = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    print(f'Time until ransac: {time.time()-t0:.2f}s')
    H, mask = _ransac(pts_ref, pts_tgt)
    print(f"  RANSAC inliers: {int(mask.sum())}/{len(good)}")

    h, w   = ref_up.shape[:2]
    print(f'Time until warping: {time.time()-t0:.2f}s')
    warped = cv2.warpPerspective(target, H, (w,h), flags=cv2.INTER_CUBIC)
    print(f'Time after warping: {time.time()-t0:.2f}s')

    return RegistrationResult(
        warped=warped, ref_up=ref_up, H=H, method="SIFT",
        time=time.time()-t0, ssim=_ssim(ref_up, warped),
        n_matches=len(good), n_inliers=int(mask.sum()),
        vis_matches=_draw_matches(ref_up, target, kp1, kp2, good, mask)
    )


def register_orb(ref, target, fast=False):
    t0     = time.time()
    ref_up = _upsample_ref(ref, target)
    SCALE  = 0.5 if fast else 1.0

    if fast:
        g_ref = cv2.cvtColor(cv2.resize(ref_up, None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        g_tgt = cv2.cvtColor(cv2.resize(target,  None, fx=SCALE, fy=SCALE), cv2.COLOR_BGR2GRAY)
        print("  ORB fast mode: 50% scale, FLANN, 1000 keypoints")
    else:
        g_ref = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY)
        g_tgt = cv2.cvtColor(target,  cv2.COLOR_BGR2GRAY)

    orb      = cv2.ORB_create(nfeatures=1000 if fast else 5000)
    kp1, d1  = orb.detectAndCompute(g_ref, None)
    kp2, d2  = orb.detectAndCompute(g_tgt, None)
    print(f"  ORB keypoints: ref={len(kp1)}, target={len(kp2)}")

    if fast:
        idx = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        matcher = cv2.FlannBasedMatcher(idx, dict(checks=32))
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    raw  = matcher.knnMatch(d1, d2, k=2)
    good = [m for m,n in raw if m.distance < 0.75*n.distance]
    print(f"  good matches: {len(good)}")
    if len(good) < 4: raise RuntimeError("ORB: not enough matches")

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    pts_tgt = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    H, mask = _ransac(pts_ref, pts_tgt)
    print(f"  RANSAC inliers: {int(mask.sum())}/{len(good)}")

    if fast:
        H[0,2] /= SCALE; H[1,2] /= SCALE
        H[2,0] *= SCALE; H[2,1] *= SCALE

    h, w   = ref_up.shape[:2]
    
    print(f"  warping...")
    warped = cv2.warpPerspective(target, H, (w,h), flags=cv2.INTER_CUBIC)

    return RegistrationResult(
        warped=warped, ref_up=ref_up, H=H,
        method="ORB-FAST" if fast else "ORB",
        time=time.time()-t0, ssim=_ssim(ref_up, warped),
        n_matches=len(good), n_inliers=int(mask.sum()),
        vis_matches=_draw_matches(g_ref if fast else ref_up,
                                  g_tgt if fast else target,
                                  kp1, kp2, good, mask)
    )


def register_ecc(ref, target):
    t0     = time.time()
    ref_up = _upsample_ref(ref, target)
    scale  = 0.25
    s_ref  = cv2.resize(cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    s_tgt  = cv2.resize(cv2.cvtColor(target,  cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)

    W        = np.eye(3, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-6)
    print("  running ECC optimization...")
    try:
        cc, W = cv2.findTransformECC(s_ref, s_tgt, W, cv2.MOTION_HOMOGRAPHY, criteria)
    except cv2.error as e:
        raise RuntimeError(f"ECC did not converge: {e}")
    print(f"  ECC correlation: {cc:.4f}")

    W[0,2] /= scale; W[1,2] /= scale
    W[2,0] *= scale; W[2,1] *= scale

    h, w   = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, W, (w,h),
                                 flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP)

    return RegistrationResult(
        warped=warped, ref_up=ref_up, H=W, method="ECC",
        time=time.time()-t0, ssim=_ssim(ref_up, warped), ecc_score=float(cc)
    )


def register_phase(ref, target):
    t0     = time.time()
    ref_up = _upsample_ref(ref, target)
    g_ref  = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_tgt  = cv2.cvtColor(target,  cv2.COLOR_BGR2GRAY).astype(np.float32)

    (dx, dy), response = cv2.phaseCorrelate(g_ref, g_tgt)
    print(f"  shift: dx={dx:.1f}px dy={dy:.1f}px  response={response:.4f}")
    if response < 0.02:
        print("  warning: low response, result may be unreliable")

    M      = np.float32([[1,0,-dx],[0,1,-dy]])
    h, w   = ref_up.shape[:2]
    warped = cv2.warpAffine(target, M, (w,h), flags=cv2.INTER_CUBIC)

    return RegistrationResult(
        warped=warped, ref_up=ref_up, H=M, method="PHASE",
        time=time.time()-t0, ssim=_ssim(ref_up, warped),
        shift=(dx, dy), ecc_score=response
    )


def register_lightglue(ref, target):
    t0 = time.time()
    try:
        import torch
        from lightglue import LightGlue, SuperPoint
        from lightglue.utils import rbd
    except ImportError:
        raise ImportError(
            "lightglue not installed.\n"
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
            "pip install lightglue"
        )

    ref_up = _upsample_ref(ref, target)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    def to_tensor(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return torch.from_numpy(g).float().div(255).unsqueeze(0).unsqueeze(0).to(device)

    extractor = SuperPoint(max_num_keypoints=4096).eval().to(device)
    matcher   = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1).eval().to(device)

    with torch.no_grad():
        f0  = extractor.extract(to_tensor(ref_up))
        f1  = extractor.extract(to_tensor(target))
        out = matcher({"image0": f0, "image1": f1})
        f0, f1, out = [rbd(x) for x in [f0, f1, out]]

    kpts0   = f0["keypoints"].cpu().numpy()
    kpts1   = f1["keypoints"].cpu().numpy()
    matches = out["matches"].cpu().numpy()
    print(f"  keypoints: ref={len(kpts0)}, target={len(kpts1)}")
    print(f"  LightGlue matches: {len(matches)}")
    if len(matches) < 4: raise RuntimeError("LightGlue: not enough matches")

    pts_ref = kpts0[matches[:,0]].reshape(-1,1,2).astype(np.float32)
    pts_tgt = kpts1[matches[:,1]].reshape(-1,1,2).astype(np.float32)
    print(f'Time until ransac: {time.time()-t0:.2f}s')
    H, mask = _ransac(pts_ref, pts_tgt)
    n_inliers = int(mask.sum()) if mask is not None else 0
    print(f"  RANSAC inliers: {n_inliers}/{len(matches)}")

    h, w   = ref_up.shape[:2]
    warped = cv2.warpPerspective(target, H, (w,h), flags=cv2.INTER_CUBIC)
    
    print(f'Time after warping: {time.time()-t0:.2f}s')

    vis = np.hstack([ref_up.copy(), target.copy()])
    off = ref_up.shape[1]
    for i in np.where(mask.ravel())[0][:5000]:
        p0 = tuple(np.int32(kpts0[matches[i,0]]))
        p1 = tuple(np.int32(kpts1[matches[i,1]]) + np.array([off,0]))
        cv2.line(vis, p0, p1, (0,255,0), 1)
        cv2.circle(vis, p0, 3, (0,255,0), -1)
        cv2.circle(vis, p1, 3, (0,255,0), -1)

    return RegistrationResult(
        warped=warped, ref_up=ref_up, H=H, method="LightGlue",
        time=time.time()-t0, ssim=_ssim(ref_up, warped),
        n_matches=len(matches), n_inliers=n_inliers, vis_matches=vis
    )


# -------------------------------------------------------
# main API functions
# -------------------------------------------------------

def register(ref_path, target_path, method="sift", fast=False, downscale_factor=None):
    """
    Register (align) target image to reference image.

    Args:
        ref_path    : str  - path to reference image
        target_path : str  - path to target image (gets warped)
        method      : str  - sift / orb / ecc / phase / lightglue
        fast        : bool - fast ORB mode (under 200ms)

    Returns:
        RegistrationResult
    """
    ref    = _load(ref_path)
    target = _load(target_path)
    
    # TODO: Implement downscaling option for faster processing
    # # Reduce target resolution by 2 times
    # if downscale_factor:
    #     target = cv2.resize(ref, None, fx=downscale_factor, fy=downscale_factor)
        
    print(f"\n[{method.upper()}]")
    print(f"  ref:    {ref.shape[1]}x{ref.shape[0]}")
    print(f"  target: {target.shape[1]}x{target.shape[0]}")

    dispatch = {
        "sift":      lambda: register_sift(ref, target),
        "orb":       lambda: register_orb(ref, target, fast=fast),
        "ecc":       lambda: register_ecc(ref, target),
        "phase":     lambda: register_phase(ref, target),
        "lightglue": lambda: register_lightglue(ref, target),
    }
    if method not in dispatch:
        raise ValueError(f"unknown method '{method}'. choose from: {list(dispatch.keys())}")

    return dispatch[method]()


def compare_all(ref_path, target_path, output_dir="output"):
    """
    Run all methods and return results dict with comparison table.

    Args:
        ref_path    : str - path to reference image
        target_path : str - path to target image
        output_dir  : str - where to save comparison image

    Returns:
        dict of {method_name: RegistrationResult or None}
    """
    results = {}
    for m in ["sift", "orb", "ecc", "phase"]:
        try:
            results[m] = register(ref_path, target_path, method=m)
        except Exception as e:
            print(f"  {m} failed: {e}")
            results[m] = None

    try:
        results["lightglue"] = register(ref_path, target_path, method="lightglue")
    except ImportError:
        print("  lightglue skipped (not installed)")
        results["lightglue"] = None
    except Exception as e:
        print(f"  lightglue failed: {e}")
        results["lightglue"] = None

    print("\n" + "-"*65)
    print(f"  {'method':<12}  {'time':>6}  {'SSIM':>6}  {'inliers':<16}  notes")
    print("-"*65)
    notes_map = {
        "sift": "best classical", "orb": "fastest classical",
        "ecc": "no keypoints",   "phase": "translation only",
        "lightglue": "deep learning"
    }
    for m, r in results.items():
        if r is None:
            print(f"  {m:<12}  {'---':>6}  {'---':>6}  {'---':<16}  FAILED")
            continue
        t    = f"{r.time:.2f}s"
        ssim = f"{r.ssim:.3f}"
        if   r.n_inliers  is not None: inl = f"{r.n_inliers}/{r.n_matches}"
        elif r.ecc_score  is not None: inl = f"score={r.ecc_score:.3f}"
        elif r.shift      is not None: inl = f"dx={r.shift[0]:.1f} dy={r.shift[1]:.1f}"
        else: inl = "---"
        print(f"  {m:<12}  {t:>6}  {ssim:>6}  {inl:<16}  {notes_map.get(m,'')}")
    print("-"*65)

    ref    = _load(ref_path)
    target = _load(target_path)
    ref_up = _upsample_ref(ref, target)

    strips = [ref_up]; labels = ["REF"]
    for m in ["sift","orb","ecc","phase","lightglue"]:
        if results.get(m):
            strips.append(results[m].warped)
            labels.append(m.upper())

    labeled = []
    for img, lbl in zip(strips, labels):
        s = img.copy()
        cv2.putText(s, lbl, (15,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 4)
        cv2.putText(s, lbl, (15,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        labeled.append(s)

    h_min   = min(s.shape[0] for s in labeled)
    resized = [cv2.resize(s, (int(s.shape[1]*h_min/s.shape[0]), h_min)) for s in labeled]
    comp    = cv2.resize(np.hstack(resized), None, fx=0.25, fy=0.25)

    os.makedirs(output_dir, exist_ok=True)
    p = os.path.join(output_dir, "comparison_all_methods.jpg")
    cv2.imwrite(p, comp, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\n  saved: {p}")

    return results

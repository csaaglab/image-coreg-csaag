COREGISTRATION.PY - LIBRARY DOCUMENTATION
==========================================
importable image co-registration library
put coregistration.py in your project folder and import from it


QUICK START
-----------
from coregistration import register, compare_all

# basic usage
result = register("ref.jpg", "target.jpg", method="sift")
result.summary()
result.save("output/")
result.show()

# fast ORB under 200ms
result = register("ref.jpg", "target.jpg", method="orb", fast=True)

# run all methods and compare
results = compare_all("ref.jpg", "target.jpg", output_dir="output/")


MAIN FUNCTIONS
--------------

register(ref_path, target_path, method="sift", fast=False)
    Main function. Registers target to reference.

    Arguments:
        ref_path    : str   path to reference image
        target_path : str   path to target image (this gets warped)
        method      : str   sift / orb / ecc / phase / lightglue
        fast        : bool  fast ORB mode - under 200ms (ORB only)

    Returns: RegistrationResult object (see below)

    Examples:
        result = register("a/a_2.jpg", "a/a_1.JPG")
        result = register("a/a_2.jpg", "a/a_1.JPG", method="orb")
        result = register("a/a_2.jpg", "a/a_1.JPG", method="orb", fast=True)
        result = register("a/a_2.jpg", "a/a_1.JPG", method="ecc")
        result = register("a/a_2.jpg", "a/a_1.JPG", method="phase")
        result = register("a/a_2.jpg", "a/a_1.JPG", method="lightglue")

---

compare_all(ref_path, target_path, output_dir="output")
    Runs all methods, prints comparison table, saves comparison image.

    Arguments:
        ref_path    : str   path to reference image
        target_path : str   path to target image
        output_dir  : str   folder to save comparison image (default: output/)

    Returns: dict of {method_name: RegistrationResult}

    Examples:
        results = compare_all("a/a_2.jpg", "a/a_1.JPG")
        results = compare_all("a/a_2.jpg", "a/a_1.JPG", output_dir="results/")

        # get best method by SSIM
        best = max((r for r in results.values() if r), key=lambda r: r.ssim)
        print(best.method, best.ssim)


INDIVIDUAL METHOD FUNCTIONS (import separately if needed)
---------------------------------------------------------
from coregistration import register_sift, register_orb, register_ecc
                           register_phase, register_lightglue

register_sift(ref, target)
    SIFT feature-based. Best classical quality.
    ref, target are numpy arrays (BGR images loaded with cv2.imread)

register_orb(ref, target, fast=False)
    ORB feature-based. Fast, good quality.
    fast=True enables 50% scale + FLANN + 1000 keypoints for under 200ms

register_ecc(ref, target)
    ECC intensity-based. No keypoints. Good when images are close.

register_phase(ref, target)
    Phase correlation. Translation only. Fastest (~0.2s).

register_lightglue(ref, target)
    SuperPoint + LightGlue. Deep learning. Best overall.
    Requires: pip install torch torchvision lightglue

    Examples:
        import cv2
        from coregistration import register_sift, register_orb

        ref    = cv2.imread("a/a_2.jpg")
        target = cv2.imread("a/a_1.JPG")
        result = register_sift(ref, target)
        result = register_orb(ref, target, fast=True)


REGISTRATIONRESULT OBJECT
--------------------------
Returned by every register() call. Has these attributes and methods:

Attributes:
    result.warped      numpy array   aligned target image (full resolution)
    result.ref_up      numpy array   reference at target resolution
    result.H           numpy array   3x3 transformation matrix
    result.method      str           method name used
    result.time        float         seconds taken
    result.ssim        float         quality score 0-1 (1.0 = perfect)
    result.n_matches   int           total matches found (sift/orb/lightglue)
    result.n_inliers   int           inliers after RANSAC (sift/orb/lightglue)
    result.ecc_score   float         correlation coefficient (ecc only)
    result.shift       tuple         (dx, dy) pixels shifted (phase only)
    result.vis_matches numpy array   match visualization image (sift/orb/lightglue)

Methods:
    result.save(output_dir="output", save_all=True, quality=90)
        Save images to disk.
        save_all=True  saves warped + overlay + checkerboard + matches
        save_all=False saves only the warped result (faster)
        quality        JPEG quality 0-100

        Examples:
            result.save()
            result.save("results/")
            result.save("results/", save_all=False)
            result.save("results/", quality=95)

    result.show(scale=0.3)
        Show result in OpenCV windows. Press any key to close.
        scale = display size (0.3 = 30% of original, fits most screens)

        Examples:
            result.show()
            result.show(scale=0.5)

    result.summary()
        Print method, time, SSIM, inliers to console.


EXAMPLE SCRIPTS
---------------

# example 1: basic registration and save
from coregistration import register

result = register("a/a_2.jpg", "a/a_1.JPG", method="sift")
result.summary()
result.save("output/")


# example 2: fast ORB with preview only, no files
from coregistration import register

result = register("a/a_2.jpg", "a/a_1.JPG", method="orb", fast=True)
result.summary()
result.show()


# example 3: compare all methods, get best
from coregistration import compare_all

results = compare_all("a/a_2.jpg", "a/a_1.JPG", output_dir="output/")
best = max((r for r in results.values() if r), key=lambda r: r.ssim)
print(f"best method: {best.method}  SSIM: {best.ssim:.4f}")
best.save("output/best/")


# example 4: use numpy arrays directly (no file paths)
import cv2
from coregistration import register_sift

ref    = cv2.imread("a/a_2.jpg")
target = cv2.imread("a/a_1.JPG")
result = register_sift(ref, target)
cv2.imwrite("warped.jpg", result.warped)


# example 5: save only warped, skip the rest
from coregistration import register

result = register("a/a_2.jpg", "a/a_1.JPG", method="sift")
result.save("output/", save_all=False)


# example 6: check if registration worked
from coregistration import register

result = register("a/a_2.jpg", "a/a_1.JPG", method="sift")
if result.ssim > 0.5:
    print("good alignment")
    result.save("output/")
else:
    print("poor alignment, trying ECC")
    result2 = register("a/a_2.jpg", "a/a_1.JPG", method="ecc")
    result2.save("output/")


METHODS SUMMARY
---------------
method      time    SSIM    best for
sift        ~3s     0.558   best accuracy, large viewpoint changes
orb         ~0.5s   0.502   speed, good enough for most cases
orb fast    ~0.2s   ~0.47   real-time, under 200ms
ecc         ~2s     0.510   no distinct keypoints needed
phase       ~0.2s   0.427   translation-only, fastest
lightglue   varies  best    deep learning, hardest cases


INSTALL
-------
pip install opencv-contrib-python numpy

# for lightglue only:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install lightglue


NOTES
-----
- always use a_2.jpg as ref (lower res) and a_1.JPG as target (higher res)
- target is never downsampled - reference gets upsampled to match
- output quality always equals original target camera quality
- SSIM closer to 1.0 = better alignment
- if SSIM is low, try a different method

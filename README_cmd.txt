IMAGE CO-REGISTRATION - ALL COMMANDS
=====================================

SETUP
-----
conda activate img_reg
cd A:\image_registration
pip install opencv-contrib-python numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install lightglue


BASIC SINGLE METHOD
-------------------
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method sift
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method ecc
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method phase
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method lightglue


FAST ORB (under 200ms)
----------------------
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --fast


PREVIEW IN WINDOW - no files saved, fastest for testing (all methods)
----------------------------------------------------------------------
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method sift --preview
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --preview
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method ecc --preview
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method phase --preview
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method lightglue --preview


SAVE ONLY WARPED RESULT - skips overlay/checkerboard/sidebyside (all methods)
------------------------------------------------------------------------------
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method sift --save-one
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --save-one
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method ecc --save-one
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method phase --save-one
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method lightglue --save-one


COMBINED FLAGS
--------------
# fastest possible - fast ORB + preview window, no files at all
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --fast --preview

# fast ORB + save only warped result
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --fast --save-one

# any method + custom output folder
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method sift --output results
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --method orb --fast --output results


RUN ALL METHODS + COMPARISON TABLE + COMPARISON IMAGE
-----------------------------------------------------
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --compare
python image_coregistration.py --ref a/a_2.jpg --target a/a_1.JPG --compare --output results


FULL PATHS - use these if getting file not found errors
-------------------------------------------------------
python image_coregistration.py --ref "A:\image_registration\a\a_2.jpg" --target "A:\image_registration\a\a_1.JPG" --method sift
python image_coregistration.py --ref "A:\image_registration\a\a_2.jpg" --target "A:\image_registration\a\a_1.JPG" --method orb --fast


FLAG REFERENCE
--------------
--method     sift / orb / ecc / phase / lightglue
--fast       fast ORB only: 50% scale + FLANN + 1000 keypoints, under 200ms
--preview    show result in window instead of saving files
--save-one   save only the warped result, skip overlay/checkerboard/sidebyside
--output     folder to save results (default: output/)
--compare    run all methods and print comparison table


OUTPUT FILES (saved in output/ folder)
---------------------------------------
*_warped_[method].jpg               final aligned image
*_overlay_[method]_preview.jpg      blended 50/50 overlay at 25% size
*_checkerboard_[method]_preview.jpg checkerboard view at 25% size
*_matches_[method].jpg              keypoint matches (sift/orb/lightglue only)
comparison_all_methods.jpg          all methods side by side (--compare only)


NOTES
-----
- a_2.jpg is always --ref  (lower res, phone camera)
- a_1.JPG is always --target (higher res, DSLR) - note capital .JPG
- target image is never downsampled, reference is upsampled to match target
- press any key to close preview windows

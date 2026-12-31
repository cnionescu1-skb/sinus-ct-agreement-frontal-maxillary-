# Frontal and Maxillary Sinus CT Agreement Metrics

Selected evaluation code for *Deep Learning Segmentation and Quantitative Assessment of the Frontal and Maxillary Sinuses on Computed Tomography: Morphometry, Aeration and Opacification*, prepared for submission to *Diagnostics* (MDPI).

Manuscript authors: Cristian-Norbert Ionescu, Karin Ursula Horváth, Marian Pop,
Dan Iovănescu, Gergő Ráduly, Delia Maria Ormenișan and Gheorghe Mühlfay.

The same functions evaluate the frontal and maxillary sinuses **separately**.
For each target, they compare a prediction with each of two reader masks and
the two readers with each other. This is a standalone implementation of selected
measurement steps, not the segmentation application. It contains no patient
data, study masks, trained weights, inference or training code. It does not
reproduce the cohort analysis, statistical models or figures.

## Run the synthetic checks

Use a fresh Python 3.13 environment. The requirements pin the versions tested
for this public example, not the original training environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python example.py
```

The example creates two artificial volumes in memory. All printed numbers are
synthetic, not study results. No network connection or GPU is needed after
installation.

## Input and output

```python
from example import phantom
from sinus_metrics import evaluate

for target in ("frontal", "maxillary"):
    hu, prediction, reader1, reader2, spacing = phantom(target)
    result = evaluate(target, hu, prediction, reader1, reader2, spacing)
    print(target, result["regions"]["both"]["comparisons"]["AI-R1"])
```

Use one 3D CT array in native Hounsfield units (HU) and three aligned integer
label maps of the same target. Use 0 for background, 1 for the patient's right
sinus and 2 for the left. Both sides must be present in each map; missing sides
are rejected rather than scored as perfect agreement. Spacing must be in mm in
the order of the array axes. For example, a (z, y, x) array requires (dz, dy, dx).

The caller must verify image identity, spacing, origin, orientation, alignment,
coverage and laterality before passing arrays. The functions assume an orthogonal
grid. They do not read DICOM headers, register or resample images, or infer
laterality. Bilateral overlap pools foreground voxels and cannot detect a pure
left/right label swap. Always inspect the side-specific comparisons.

| Output | Definition |
| --- | --- |
| Dice and IoU | Twice the intersection divided by the summed voxel counts, and intersection divided by union, respectively. Both range from 0 to 1. |
| HD95 and ASSD | Larger of the two directional 95th percentiles and mean of the two directional means, in mm. Distances use boundary voxel centres after six-connected erosion. |
| Surface agreement | Proportion of boundary voxels across both masks within 1 mm of the other boundary, including the endpoint. |
| Volumes | Voxel count × voxel volume in mm³ / 1000. Signed difference is first minus second, in mL. |
| Asymmetry | 100 × absolute right–left volume difference / summed volume. |
| Attenuation | Air < −300 HU; intermediate −300 to <150 HU; dense ≥150 HU. Non-air (≥−300 HU) and the separate inclusive −500 to +200 HU window are percentages of each region. |
| Contour disagreement | The symmetric difference as a percentage of the union, and the same ratio restricted to non-air voxels. No non-air voxels gives `None` for the latter. |
| Non-air difference | Absolute difference between the two non-air percentages, in percentage points. |

These thresholds describe attenuation, not tissue identity or diagnosis.
Research use only; not a medical device.

## Study software and attribution

The study used 3D Slicer 5.12.4, MONAI Label 0.8.5, MONAI 1.5.2 and PyTorch
2.11.0+cu128. Separate 3D SegResNet models were used for the two sinus types.
These tools are not bundled with or required by the evaluation functions.

- Cardoso MJ et al. [MONAI: An open-source framework for deep learning in healthcare](https://doi.org/10.48550/arXiv.2211.02701). 2022. [MONAI](https://github.com/Project-MONAI/MONAI).
- Diaz-Pinto A et al. [MONAI Label: A framework for AI-assisted interactive labeling of 3D medical images](https://doi.org/10.1016/j.media.2024.103207). Medical Image Analysis. 2024;95:103207. [MONAI Label](https://github.com/Project-MONAI/MONAILabel).
- Myronenko A. [3D MRI Brain Tumor Segmentation Using Autoencoder Regularization](https://doi.org/10.1007/978-3-030-11726-9_28). 2019.
- [3D Slicer](https://www.slicer.org/) and [PyTorch](https://pytorch.org/).

Software links accessed on 31 December 2026. OpenAI Codex assisted with
software preparation and testing.

## Citation and licence

If you use these functions, please cite the archived version of this software
and the associated article when available.

Ionescu, C.-N. *Frontal and Maxillary Sinus CT Agreement Metrics*. Version 1.0.0.
The code is provided under the [MIT licence](LICENSE).

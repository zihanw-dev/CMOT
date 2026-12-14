# CMOT · Continuous Masked Optimal Transport for Gaze Estimation

## Overview

CMOT adapts a gaze predictor across datasets. It uses overlapping regions on the viewing sphere to match source and target features, then learns a residual correction from the transported gaze labels.

## Implementation

CMOT uses Python 3.10+, PyTorch, NumPy, SciPy and Pillow. We recommend CUDA for the full benchmark.

```bash
python -m pip install -r requirements.txt
```

## Datasets

We use ETH-XGaze and Gaze360 as source datasets and MPIIFaceGaze and EYEDIAP as target datasets. For background on data preparation, see [Appearance-Based Gaze Estimation With Deep Learning: A Review and Benchmark](https://arxiv.org/abs/2104.12668).

## Train and test

The ResNet backbone stays frozen during adaptation, so features can be extracted once and reused across experiments.

```text
Source training and feature extraction
|-- images.py       Train a source encoder and extract ResNet features
|-- prepare.py      Prepare data splits from existing features

Target adaptation
|-- data.py         Load features and gaze labels
|-- cmot.py         Construct continuous masks and solve optimal transport
|-- adapt.py        Fit the gaze predictor and select its parameters

Evaluation
|-- evaluate.py     Measure mean angular error on the test split
|-- benchmark.py    Run all four transfers across five seeds
```

Each target dataset is split by sample into approximately 10% for unlabeled adaptation, 10% for labeled validation and 80% for testing. We use validation labels for model selection and calibration. Testing reports mean angular error in degrees.

For archived ResNet-50 features, the converter reconstructs test membership from ResNet-18 label counts. It records ambiguous matches and flags exact feature overlaps across splits. The evaluator also reports scores excluding these overlaps.

Run any script with `--help` to see its input options.

## Acknowledgments

The frozen-feature workflow and dataset conventions follow [GLSGE](https://github.com/Hao-Ran-Yang/GLSGE) by Yang, Chen and Ren ([NeurIPS 2025](https://arxiv.org/abs/2505.13043)). The masking formulation builds on [Masked Optimal Transport](https://www.youweiluo.top/Papers/MOT_CVPR2023.pdf) by Luo and Ren.

## License

The code is distributed under the [MIT License](LICENSE). Obtain each dataset and any third-party checkpoints under their respective terms.

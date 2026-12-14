# CMOT · Continuous Masked Optimal Transport for Gaze Estimation

## Overview

CMOT adapts a gaze predictor across datasets. It uses overlapping regions on the viewing sphere to match source and target features, then learns a residual correction from the transported gaze labels.

## Implementation

CMOT uses Python 3.10+, PyTorch, NumPy and Pillow. We recommend CUDA for the full benchmark.

```bash
python -m pip install -r requirements.txt
```

## Datasets

We use ETH-XGaze and Gaze360 as source datasets and MPIIFaceGaze and EYEDIAP as target datasets. For background on data preparation, see [Appearance-Based Gaze Estimation With Deep Learning: A Review and Benchmark](https://arxiv.org/abs/2104.12668).

## Train and test

Split the target image annotations once per dataset. Use the same target manifests across source domains, backbones and training seeds. Extract features for both domains with the same source-trained ResNet-18 or ResNet-50 and keep the backbone frozen during adaptation.

```text
Data preparation and feature extraction
|-- split_data.py   Shuffle target image annotations and write three manifests
|-- images.py       Train a source encoder and extract ResNet features

Target adaptation
|-- data.py         Load features and gaze labels
|-- cmot.py         Construct continuous masks and solve optimal transport
|-- adapt.py        Fit the gaze predictor and select its parameters

Evaluation
|-- evaluate.py     Measure mean angular error on the test split
|-- benchmark.py    Run all four transfers across five seeds
```

The split follows the sample-level protocol in GLSGE. Pool the participant annotations and shuffle with a fixed seed (default 0). Assign the first tenth to unlabeled adaptation, the next tenth to labeled validation and all remaining samples to testing. Validation labels guide model selection and calibration. Testing reports mean angular error in degrees.

The splitter accepts participant annotations or a CSV with image paths, yaw and pitch in radians. It writes image lists without copying the images. A new split can differ from historical benchmark partitions.

Run `python split_data.py --help` for input options. Use `images.py pretrain`, `images.py extract`, `adapt.py` and `evaluate.py` in that order.

## Acknowledgments

The frozen-feature workflow and dataset conventions follow [GLSGE](https://github.com/Hao-Ran-Yang/GLSGE) by Yang, Chen and Ren ([NeurIPS 2025](https://arxiv.org/abs/2505.13043)). The masking formulation builds on [Masked Optimal Transport](https://www.youweiluo.top/Papers/MOT_CVPR2023.pdf) by Luo and Ren.

## License

The code is distributed under the [MIT License](LICENSE). Obtain each dataset and any third-party checkpoints under their respective terms.

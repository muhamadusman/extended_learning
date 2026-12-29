<div align="center">

# Extended Learning

**Training an image classifier with a larger, related dataset instead of pretrained weights**

[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)
[![TensorFlow 1.4](https://img.shields.io/badge/TensorFlow-1.4-ff6f00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras 2.1.5](https://img.shields.io/badge/Keras-2.1.5-d00000?logo=keras&logoColor=white)](https://keras.io/)

[Overview](#overview) · [How it works](#how-it-works) · [Getting started](#getting-started) · [Configuration](#configuration) · [Citation](#citation)

</div>

## Overview

Medical image classifiers often start from pretrained weights because the target dataset is small. Extended learning takes another route: it adds a branch for a larger, related dataset and trains one encoder on both datasets from scratch.

This repository demonstrates the method on chest x-rays. A ResNet50 encoder is trained on the CDI and Pneumonia datasets together, with a separate classification output for each.

<p align="center">
  <img src="images/extended_learning_architecture.png" width="850" alt="Extended learning architecture. Pneumonia and CDI chest x-ray data enter a shared input layer and encoder, without pretrained weights. The encoder feeds two classification branches, one for the Pneumonia data and one for the CDI data.">
</p>

## How it works

1. Each training step loads one batch of CDI images and one batch of Pneumonia images.
2. Both batches pass through the same ResNet50 encoder, which starts from random weights (`weights=None`).
3. The two sets of features are concatenated and passed through shared dense layers.
4. Two softmax outputs, `CDI` and `Pneumonia`, classify the images. Their losses have equal weight.

## Getting started

### Install

TensorFlow 1.4 needs an older Python version, such as 3.6.

```bash
git clone https://github.com/muhamadusman/extended_learning.git
cd extended_learning
pip install tensorflow==1.4 keras==2.1.5 scikit-learn==0.22.2 matplotlib==3.0.3 opencv-python numpy pandas h5py pydot
```

Plotting the model architecture also requires [Graphviz](https://graphviz.org/download/).

### Prepare the data

The datasets are not included. Each one needs a `Train.csv` and a `Test.csv` with these columns:

| Column | Contents |
| --- | --- |
| `FileName` | Path to the image |
| `Label` | Integer class label: starting at 0 for CDI and at 1 for Pneumonia |
| `ClassName` | Name of the class |

Place the CDI files in `Data/data_files/`. For the Pneumonia files, change `train_data_path2` and `Validate_data_path2` in `main.py` to your own paths.

### Train

```bash
python main.py
```

Weights are saved in `Saved_Model/`, and the architecture plot and learning curves in `Saved_Images/`.

## Configuration

Change these values at the top of `main.py`:

| Parameter | Default | Description |
| --- | --- | --- |
| `num_class` | 4 | Number of classes in each output. Also change the `4` in `preprocessing` and `preprocessing2` |
| `epochs` | 20 | Number of training epochs |
| `batch_size` | 8 | Images per batch from each dataset |
| `ImgSize` | 224 | Image width and height in pixels |
| `learn` | 0.001 | Learning rate |

## Citation

If you use this code in your research, please cite this repository:

```bibtex
@software{usmanakbar2024extended,
  title  = {Extended Learning},
  author = {Usman Akbar, Muhammad},
  year   = {2024},
  url    = {https://github.com/muhamadusman/extended_learning}
}
```

## License

Released under the [Apache License 2.0](LICENSE).

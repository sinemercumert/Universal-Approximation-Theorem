# Universal Approximation Theorem: Constructive vs. Trained Networks

An empirical implementation and evaluation of the **Universal Approximation Theorem** for continuous, real-valued functions of a single real variable $f: \mathbb{R} \to \mathbb{R}$.

## Overview

This repository demonstrates how a single-hidden-layer neural network can approximate an arbitrary continuous function without gradient-based training, and compares its accuracy and parameter efficiency against a standard trained network:

1. **Constructive Bump Network:** Explicitly computes weights and biases using pairs of steep sigmoid step functions to form localized "bump" intervals across the domain.
2. **Trained MLP Baseline:** Uses `scikit-learn`'s `MLPRegressor` (L-BFGS solver) with identical hidden layer widths to compare approximation error (`avg` and `max` deviation) and architectural scaling.

## Reference

* **Nielsen, M. A. (2015 / 2019).** *Neural Networks and Deep Learning*, **Chapter 4**: *"A visual proof that neural nets can compute any function"*. Determination Press.

## Usage

```bash
pip install numpy scipy scikit-learn matplotlib
python main.py

Running the script prints error metrics across varying network widths ($N$) and outputs a visual comparison plot (approximations.png).

Note: Code structuring and implementation assisted by Claude.
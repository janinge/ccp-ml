## Dependencies
```bash
pip install numpy pandas matplotlib seaborn rasterio scikit-learn torch tqdm
```
# Datasets
Can be installed from the data slide on Solafunes competition site, both the training and the evaluation data consist of 17gb of data each.

# Authentication Tokens For Model Downloads

The notebook uses a pretrained model from Prior Labs. To be able to run the
notebook end-to-end, a auth token must first be defined:

```bash
# TabPFN: easiest path is to accept the license at https://ux.priorlabs.ai/
# then copy your token and export it:
export TABPFN_TOKEN="..."
```

With `TABPFN_TOKEN` set, the notebook can fetch pretrained checkpoints without interactive prompts.

## How To Run
Open the notebook and run all cells in order. The notebook is
structured as follows

- EDA
- Feature Engineering NDVI, NDBI, VIIRS extraction (group)
- Personal implementations
- Model Selection
- Submission file creation

# Output
Running the full notebook produces `submission_final.csv` containing
predicted construction costs for the evaluation set.

# Competition overview
# Construction-cost prediction:
This task focuses on predicting construction cost per square meter using a combination of economic data and sattelite data.
The goal of the project is to create a machine learning model that can estimate costs accurately given new economic data and satelite images. The datasets include information about GDP, inflation, infrastructure access (airports and highways), environmental risks, as well as satelite data from sources like sentinel-2 and VIIRS. These images gives information about land use, developments, vegetation and activity levels, all giving inside to how the landscape looks.

# Julian's implementation of ImpliSat
This implementation adapts ImpliSat which is a framework for compressing Sentinel-2 multispectral satellite images using Implicit Neural Representations (INR). The core idea is to train a small neural network to map spatial coordinates (x, y) to pixel values, compressing the image into network weights. The key contribution is a hypernetwork-based Fourier modulation technique that conditions the backbone's weights on band resolution (η ∈ {10, 20, 60}) and band identity (ψ), ensuring each spectral band is represented with frequency characteristics appropriate to its GSD.

Rather than using ImpliSat for compression, we adapted it here as a scene complexity feature extractor. We fit a 4×4 patch grid across each image and a per-patch PSNR is computed, yielding mean, std, min and max per band across three GSD tiers (B2, B5, B1), 12 features per location. The hypothesis is that scenes that are harder to compress are more spatially complex, and that this complexity correlates with construction costs. Features are computed at the location level (125 locations rather than 1024 observations, where only the last observation is used for each location). Due to CPU constraints the architecture is reduced from the paper's n=256, m=32 and 10,000 iterations to n=32, m=8 and 50 iterations.

# What was also attempted
My initial approach was to use the trained weight vectors (W_alpha, W_beta) as scene embeddings and reduce them via dimensionality reduction like PCA. This failed, or the PCA explained only 14.1% of the variance, which is not really informative. I believe this happened because the noise from initialization dominated the learned scene features, which was likely caused by the smaller architecture implementation. Therefore I decided to abandon this in favour of the PSNR approach. Given more time and more computational power this could potentially have been a better approach.

# Endre's NAM implementation

This project implements a Neural Additive Model (NAM) for regression, where the prediction is expressed as a sum of neural networks for each feature. Each input feature is modeled by a small neural network, allowing the model to capture non-linear relationships while maintaining interpretability.

Each feature is passed through a two-layer MLP with 64 hidden units and ReLU activations. The final prediction is obtained by summing all neural networks with a global bias term.

The model is trained using Adam optimizer with mean squared error loss, using mini-batches over multiple epochs. Hyperparameters are tuned using 5-fold cross-validation, with the best model selected based on RMSLE.

Experiments with exponential units (EXU) resulted in unstable training, so the final model uses ReLU activations for more stable and consistent performance.

# Jan Inge's TabPFN implementation

TabPFN is structurally different from every other model in this notebook. Rather than estimating parameters from the training rows, it is a transformer that has already been pretrained, once and in advance, on a very large collection of synthetic tabular tasks. At prediction time the entire training set is concatenated with the test rows and passed through the network in a single forward pass, with attention serving as the mechanism that conditions test predictions on the training examples in context. There is no per-task fitting step. The cell included here runs on the ImpliSat feature set (numeric + categorical columns plus the NDVI / NDBI / VIIRS group features and the INR PSNR grid features) and is scored under the same 5-fold CV RMSLE and Pearson R protocol as the other models, so its number sits on a comparable axis to the rest of the notebook. The first run downloads the v2 checkpoint, which is why the `TABPFN_TOKEN` setup above is useful. Without it the cell will fail to fetch weights (since the prompting doesn't work properly inside Jupyter notebooks).

The cell is deliberately a single configuration on a single feature view, included to illustrate a zero-tuning reference point inside this notebook. On this dataset TabPFN tends to reach roughly the same performance band as well-tuned tree ensembles without any tuning of its own, but it is sensitive to the *shape* of its input rather than just to its content. High-dimensional raw embeddings consume the finite attention context and degrade performance; PCA-reduced or cluster-summarized variants of the same embeddings recover most of the lost ground. Mixed numeric–categorical input handled by the v2 preprocessor consistently beats flattening categoricals into one-hot indicators. The feature set used here (ImpliSat scene-complexity merged to Solafune tabular data) is small enough that one forward pass over the combined train + test rows runs in a reasonable time on a single GPU, and light enough in dimensionality that the attention context is not wasted on uninformative columns.

What is more interesting with TabPFN than the single number reported here is the *shape* of feature set it does well on. TabPFN never manages to clearly beat the other models on a "sane" selection of features, but it did surprisingly well on unusual combinations that the tree ensembles and NAM failed to exploit (inputs whose useful signal is spread more thinly across many weakly informative columns, rather than concentrated in a few strong columns). These experiments are too slow to bundle into this notebook and are reported separately, with static renderings of the runs and their CV summaries published at [https://janinge.github.io/ccp-ml/](https://janinge.github.io/ccp-ml/).


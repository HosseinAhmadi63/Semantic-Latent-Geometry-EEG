# Executable implementation contract

This document records the exact choices used to turn the article and supplement into a deterministic program. Published values are never overwritten by reproduced values.

## Data unit and folds

The cited OpenNeuro snapshot contains 12 participants and 15 recording sessions. The outer evaluation therefore has 12 participant folds. Sessions `12_1/12_2`, `14_1/14_2`, and `15_1/15_2` are always held out together. Metrics are calculated from held-out windows and reported separately for all 15 subject-session records to match Tables S1–S4.

The inner validation unit is a complete participant. For outer fold index `i`, one remaining participant is selected by deterministic rotation. No participant, trial, or overlapping window crosses optimizer-training, validation, or test partitions.

## Events and windows

The parser removes the dataset stream suffix, whitespace, and optional leading marker text. It accepts the normal `Perceptiona_*` and `Imagination_a_*` auditory labels and the observed `Perceptionaudio_a_*` and `Imagination_audio_a_*` variants. Cue, mask, impedance, and baseline annotations are excluded.

Continuous curated FIF data are resampled to 128 Hz and low-pass filtered at 45 Hz. Epochs use half-open sample slices:

| Modality | Perception | Imagination | Perception windows | Imagination windows |
|---|---:|---:|---:|---:|
| Pictorial | 3 s | 4 s | 5 | 7 |
| Orthographic | 3 s | 4 s | 5 | 7 |
| Audio | 2 s | 4 s | 3 | 7 |

Windows are 128 samples with a 64-sample hop. Channel means and standard deviations are fit on optimizer-training windows within each fold. Gaussian noise with standard deviation `0.01` is sampled only while optimizing on those windows.

## Autoencoder

The public pipeline passes `[batch, 128 samples, 124 channels]`; the encoder transposes it internally to channels-first form. It applies Conv1d layers with 64 and 128 channels, kernel 3, same padding, ReLU, LayerNorm, linear projection, sinusoidal position encoding, and two post-normalized Transformer encoder layers with eight heads, width 128, FFN width 256, and dropout 0.1.

The symmetric decoder applies two Transformer layers, a width-128 projection, ConvTranspose1d layers with 128 and 64 channels, LayerNorm, and a linear Conv1d output to 124 channels. It minimizes MSE with Adam at `1e-4`, ReduceLROnPlateau, and early stopping. A new autoencoder is initialized in every outer fold.

The article reports an example stopping point at epoch 302 of a 350-epoch budget but does not state patience. The fixed executable values are `max_epochs: 350`, early-stopping patience 50, scheduler patience 10, scheduler factor 0.5, and minimum learning rate `1e-7`.

## Phase classifier

The Transformer encoder returns a `128 × 128` latent map. The modality-specific classifier consumes this map as one image channel. Its four blocks use 64, 128, 256, and 512 3×3 convolutions, batch normalization, ReLU, and spatial reduction. A spatial-attention gate uses channel mean/max maps and a 7×7 convolution. Global average pooling, dropout 0.5, and one logit complete the head.

Training uses weighted binary cross-entropy, Adam at `1e-3`, weight decay `1e-4`, validation balanced accuracy, and early stopping. Validation predictions select a deterministic Youden-J threshold. The primary result is held-out window balanced accuracy. A sensitivity analysis averages window probabilities within each homogeneous trial-phase event before applying the same threshold.

## Concept transfer

Training a binary phase classifier on perception alone or imagination alone produces a one-class target. The cross-phase diagnostic is therefore defined as three-class concept decoding: flower, penguin, and guitar are learned in perception and tested in imagination, then learned in imagination and tested in perception.

## Geometry

Geometry uses the temporal mean of every latent map followed by window-wise ℓ2 normalization. Pearson correlations are calculated across held-out windows, separately by subject-session, phase, and modality.

Greedy pruning traverses features `0…127`. A candidate is retained only when its absolute correlation with every previously retained feature is less than or equal to `τ`. Constant features receive zero off-diagonal correlation. Thresholds are `0.15, 0.25, …, 0.85`.

`K(τ)=|S(τ)|/128`. Modality SSI is the trapezoidal area of `K_imagination−K_perception` on the unnormalized threshold axis. Overall SSI is the arithmetic mean of three modality SSI values. Global meanKR is the mean K across phase, modality, and threshold.

For CMO, the stable set for a modality is `S_perception ∩ S_imagination` at the same threshold. Pairwise modality overlap is the Jaccard coefficient of stable sets. An empty–empty comparison is 1.

## Statistics

The paper-compatible analysis repeats questionnaire scores for second sessions, excludes participants 13 and 16, and uses 13 session rows. This reproduces the unit used by Supplementary Table S5. The statistically independent sensitivity analysis averages sessions first and uses 10 participants.

Exports include Pearson, Spearman, Kendall τb, BCa bootstrap intervals, permutation p-values, partial correlations controlling meanKR and the other questionnaire, BH FDR, correlations after 5% Winsorization of performance values, skipped correlations, rank regressions, and the stated mixed-effects model at `τ=.35`.

## Published baselines

The comparator rows in Supplementary Tables S1–S3 are literature reference values derived from the STCapsNet evaluation, whose epoch lengths and cross-validation differ from this article’s 1 s participant-level LOSO workflow. They are stored in `results/publication/source/published_baselines.csv`. The nine local implementations create a separate fair common-protocol benchmark.

## Fold-local latent coordinates

Every LOSO fold initializes a new encoder, so feature axes are not aligned across folds. Geometry is computed within held-out fold space and only scalar summaries are pooled. The t-SNE input is generated by one configured fold encoder for every subject-session, yielding a single valid coordinate system without pooling vectors from independently trained encoders.

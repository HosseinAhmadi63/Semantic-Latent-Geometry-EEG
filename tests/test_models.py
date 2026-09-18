import numpy as np
import torch
from torch import nn

from slg_eeg.baselines import BASELINE_NAMES, DynamicRoutingCapsules, build_baseline
from slg_eeg.models import (
    DualCNNTransformerAutoencoder,
    LatentPhaseClassifier,
    SelfAttentionBlock,
    SinusoidalPositionalEncoding,
    build_autoencoder,
    build_phase_classifier,
)
from slg_eeg.training import (
    extract_latent,
    load_checkpoint,
    predict_probabilities,
    reconstruct,
    train_autoencoder,
    train_classifier,
)


class MappingDataset:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"eeg": torch.as_tensor(self.values[index], dtype=torch.float32)}


def test_positional_encoding_is_deterministic() -> None:
    layer = SinusoidalPositionalEncoding(d_model=7, max_len=16)
    inputs = torch.zeros(2, 8, 7)
    first = layer(inputs)
    second = layer(inputs)
    assert first.shape == inputs.shape
    assert torch.equal(first, second)
    assert not torch.equal(first[:, 0], first[:, 1])


def test_autoencoder_shape_gradient_and_semantic_vectors() -> None:
    model = DualCNNTransformerAutoencoder(
        input_channels=3,
        window_size=16,
        conv_filters=(8, 16),
        d_model=16,
        heads=4,
        encoder_layers=1,
        decoder_layers=1,
        ffn_dim=32,
        dropout=0.0,
    )
    inputs = torch.randn(2, 16, 3, requires_grad=True)
    reconstructed, latent = model(inputs, return_latent=True)
    vectors = model.semantic_vectors(inputs)
    assert reconstructed.shape == inputs.shape
    assert latent.shape == (2, 16, 16)
    assert vectors.shape == (2, 16)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(2), atol=1e-5)
    reconstructed.mean().backward()
    assert inputs.grad is not None
    assert all(isinstance(block, SelfAttentionBlock) for block in model.transformer_decoder)
    assert not any(isinstance(module, nn.TransformerDecoderLayer) for module in model.modules())
    assert model.output_layer.kernel_size == (3,)


def test_autoencoder_and_classifier_builders_follow_config() -> None:
    config = {
        "dataset": {"expected_eeg_channels": 3},
        "preprocessing": {"sampling_rate_hz": 16, "window_seconds": 1},
        "encoder": {
            "conv_filters": [8, 16],
            "d_model": 16,
            "heads": 4,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "ffn_dim": 32,
            "dropout": 0.0,
        },
        "decoder": {
            "filters": [4, 8, 16, 32],
            "attention_kernel_size": 3,
            "dropout": 0.0,
        },
    }
    autoencoder = build_autoencoder(config)
    classifier = build_phase_classifier(config)
    inputs = torch.randn(2, 16, 3)
    latent = autoencoder.encode(inputs)
    assert latent.shape == (2, 16, 16)
    assert classifier(latent).shape == (2, 1)
    assert classifier.spatial_attention.convolution.kernel_size == (3, 3)


def test_phase_classifier_uses_full_latent_map() -> None:
    model = LatentPhaseClassifier(
        filters=(4, 8, 16, 32),
        attention_kernel_size=3,
        dropout=0.0,
    )
    inputs = torch.randn(3, 16, 16)
    logits = model(inputs)
    probabilities = model.probabilities(inputs)
    assert logits.shape == (3, 1)
    assert probabilities.shape == (3,)
    assert torch.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_all_nine_baselines_accept_time_channels_and_channels_time() -> None:
    inputs = torch.randn(2, 32, 8)
    assert len(BASELINE_NAMES) == 9
    for name in BASELINE_NAMES:
        model = build_baseline(name, input_channels=8, samples=32, config={"dropout": 0.0})
        model.eval()
        forward = model(inputs)
        transposed = model(inputs.transpose(1, 2))
        assert forward.shape == (2, 1)
        assert transposed.shape == (2, 1)
        assert torch.isfinite(forward).all()


def test_capsule_routing_shape_and_gradient() -> None:
    layer = DynamicRoutingCapsules(6, 4, 3, 5, routing_iterations=2)
    inputs = torch.randn(2, 6, 4, requires_grad=True)
    output = layer(inputs)
    assert output.shape == (2, 3, 5)
    output.sum().backward()
    assert inputs.grad is not None


def test_training_feature_extraction_and_checkpoint(tmp_path) -> None:
    generator = np.random.default_rng(7)
    windows = generator.normal(size=(12, 16, 3)).astype(np.float32)
    autoencoder = DualCNNTransformerAutoencoder(
        input_channels=3,
        window_size=16,
        conv_filters=(4, 8),
        d_model=8,
        heads=2,
        encoder_layers=1,
        decoder_layers=1,
        ffn_dim=16,
        dropout=0.0,
    )
    autoencoder_path = tmp_path / "autoencoder.pt"
    history = train_autoencoder(
        autoencoder,
        MappingDataset(windows[:8]),
        MappingDataset(windows[8:]),
        config={
            "device": "cpu",
            "encoder": {
                "batch_size": 4,
                "max_epochs": 1,
                "early_stopping_patience": 1,
                "num_workers": 0,
            },
        },
        checkpoint_path=autoencoder_path,
    )
    assert history["epochs_ran"] == 1
    assert autoencoder_path.exists()
    features = extract_latent(autoencoder, windows, batch_size=4, device="cpu")
    reconstructed = reconstruct(autoencoder, windows, batch_size=4, device="cpu")
    assert features["latent_maps"].shape == (12, 16, 8)
    assert features["semantic_vectors"].shape == (12, 8)
    assert reconstructed.shape == windows.shape
    assert np.allclose(np.linalg.norm(features["semantic_vectors"], axis=1), 1.0, atol=1e-5)
    classifier = LatentPhaseClassifier(filters=(2, 4, 8, 16), attention_kernel_size=3, dropout=0.0)
    labels = np.asarray([0, 1] * 6, dtype=np.int64)
    classifier_path = tmp_path / "classifier.pt"
    classifier_history = train_classifier(
        classifier,
        features["latent_maps"][:8],
        labels[:8],
        features["latent_maps"][8:],
        labels[8:],
        config={
            "device": "cpu",
            "decoder": {
                "batch_size": 4,
                "max_epochs": 2,
                "early_stopping_patience": 2,
                "num_workers": 0,
            },
        },
        checkpoint_path=classifier_path,
    )
    prediction = predict_probabilities(classifier, features["latent_maps"], device="cpu")
    assert classifier_history["epochs_ran"] == 2
    assert classifier_history["best_epoch"] == int(
        np.argmax(classifier_history["validation_balanced_accuracy"])
    )
    assert classifier_history["best_validation_balanced_accuracy"] == max(
        classifier_history["validation_balanced_accuracy"]
    )
    assert 0.0 <= classifier_history["decision_threshold"] <= 1.0
    assert prediction["probabilities"].shape == (12,)
    restored = LatentPhaseClassifier(filters=(2, 4, 8, 16), attention_kernel_size=3, dropout=0.0)
    payload = load_checkpoint(classifier_path, restored)
    assert payload["epoch"] == classifier_history["best_epoch"]
    restored_prediction = predict_probabilities(restored, features["latent_maps"], device="cpu")
    assert np.allclose(prediction["probabilities"], restored_prediction["probabilities"])

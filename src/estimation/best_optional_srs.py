"""Best-sized backbone with the V3 optional-SRS observation contract."""

import copy

import torch

from estimation.channel_model import SISOChannelEstimator
from estimation.history_channel_model import HistoryChannelEstimator


class BestOptionalSRS(HistoryChannelEstimator):
    """Retain best's GroupNorm/SiLU blocks, head and Doppler conditioning.

    Inputs/outputs follow V3, including shared noisy-DMRS RMS normalization.
    Sparse measured SRS is gated by mask. Warm-start is intentionally not
    prediction-equivalent: interpolated SRS, SNR and age features are removed.
    """

    def __init__(self, best: SISOChannelEstimator):
        if not isinstance(best, SISOChannelEstimator) or best.input_contract != "lte_h5_v2" or not best.use_film:
            raise ValueError("Expected the original FiLM lte_h5_v2 best backbone.")
        channels, blocks = best.stem.out_channels, len(best.blocks)
        super().__init__(channels, blocks)
        self.blocks = copy.deepcopy(best.blocks)
        self.head = copy.deepcopy(best.head)
        with torch.no_grad():
            self.stem.weight.zero_()
            self.stem.bias.copy_(best.stem.bias)
            for new, old in ((0, 0), (1, 1), (4, 2), (5, 3), (9, 5)):
                self.stem.weight[:, new].copy_(best.stem.weight[:, old])
            self.film_generator.weight.zero_()
            context_index = best._context_indices.index(best.feature_spec.index("doppler_norm"))
            for index, generator in enumerate(best.film_generators):
                section = slice(index * 2 * channels, (index + 1) * 2 * channels)
                self.film_generator.bias[section].copy_(generator.bias)
                self.film_generator.weight[section, 2].copy_(generator.weight[:, context_index])


def load_best_optional(path):
    """Load this architecture strictly, refusing compact V3 checkpoints."""
    from estimation.channel_ops import build_model_from_checkpoint
    from estimation.srs_history import CONTRACT_FINGERPRINT
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_variant") != "best_optional_srs" or checkpoint.get("contract_fingerprint") != CONTRACT_FINGERPRINT:
        raise ValueError("Expected best_optional_srs with current V3 contract.")
    backbone, _ = build_model_from_checkpoint(checkpoint["backbone_checkpoint"])
    model = BestOptionalSRS(backbone)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()

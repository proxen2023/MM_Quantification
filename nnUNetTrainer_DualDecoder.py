"""
Shared-encoder dual-decoder nnU-Net v2 trainer for optic disc, PPA, DCA and advanced atrophy segmentation.

Architecture
------------
Shared encoder
    |
    +-- Other-class decoder:
    |       background + all non-DCA classes (including optic disc, PPA, advanced atrophy)
    |
    +-- DCA decoder:
            non-DCA versus DCA

DCA label
---------
DCA_LABEL = 4 #default setting. You can set your DCA label in Line 1109

Probability factorization
-------------------------
Let:

    p_dca = P(DCA)
    p_other(c) = P(c | non-DCA)

Then:

    P(DCA) = p_dca
    P(c) = (1 - p_dca) * p_other(c)

The decoder outputs are fused into standard multiclass logits.
Therefore, standard nnU-Net validation and inference remain usable.

Loss
----
L_total =
    L_Dice_multiclass
    + L_CE_multiclass
    + lambda_DCA * (
        DCA_Dice
        + boundary_BCE_weight * weighted_DCA_BCE
    )

Default settings
Ablation experiment with boundary BCE disabled entirely:
----------------
DCA label = 4
lambda_DCA = 0.25
DCA Dice weight = 1.0
DCA weighted BCE coefficient = 0.1
Full-resolution boundary radius = 8 pixels
Boundary pixel weight = 0.3

Important
---------
1. This trainer requires mutually exclusive integer label maps.
2. This implementation supports 2D nnU-Net configurations.
3. It requires a network exposing encoder, decoder and
   decoder.seg_layers.
4. Standard nnU-Net deep supervision is retained.
5. Deep supervision is synchronized between both decoders.

How to use
----------
1. Clone the official nnU-Net repository and copy this file into your nnU-Net project directory "nnUNet/nnunetv2/training/nnUNetTrainer".
2. Prepare your dataset and set DCA_LABEL to the integer label value of your DCA class.
3. In your nnU-Net project directory, run:
   nnUNetv2_train dataset_id 2d all -tr nnUNetTrainer_DualDecoder --npz 
"""

from copy import deepcopy
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.loss.compound_losses import (
    DC_and_CE_loss,
)
from nnunetv2.training.loss.deep_supervision import (
    DeepSupervisionWrapper,
)
from nnunetv2.training.loss.dice import (
    MemoryEfficientSoftDiceLoss,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import (
    nnUNetTrainer,
)
from nnunetv2.utilities.helpers import (
    set_default_inductor_cache_dir,
)


# ============================================================
# Target utilities
# ============================================================

def normalize_segmentation_target(
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Normalize a label-map target to [B, 1, H, W].

    Supported input shapes:
        [B, H, W]
        [B, 1, H, W]
    """

    if target.ndim == 3:
        target = target.unsqueeze(1)

    if target.ndim != 4:
        raise ValueError(
            "Expected a target with shape [B, H, W] or "
            f"[B, 1, H, W], but received {tuple(target.shape)}."
        )

    if target.shape[1] != 1:
        raise ValueError(
            "The dual-decoder trainer requires a mutually "
            "exclusive single-channel integer label map, but "
            f"received {target.shape[1]} target channels."
        )

    return target


def create_dca_target(
    target: torch.Tensor,
    dca_label: int,
) -> torch.Tensor:
    """
    Convert a multiclass target into a binary DCA target.
    """

    target = normalize_segmentation_target(
        target
    )

    return (
        target == dca_label
    ).to(dtype=torch.float32)


def create_valid_mask(
    target: torch.Tensor,
    ignore_label: Optional[int],
) -> torch.Tensor:
    """
    Create a float valid-pixel mask.
    """

    target = normalize_segmentation_target(
        target
    )

    if ignore_label is None:
        return torch.ones_like(
            target,
            dtype=torch.float32,
        )

    return (
        target != ignore_label
    ).to(dtype=torch.float32)


# ============================================================
# DCA loss functions
# ============================================================

def binary_soft_dice_loss(
    binary_logit: torch.Tensor,
    binary_target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """
    Calculate batch-level binary soft Dice loss.
    """

    probability = torch.sigmoid(
        binary_logit
    )

    binary_target = binary_target.to(
        device=probability.device,
        dtype=probability.dtype,
    )

    if valid_mask is None:
        valid_mask = torch.ones_like(
            binary_target,
            dtype=probability.dtype,
        )
    else:
        valid_mask = valid_mask.to(
            device=probability.device,
            dtype=probability.dtype,
        )

    probability = (
        probability * valid_mask
    )

    binary_target = (
        binary_target * valid_mask
    )

    intersection = torch.sum(
        probability * binary_target
    )

    denominator = (
        torch.sum(probability)
        + torch.sum(binary_target)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1.0 - dice


def create_boundary_band(
    binary_target: torch.Tensor,
    boundary_width: int,
) -> torch.Tensor:
    """
    Create a DCA boundary band using dilation minus erosion.
    """

    if boundary_width < 1:
        raise ValueError(
            "boundary_width must be at least 1."
        )

    binary_target = binary_target.float()

    kernel_size = (
        2 * boundary_width + 1
    )

    dilated = F.max_pool2d(
        binary_target,
        kernel_size=kernel_size,
        stride=1,
        padding=boundary_width,
    )

    eroded = (
        1.0
        - F.max_pool2d(
            1.0 - binary_target,
            kernel_size=kernel_size,
            stride=1,
            padding=boundary_width,
        )
    ).clamp(
        min=0.0,
        max=1.0,
    )

    return (
        dilated - eroded
    ).clamp(
        min=0.0,
        max=1.0,
    )


def boundary_weighted_bce_loss(
    binary_logit: torch.Tensor,
    binary_target: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    boundary_width: int,
    boundary_pixel_weight: float,
) -> torch.Tensor:
    """
    Calculate binary BCE with a separate weight for DCA boundary
    pixels.

    boundary_pixel_weight < 1:
        Down-weight boundary pixels.

    boundary_pixel_weight = 1:
        Ordinary valid-mask-normalized BCE.

    boundary_pixel_weight > 1:
        Up-weight boundary pixels.
    """

    if boundary_pixel_weight <= 0:
        raise ValueError(
            "boundary_pixel_weight must be greater than zero."
        )

    binary_target = binary_target.to(
        device=binary_logit.device,
        dtype=binary_logit.dtype,
    )

    boundary_band = create_boundary_band(
        binary_target=binary_target,
        boundary_width=boundary_width,
    )

    pixel_weight = (
        1.0
        + boundary_band
        * (boundary_pixel_weight - 1.0)
    )

    if valid_mask is not None:
        valid_mask = valid_mask.to(
            device=binary_logit.device,
            dtype=binary_logit.dtype,
        )

        pixel_weight = (
            pixel_weight * valid_mask
        )

    pixel_loss = (
        F.binary_cross_entropy_with_logits(
            binary_logit,
            binary_target,
            reduction="none",
        )
    )

    numerator = torch.sum(
        pixel_loss * pixel_weight
    )

    denominator = torch.sum(
        pixel_weight
    ).clamp_min(1.0)

    return numerator / denominator


# ============================================================
# Decoder utilities
# ============================================================

def replace_segmentation_layer(
    old_layer: nn.Module,
    number_of_output_channels: int,
) -> nn.Module:
    """
    Replace one decoder segmentation convolution while retaining
    its original convolution settings.
    """

    if not isinstance(
        old_layer,
        (nn.Conv2d, nn.Conv3d),
    ):
        raise TypeError(
            "Expected decoder.seg_layers entries to be Conv2d "
            "or Conv3d, but received "
            f"{type(old_layer).__name__}."
        )

    convolution_class = type(
        old_layer
    )

    new_layer = convolution_class(
        in_channels=old_layer.in_channels,
        out_channels=number_of_output_channels,
        kernel_size=old_layer.kernel_size,
        stride=old_layer.stride,
        padding=old_layer.padding,
        dilation=old_layer.dilation,
        groups=old_layer.groups,
        bias=old_layer.bias is not None,
        padding_mode=old_layer.padding_mode,
    )

    return new_layer


def replace_decoder_segmentation_layers(
    decoder: nn.Module,
    number_of_output_channels: int,
) -> None:
    """
    Replace every deep-supervision segmentation head in a decoder.
    """

    if not hasattr(
        decoder,
        "seg_layers",
    ):
        raise AttributeError(
            "The decoder does not expose 'seg_layers'."
        )

    old_segmentation_layers = (
        decoder.seg_layers
    )

    if not isinstance(
        old_segmentation_layers,
        nn.ModuleList,
    ):
        raise TypeError(
            "decoder.seg_layers must be nn.ModuleList, but "
            f"received {type(old_segmentation_layers).__name__}."
        )

    decoder.seg_layers = nn.ModuleList(
        [
            replace_segmentation_layer(
                old_layer=layer,
                number_of_output_channels=(
                    number_of_output_channels
                ),
            )
            for layer in old_segmentation_layers
        ]
    )


def initialize_segmentation_layers(
    decoder: nn.Module,
) -> None:
    """
    Initialize newly created decoder segmentation heads.
    """

    for layer in decoder.seg_layers:
        nn.init.normal_(
            layer.weight,
            mean=0.0,
            std=0.01,
        )

        if layer.bias is not None:
            nn.init.constant_(
                layer.bias,
                0.0,
            )


# ============================================================
# Shared-encoder dual-decoder network
# ============================================================

class SharedEncoderDualDecoderDCA(nn.Module):
    """
    Shared encoder with two independent task-specific decoders.

    The other-class decoder produces C - 1 channels.
    The DCA decoder produces two channels:

        channel 0: non-DCA
        channel 1: DCA

    Outputs are fused into standard C-channel logits.
    """

    def __init__(
        self,
        base_network: nn.Module,
        number_of_classes: int,
        dca_label: int,
    ):
        super().__init__()

        if number_of_classes < 3:
            raise ValueError(
                "The dual-decoder model requires at least three "
                "classes including background."
            )

        if not (
            0
            < dca_label
            < number_of_classes
        ):
            raise ValueError(
                f"DCA label {dca_label} must be greater than 0 "
                f"and smaller than {number_of_classes}."
            )

        if not hasattr(
            base_network,
            "encoder",
        ):
            raise AttributeError(
                "The base network does not expose an encoder."
            )

        if not hasattr(
            base_network,
            "decoder",
        ):
            raise AttributeError(
                "The base network does not expose a decoder."
            )

        if not hasattr(
            base_network.decoder,
            "seg_layers",
        ):
            raise AttributeError(
                "The base-network decoder does not expose "
                "'seg_layers'."
            )

        self.number_of_classes = int(
            number_of_classes
        )

        self.dca_label = int(
            dca_label
        )

        self.non_dca_labels = tuple(
            class_index
            for class_index in range(
                self.number_of_classes
            )
            if class_index != self.dca_label
        )

        # Shared encoder.
        self.encoder = (
            base_network.encoder
        )

        # The original decoder becomes the non-DCA decoder.
        self.other_decoder = (
            base_network.decoder
        )

        # The second decoder has an independent set of parameters.
        self.dca_decoder = deepcopy(
            base_network.decoder
        )

        # Ensure that both decoders refer to the same shared encoder.
        if hasattr(
            self.other_decoder,
            "encoder",
        ):
            self.other_decoder.encoder = (
                self.encoder
            )

        if hasattr(
            self.dca_decoder,
            "encoder",
        ):
            self.dca_decoder.encoder = (
                self.encoder
            )

        replace_decoder_segmentation_layers(
            decoder=self.other_decoder,
            number_of_output_channels=(
                self.number_of_classes - 1
            ),
        )

        replace_decoder_segmentation_layers(
            decoder=self.dca_decoder,
            number_of_output_channels=2,
        )

        initialize_segmentation_layers(
            self.other_decoder
        )

        initialize_segmentation_layers(
            self.dca_decoder
        )

    @property
    def decoder(self) -> nn.Module:
        """
        Compatibility property for nnU-Net components that expect
        the network to expose one attribute named 'decoder'.

        The other-class decoder is returned as the representative
        decoder. The trainer separately synchronizes deep
        supervision between both decoders.
        """

        return self.other_decoder

    @staticmethod
    def _ensure_output_list(
        output: Union[
            torch.Tensor,
            Sequence[torch.Tensor],
        ],
    ) -> Tuple[
        List[torch.Tensor],
        bool,
    ]:
        """
        Convert a decoder output into a list.

        Returns
        -------
        output_list:
            Decoder outputs represented as a list.

        was_sequence:
            Whether the original output was a list or tuple.
        """

        if isinstance(
            output,
            torch.Tensor,
        ):
            return [output], False

        if isinstance(
            output,
            (list, tuple),
        ):
            return list(output), True

        raise TypeError(
            "Decoder output must be a tensor, list, or tuple, "
            f"but received {type(output).__name__}."
        )

    def fuse_logits(
        self,
        other_logits: torch.Tensor,
        dca_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse the conditional non-DCA logits and binary DCA logits.

        Let:

            b = z_DCA - z_nonDCA

        The fused DCA logit is:

            z_fused,DCA =
                b + logsumexp(z_other)

        Therefore:

            softmax(z_fused)[DCA] = sigmoid(b)

        and:

            softmax(z_fused)[c]
                = (1 - sigmoid(b))
                  * softmax(z_other)[c]
        """

        expected_other_channels = (
            self.number_of_classes - 1
        )

        if (
            other_logits.shape[1]
            != expected_other_channels
        ):
            raise ValueError(
                "The other-class decoder produced "
                f"{other_logits.shape[1]} channels, but "
                f"{expected_other_channels} were expected."
            )

        if dca_logits.shape[1] != 2:
            raise ValueError(
                "The DCA decoder must produce exactly two "
                "channels: non-DCA and DCA."
            )

        if (
            other_logits.shape[0]
            != dca_logits.shape[0]
        ):
            raise ValueError(
                "The two decoders produced different batch sizes."
            )

        if (
            other_logits.shape[2:]
            != dca_logits.shape[2:]
        ):
            raise ValueError(
                "The two decoders produced different spatial "
                "output dimensions."
            )

        binary_dca_logit = (
            dca_logits[:, 1:2]
            - dca_logits[:, 0:1]
        )

        other_log_normalizer = (
            torch.logsumexp(
                other_logits,
                dim=1,
                keepdim=True,
            )
        )

        fused_dca_logit = (
            binary_dca_logit
            + other_log_normalizer
        )

        fused_channels = []
        other_channel_index = 0

        for class_index in range(
            self.number_of_classes
        ):
            if (
                class_index
                == self.dca_label
            ):
                fused_channels.append(
                    fused_dca_logit
                )
            else:
                fused_channels.append(
                    other_logits[
                        :,
                        other_channel_index:
                        other_channel_index + 1,
                    ]
                )

                other_channel_index += 1

        return torch.cat(
            fused_channels,
            dim=1,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Union[
        torch.Tensor,
        List[torch.Tensor],
    ]:
        """
        Return standard C-channel nnU-Net logits.
        """

        skips = self.encoder(
            x
        )

        other_output = self.other_decoder(
            skips
        )

        dca_output = self.dca_decoder(
            skips
        )

        (
            other_output_list,
            other_was_sequence,
        ) = self._ensure_output_list(
            other_output
        )

        (
            dca_output_list,
            dca_was_sequence,
        ) = self._ensure_output_list(
            dca_output
        )

        if (
            len(other_output_list)
            != len(dca_output_list)
        ):
            raise RuntimeError(
                "The two decoders returned different numbers of "
                "deep-supervision outputs."
            )

        if (
            other_was_sequence
            != dca_was_sequence
        ):
            raise RuntimeError(
                "The two decoders returned incompatible output "
                "types. Their deep-supervision states may not be "
                "synchronized."
            )

        fused_outputs = [
            self.fuse_logits(
                other_logits=other_scale,
                dca_logits=dca_scale,
            )
            for other_scale, dca_scale in zip(
                other_output_list,
                dca_output_list,
            )
        ]

        if other_was_sequence:
            return fused_outputs

        return fused_outputs[0]


# ============================================================
# Loss for one output resolution
# ============================================================

class DualDecoderDCALoss(nn.Module):
    """
    Standard multiclass nnU-Net loss plus DCA auxiliary loss.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        dca_label: int,
        ignore_label: Optional[int],
        lambda_dca: float = 0.25,
        dca_dice_weight: float = 1.0,
        boundary_bce_weight: float = 0.1,
        full_resolution_boundary_width: int = 8,
        boundary_pixel_weight: float = 0.3,
        reference_patch_size: Optional[
            Sequence[int]
        ] = None,
    ):
        super().__init__()

        if lambda_dca < 0:
            raise ValueError(
                "lambda_dca cannot be negative."
            )

        if dca_dice_weight < 0:
            raise ValueError(
                "dca_dice_weight cannot be negative."
            )

        if boundary_bce_weight < 0:
            raise ValueError(
                "boundary_bce_weight cannot be negative."
            )

        if full_resolution_boundary_width < 1:
            raise ValueError(
                "full_resolution_boundary_width must be at "
                "least 1."
            )

        if boundary_pixel_weight <= 0:
            raise ValueError(
                "boundary_pixel_weight must be greater than zero."
            )

        self.base_loss = base_loss
        self.dca_label = int(
            dca_label
        )

        self.ignore_label = (
            None
            if ignore_label is None
            else int(ignore_label)
        )

        self.lambda_dca = float(
            lambda_dca
        )

        self.dca_dice_weight = float(
            dca_dice_weight
        )

        self.boundary_bce_weight = float(
            boundary_bce_weight
        )

        self.full_resolution_boundary_width = int(
            full_resolution_boundary_width
        )

        self.boundary_pixel_weight = float(
            boundary_pixel_weight
        )

        self.reference_patch_size = (
            None
            if reference_patch_size is None
            else tuple(
                int(value)
                for value in reference_patch_size
            )
        )

    def get_boundary_width(
        self,
        logits: torch.Tensor,
    ) -> int:
        """
        Scale boundary radius according to the current
        deep-supervision output resolution.
        """

        if self.reference_patch_size is None:
            return (
                self.full_resolution_boundary_width
            )

        if len(
            self.reference_patch_size
        ) != 2:
            raise ValueError(
                "reference_patch_size must contain two values."
            )

        if logits.ndim != 4:
            raise ValueError(
                "Expected logits with shape [B, C, H, W], but "
                f"received {tuple(logits.shape)}."
            )

        output_height = float(
            logits.shape[2]
        )

        output_width = float(
            logits.shape[3]
        )

        reference_height = float(
            self.reference_patch_size[0]
        )

        reference_width = float(
            self.reference_patch_size[1]
        )

        scale_height = (
            output_height
            / reference_height
        )

        scale_width = (
            output_width
            / reference_width
        )

        mean_scale = (
            0.5
            * (
                scale_height
                + scale_width
            )
        )

        scaled_width = int(
            round(
                self.full_resolution_boundary_width
                * mean_scale
            )
        )

        return max(
            1,
            scaled_width,
        )

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate the combined loss at one output resolution.
        """

        if logits.ndim != 4:
            raise ValueError(
                "Expected logits with shape [B, C, H, W], but "
                f"received {tuple(logits.shape)}."
            )

        if not (
            0
            < self.dca_label
            < logits.shape[1]
        ):
            raise ValueError(
                f"DCA label {self.dca_label} is invalid for "
                f"{logits.shape[1]} output channels."
            )

        base_loss_value = self.base_loss(
            logits,
            target,
        )

        normalized_target = (
            normalize_segmentation_target(
                target
            )
        )

        dca_target = create_dca_target(
            target=normalized_target,
            dca_label=self.dca_label,
        )

        valid_mask = create_valid_mask(
            target=normalized_target,
            ignore_label=self.ignore_label,
        )

        dca_positive_logit = logits[
            :,
            self.dca_label:
            self.dca_label + 1,
        ]

        non_dca_indices = [
            class_index
            for class_index in range(
                logits.shape[1]
            )
            if class_index != self.dca_label
        ]

        non_dca_logit = torch.logsumexp(
            logits[:, non_dca_indices],
            dim=1,
            keepdim=True,
        )

        dca_binary_logit = (
            dca_positive_logit
            - non_dca_logit
        )

        dca_dice = binary_soft_dice_loss(
            binary_logit=dca_binary_logit,
            binary_target=dca_target,
            valid_mask=valid_mask,
        )

        current_boundary_width = (
            self.get_boundary_width(
                logits
            )
        )

        dca_boundary_bce = (
            boundary_weighted_bce_loss(
                binary_logit=dca_binary_logit,
                binary_target=dca_target,
                valid_mask=valid_mask,
                boundary_width=(
                    current_boundary_width
                ),
                boundary_pixel_weight=(
                    self.boundary_pixel_weight
                ),
            )
        )

        dca_auxiliary_loss = (
            self.dca_dice_weight
            * dca_dice
            + self.boundary_bce_weight
            * dca_boundary_bce
        )

        return (
            base_loss_value
            + self.lambda_dca
            * dca_auxiliary_loss
        )


# ============================================================
# Custom trainer
# ============================================================

class nnUNetTrainer_DualDecoder(
    nnUNetTrainer
):
    """
    Shared-encoder dual-decoder nnU-Net trainer.
    """

    # Must match dataset.json exactly.
    DCA_LABEL = 4 #set your DCA label in Here!!!

    LAMBDA_DCA = 0.25
    DCA_DICE_WEIGHT = 1.0
    DCA_BOUNDARY_BCE_WEIGHT = 0.1
    DCA_BOUNDARY_WIDTH = 8
    DCA_BOUNDARY_PIXEL_WEIGHT = 0.3

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device(
            "cuda"
        ),
    ):
        dataset_dca_label = (
            self._find_label_value(
                dataset_json=dataset_json,
                required_label="DCA",
            )
        )

        if dataset_dca_label == 0:
            raise ValueError(
                "DCA cannot have label value 0 because label 0 "
                "is reserved for background."
            )

        if (
            dataset_dca_label
            != self.DCA_LABEL
        ):
            raise ValueError(
                "DCA label mismatch. dataset.json defines DCA "
                f"as {dataset_dca_label}, but this trainer defines "
                f"DCA_LABEL={self.DCA_LABEL}."
            )

        self.dca_label = int(
            dataset_dca_label
        )

        super().__init__(
            plans=plans,
            configuration=configuration,
            fold=fold,
            dataset_json=dataset_json,
            device=device,
        )

        if self.label_manager.has_regions:
            raise RuntimeError(
                "This trainer requires mutually exclusive integer "
                "label maps and does not support region-based "
                "multilabel training."
            )

        if (
            len(
                self.configuration_manager.patch_size
            )
            != 2
        ):
            raise RuntimeError(
                "This trainer currently supports only 2D nnU-Net "
                "configurations."
            )

        if (
            self.label_manager.num_segmentation_heads
            <= self.dca_label
        ):
            raise RuntimeError(
                "The number of segmentation heads is incompatible "
                f"with DCA label {self.dca_label}. Number of "
                "segmentation heads: "
                f"{self.label_manager.num_segmentation_heads}."
            )

        self.print_to_log_file(
            "=" * 72
        )
        self.print_to_log_file(
            "Trainer: nnUNetTrainer_DualDecoder"
        )
        self.print_to_log_file(
            "Architecture: shared encoder plus two decoders"
        )
        self.print_to_log_file(
            "Other decoder: background plus all non-DCA classes"
        )
        self.print_to_log_file(
            "DCA decoder: non-DCA versus DCA"
        )
        self.print_to_log_file(
            "Output: fused standard multiclass logits"
        )
        self.print_to_log_file(
            f"DCA label value: {self.dca_label}"
        )
        self.print_to_log_file(
            "Number of segmentation heads: "
            f"{self.label_manager.num_segmentation_heads}"
        )
        self.print_to_log_file(
            f"Lambda DCA: {self.LAMBDA_DCA}"
        )
        self.print_to_log_file(
            f"DCA Dice weight: {self.DCA_DICE_WEIGHT}"
        )
        self.print_to_log_file(
            "DCA weighted BCE coefficient: "
            f"{self.DCA_BOUNDARY_BCE_WEIGHT}"
        )
        self.print_to_log_file(
            "Full-resolution DCA boundary radius: "
            f"{self.DCA_BOUNDARY_WIDTH} pixels"
        )
        self.print_to_log_file(
            "DCA boundary pixel weight: "
            f"{self.DCA_BOUNDARY_PIXEL_WEIGHT}"
        )
        self.print_to_log_file(
            f"Deep supervision: {self.enable_deep_supervision}"
        )
        self.print_to_log_file(
            "=" * 72
        )

    @staticmethod
    def _find_label_value(
        dataset_json: dict,
        required_label: str,
    ) -> int:
        """
        Find an integer label using case-insensitive matching.
        """

        labels = dataset_json.get(
            "labels",
            {}
        )

        if not isinstance(
            labels,
            dict,
        ):
            raise TypeError(
                "dataset.json field 'labels' must be a dictionary."
            )

        required_normalized = (
            required_label.strip().lower()
        )

        for (
            label_name,
            label_value,
        ) in labels.items():
            if (
                str(label_name)
                .strip()
                .lower()
                != required_normalized
            ):
                continue

            if isinstance(
                label_value,
                (list, tuple),
            ):
                if len(label_value) != 1:
                    raise ValueError(
                        f"Label '{label_name}' must map to one "
                        "exclusive integer value, but received "
                        f"{label_value}."
                    )

                label_value = label_value[0]

            try:
                return int(
                    label_value
                )
            except (
                TypeError,
                ValueError,
            ) as error:
                raise ValueError(
                    f"Label '{label_name}' must map to an integer, "
                    f"but received {label_value}."
                ) from error

        raise KeyError(
            f"Required label '{required_label}' was not found in "
            "dataset.json. Available labels are "
            f"{list(labels.keys())}."
        )

    @staticmethod
    def _unwrap_network(
        network: nn.Module,
    ) -> nn.Module:
        """
        Unwrap torch.compile and DistributedDataParallel wrappers.
        """

        visited_module_ids = set()

        while True:
            network_id = id(
                network
            )

            if network_id in visited_module_ids:
                break

            visited_module_ids.add(
                network_id
            )

            if hasattr(
                network,
                "_orig_mod",
            ):
                original_module = (
                    network._orig_mod
                )

                if isinstance(
                    original_module,
                    nn.Module,
                ):
                    network = original_module
                    continue

            if hasattr(
                network,
                "module",
            ):
                wrapped_module = (
                    network.module
                )

                if isinstance(
                    wrapped_module,
                    nn.Module,
                ):
                    network = wrapped_module
                    continue

            break

        return network

    def set_deep_supervision_enabled(
        self,
        enabled: bool,
    ) -> None:
        """
        Enable or disable deep supervision for both decoders.

        The standard nnU-Net implementation assumes one decoder.
        This override synchronizes the state of both task-specific
        decoders during training, validation and inference.
        """

        if self.network is None:
            return

        network = self._unwrap_network(
            self.network
        )

        if isinstance(
            network,
            SharedEncoderDualDecoderDCA,
        ):
            network.other_decoder.deep_supervision = bool(
                enabled
            )

            network.dca_decoder.deep_supervision = bool(
                enabled
            )

            return

        if (
            hasattr(network, "other_decoder")
            and hasattr(network, "dca_decoder")
        ):
            network.other_decoder.deep_supervision = bool(
                enabled
            )

            network.dca_decoder.deep_supervision = bool(
                enabled
            )

            return

        if hasattr(
            network,
            "decoder",
        ):
            network.decoder.deep_supervision = bool(
                enabled
            )

            return

        raise AttributeError(
            "Unable to locate decoder attributes when setting "
            "the deep-supervision state."
        )

    @staticmethod
    def build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        """
        Build a standard nnU-Net and convert it into a
        shared-encoder dual-decoder network.

        This signature matches the locally installed nnU-Net
        build_network_architecture interface.
        """

        dca_label = int(
            nnUNetTrainer_DualDecoder.DCA_LABEL
        )

        if num_output_channels < 3:
            raise ValueError(
                "The dual-decoder model requires at least three "
                "output channels including background, but "
                f"received {num_output_channels}."
            )

        if not (
            0
            < dca_label
            < num_output_channels
        ):
            raise ValueError(
                f"DCA_LABEL={dca_label} is invalid for a network "
                f"with {num_output_channels} output channels."
            )

        base_network = (
            nnUNetTrainer.build_network_architecture(
                plans_manager=plans_manager,
                configuration_manager=(
                    configuration_manager
                ),
                num_input_channels=(
                    num_input_channels
                ),
                num_output_channels=(
                    num_output_channels
                ),
                enable_deep_supervision=(
                    enable_deep_supervision
                ),
            )
        )

        if not hasattr(
            base_network,
            "encoder",
        ):
            raise AttributeError(
                "The generated network does not expose an "
                "'encoder' attribute."
            )

        if not hasattr(
            base_network,
            "decoder",
        ):
            raise AttributeError(
                "The generated network does not expose a "
                "'decoder' attribute."
            )

        if not hasattr(
            base_network.decoder,
            "seg_layers",
        ):
            raise AttributeError(
                "The generated decoder does not expose "
                "'seg_layers'."
            )

        return SharedEncoderDualDecoderDCA(
            base_network=base_network,
            number_of_classes=int(
                num_output_channels
            ),
            dca_label=dca_label,
        )

    def _build_loss(self):
        """
        Build standard multiclass Dice plus CE and add the
        DCA-specific auxiliary loss.
        """

        if self.label_manager.has_regions:
            raise RuntimeError(
                "The dual-decoder trainer requires mutually "
                "exclusive integer class labels."
            )

        base_loss = DC_and_CE_loss(
            {
                "batch_dice":
                    self.configuration_manager.batch_dice,
                "smooth": 1e-5,
                "do_bg": False,
                "ddp": self.is_ddp,
            },
            {},
            weight_ce=1.0,
            weight_dice=1.0,
            ignore_label=(
                self.label_manager.ignore_label
            ),
            dice_class=(
                MemoryEfficientSoftDiceLoss
            ),
        )

        if self._do_i_compile():
            set_default_inductor_cache_dir()

            base_loss.dc = torch.compile(
                base_loss.dc
            )

        single_scale_loss = DualDecoderDCALoss(
            base_loss=base_loss,
            dca_label=self.dca_label,
            ignore_label=(
                self.label_manager.ignore_label
            ),
            lambda_dca=self.LAMBDA_DCA,
            dca_dice_weight=(
                self.DCA_DICE_WEIGHT
            ),
            boundary_bce_weight=(
                self.DCA_BOUNDARY_BCE_WEIGHT
            ),
            full_resolution_boundary_width=(
                self.DCA_BOUNDARY_WIDTH
            ),
            boundary_pixel_weight=(
                self.DCA_BOUNDARY_PIXEL_WEIGHT
            ),
            reference_patch_size=(
                self.configuration_manager.patch_size
            ),
        )

        if not self.enable_deep_supervision:
            return single_scale_loss

        deep_supervision_scales = (
            self._get_deep_supervision_scales()
        )

        deep_supervision_weights = torch.tensor(
            [
                1.0 / (2.0 ** scale_index)
                for scale_index in range(
                    len(deep_supervision_scales)
                )
            ],
            dtype=torch.float64,
        ).numpy()

        if self.is_ddp:
            deep_supervision_weights[-1] = 1e-6
        else:
            deep_supervision_weights[-1] = 0.0

        deep_supervision_weights = (
            deep_supervision_weights
            / deep_supervision_weights.sum()
        )

        return DeepSupervisionWrapper(
            single_scale_loss,
            deep_supervision_weights,
        )
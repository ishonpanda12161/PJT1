import torch
import torch.nn as nn
from .attribution import get_attribution_method


class IMPACTXLoss(nn.Module):
    """
    IMPACTX Loss: base classification loss + attribution concentration term.
    Supports computing attributions every k steps to reduce overhead.
    """

    def __init__(
        self,
        model: nn.Module,
        base_criterion: nn.Module = nn.CrossEntropyLoss(),
        attribution_method: str = 'gradcam',
        lambda_impact: float = 0.01,
        k_interval: int = 1,
    ) -> None:
        super().__init__()
        self.model = model
        self.base_criterion = base_criterion
        self.attribution = get_attribution_method(attribution_method, model)
        self.lambda_impact = float(lambda_impact)
        self.k_interval = max(1, int(k_interval))
        self._step = 0

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor, inputs: torch.Tensor):
        # Base loss
        base_loss = self.base_criterion(outputs, targets)

        # Decide whether to compute attribution this step
        self._step += 1
        do_attr = (self._step % self.k_interval == 0)

        impactx_loss = torch.zeros((), device=outputs.device)
        if do_attr:
            # Generate attribution maps
            attr_maps = self.attribution.attribute(inputs, targets)
            # Entropy-based concentration
            b = inputs.size(0)
            eps = 1e-7
            for i in range(b):
                flat = attr_maps[i].view(-1)
                flat = flat + eps
                flat = flat / flat.sum()
                entropy = -(flat * torch.log(flat)).sum()
                impactx_loss = impactx_loss + entropy
            impactx_loss = impactx_loss / b

        total_loss = base_loss + self.lambda_impact * impactx_loss
        return total_loss, base_loss, self.lambda_impact * impactx_loss
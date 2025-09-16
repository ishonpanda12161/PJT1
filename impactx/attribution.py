import torch
import torch.nn.functional as F


class AttributionMethod:
    """Base class for attribution methods"""

    def __init__(self, model):
        self.model = model

    def attribute(self, input_tensor, target_class):
        raise NotImplementedError("Subclasses must implement this method")


class GradCAM(AttributionMethod):
    """Grad-CAM attribution method"""

    def __init__(self, model, layer_name='cells.3'):
        super().__init__(model)
        self.layer_name = layer_name
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer = None
        for name, module in self.model.named_modules():
            if self.layer_name in name:
                target_layer = module
                break
        if target_layer is None:
            raise ValueError(f"Layer {self.layer_name} not found in model")

        target_layer.register_forward_hook(forward_hook)
        try:
            target_layer.register_full_backward_hook(backward_hook)
        except AttributeError:
            target_layer.register_backward_hook(backward_hook)

    def attribute(self, input_tensor, target_class=None):
        was_training = self.model.training
        self.model.eval()

        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1)

        one_hot = torch.zeros_like(output)
        for i, tc in enumerate(target_class):
            idx = int(tc) if not isinstance(tc, int) else tc
            one_hot[i, idx] = 1

        self.model.zero_grad(set_to_none=True)
        output.backward(gradient=one_hot, retain_graph=False)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize per-sample
        b = cam.size(0)
        for i in range(b):
            cam[i] = cam[i] - cam[i].min()
            maxv = cam[i].max()
            if maxv > 0:
                cam[i] = cam[i] / maxv

        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)

        # Clean up and restore training mode
        self.model.zero_grad(set_to_none=True)
        self.model.train(was_training)
        return cam


class IntegratedGradients(AttributionMethod):
    """Integrated Gradients attribution method"""

    def __init__(self, model, steps=50):
        super().__init__(model)
        self.steps = steps

    def attribute(self, input_tensor, target_class=None):
        was_training = self.model.training
        self.model.eval()

        if target_class is None:
            output = self.model(input_tensor)
            target_class = output.argmax(dim=1)

        baseline = torch.zeros_like(input_tensor)
        scaled_inputs = [baseline + (input_tensor - baseline) * float(i) / self.steps for i in range(self.steps + 1)]
        scaled_inputs = torch.cat(scaled_inputs, dim=0)
        scaled_inputs.requires_grad_()

        bsz = input_tensor.size(0)
        outputs = self.model(scaled_inputs)
        target_class_expanded = torch.cat([target_class] * (self.steps + 1), dim=0)
        scores = outputs[torch.arange(outputs.size(0)), target_class_expanded]

        self.model.zero_grad(set_to_none=True)
        scores.sum().backward()

        grads = scaled_inputs.grad.view((self.steps + 1), bsz, *input_tensor.shape[1:])
        grads = (grads[:-1] + grads[1:]) / 2
        avg_grads = grads.mean(dim=0)

        integrated_grads = (input_tensor - baseline) * avg_grads
        attribution_map = integrated_grads.sum(dim=1, keepdim=True)

        # Normalize per-sample
        for i in range(bsz):
            attribution_map[i] = attribution_map[i] - attribution_map[i].min()
            maxv = attribution_map[i].max()
            if maxv > 0:
                attribution_map[i] = attribution_map[i] / maxv

        self.model.zero_grad(set_to_none=True)
        self.model.train(was_training)
        return attribution_map


def get_attribution_method(name, model):
    name = name.lower()
    if name == 'gradcam':
        return GradCAM(model)
    if name == 'integrated_gradients':
        return IntegratedGradients(model)
    raise ValueError(f"Attribution method {name} not supported")
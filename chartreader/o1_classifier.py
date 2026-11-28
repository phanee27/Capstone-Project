"""O1 - chart-type classification (ResNet50 trained in the O1 notebook)."""
from pathlib import Path

# Order used when the O1 notebook trained the model (CLASS_NAMES). The checkpoint stores it as 'class_names';
# this list is only a fallback for checkpoints without it.
O1_TRAIN_ORDER = ["dot", "horizontal_bar", "line", "scatter", "vertical_bar"]


class ChartTypeClassifier:
    def __init__(self, checkpoint, device="cpu"):
        import torch
        import torchvision
        from torchvision import transforms
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"O1 checkpoint not found: {checkpoint}")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck.state_dict()
        self.classes = list(ck.get("class_names", [])) if isinstance(ck, dict) else []
        if not self.classes:
            self.classes = O1_TRAIN_ORDER
        model = torchvision.models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(self.classes))
        model.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
        self.device = device
        self.model = model.eval().to(device)
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self._torch = torch

    def predict(self, pil_image):
        """Same preprocessing as the O1 evaluation transform: RGB, Resize((224, 224)), ImageNet normalisation."""
        torch = self._torch
        x = self.tf(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1)[0].float().cpu().numpy()
        order = p.argsort()[::-1]
        return {"chart_type": self.classes[int(order[0])], "confidence": float(p[order[0]]),
                "probabilities": {self.classes[int(i)]: round(float(p[i]), 4) for i in order}}

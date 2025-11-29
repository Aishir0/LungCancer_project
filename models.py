import torch
import torchvision.models as models


class MyModel(torch.nn.Module):
    def __init__(self, backbone='resnet18'):
        super(MyModel, self).__init__()

        if backbone == 'resnet18':
            self.model = models.resnet18(num_classes=3)
        elif backbone == 'resnet34':
            self.model = models.resnet34(num_classes=3)
        else:
            self.model = models.resnet50(num_classes=3)


    def forward(self, x):
        return self.model(x)
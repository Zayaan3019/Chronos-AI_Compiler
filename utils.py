# chronos_poc/utils.py

import torch
from pathlib import Path
import torchvision
import torchvision.transforms as transforms

def get_model_and_export_onnx(model, export_path: str = "models/model_final.onnx"):
    """
    Exports a trained PyTorch model to ONNX format.
    """
    print(f"Exporting final optimized model to {export_path}")
    output_path = Path(export_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        # --- THIS IS THE SECOND PART OF THE FIX ---
        # Using a more modern opset version for better quantization support
        opset_version=14,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"Model successfully exported to {output_path}")
    return str(output_path)

def get_cifar10_loaders(batch_size=64):
    """
    Downloads and provides CIFAR-10 data loaders for training and validation.
    """
    print("Preparing CIFAR-10 dataset...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_subset = torch.utils.data.Subset(trainset, range(5000))
    trainloader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    test_subset = torch.utils.data.Subset(testset, range(1000))
    testloader = torch.utils.data.DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print("Dataset ready.")
    return trainloader, testloader
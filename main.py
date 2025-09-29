# chronos_poc/main.py

import torch
import torchvision.models.quantization as models # Use QAT-ready models

from utils import get_cifar10_loaders, get_model_and_export_onnx
from performance_model.surrogate_model import SurrogatePerformanceModel
from search_engine.marl_search import ChronosSearchOptimizer
from runtime.scheduler import ChronosScheduler
from runtime.executor import ChronosExecutor

def main():
    print("🚀 Initializing ADVANCED CHRONOS Framework 🚀")
    print("="*50)

    # --- Phase 1: Setup ---
    # Load a base model architecture that is BUILT for Quantization-Aware Training
    # This is the key fix for the NotImplementedError.
    base_model = models.resnet18(weights='IMAGENET1K_V1')
    
    # Adapt the final layer of the model for our specific dataset (CIFAR-10 has 10 classes)
    num_ftrs = base_model.fc.in_features
    base_model.fc = torch.nn.Linear(num_ftrs, 10)
    
    # Get real data for QAT fine-tuning and validation
    train_loader, val_loader = get_cifar10_loaders()
    print("="*50)

    # --- Phase 2: CHRONOS Search with QAT (Offline Optimization) ---
    # Instantiate the hardware performance model
    performance_model = SurrogatePerformanceModel()

    # The new optimizer class handles the entire search and training process
    optimizer = ChronosSearchOptimizer(
        base_model=base_model,
        train_loader=train_loader,
        val_loader=val_loader,
        perf_model=performance_model,
        population_size=8, # Keep low for PoC
        generations=3      # Keep low for PoC
    )
    
    # This single call runs the evolutionary search, QAT, and validation
    best_candidate = optimizer.search()
    
    # The best candidate object now contains a fully trained, high-accuracy quantized model
    final_optimized_model = best_candidate.trained_model
    print("="*50)
    
    # --- Phase 3: Deployment Package Generation ---
    # Export the final, trained, and quantized model to ONNX
    model_path = get_model_and_export_onnx(final_optimized_model, export_path="models/chronos_optimized_model.onnx")
    print("="*50)

    # --- Phase 4: CHRONOS Runtime (Online Execution) ---
    # Use the optimal configuration to schedule the ONNX model across heterogeneous devices
    scheduler = ChronosScheduler(model_path=model_path, optimal_config=best_candidate)
    compiled_models = scheduler.schedule_and_compile()

    # Execute and benchmark the final, accuracy-aware optimized model
    executor = ChronosExecutor(compiled_models, scheduler.core)
    executor.benchmark_all(input_resolution=best_candidate.data_resolution.value)
    
    print("\n✅ CHRONOS Advanced PoC run finished successfully.")

if __name__ == "__main__":
    # Add this for PyTorch multiprocessing on Windows
    torch.multiprocessing.freeze_support()
    main()
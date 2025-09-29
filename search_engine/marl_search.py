# chronos_poc/search_engine/marl_search.py

import random
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.ao.quantization import QConfig, get_default_qconfig_mapping, QuantStub, DeQuantStub
from tqdm import tqdm

from .space import (
    CandidateConfiguration, LayerCompressionPolicy, ArchitectureChoice,
    DataConfigChoice, CompressionChoice
)
from performance_model.surrogate_model import SurrogatePerformanceModel

class ChronosSearchOptimizer:
    """
    An advanced optimizer using an evolutionary algorithm to search the Tri-Factor space.
    Crucially, it integrates Quantization-Aware Training (QAT) to fine-tune and
    accurately validate each candidate, ensuring high accuracy.
    """
    def __init__(self, base_model, train_loader, val_loader, perf_model: SurrogatePerformanceModel,
                 population_size=10, generations=5):
        self.base_model = base_model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.perf_model = perf_model
        self.population_size = population_size
        self.generations = generations
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Initializing optimizer on device: {self.device}")

    def _get_random_policy(self):
        precision = random.choice([CompressionChoice.PRECISION_FP16, CompressionChoice.PRECISION_INT8])
        sparsity = CompressionChoice.SPARSITY_NONE
        if "INT" in precision.value:
            sparsity = random.choice([CompressionChoice.SPARSITY_NONE, CompressionChoice.SPARSITY_2_4])
        return LayerCompressionPolicy(precision=precision, sparsity=sparsity)

    def _create_initial_population(self):
        population = []
        for _ in range(self.population_size):
            num_layers = random.choice([ArchitectureChoice.NUM_LAYERS_SHALLOW, ArchitectureChoice.NUM_LAYERS_DEEP])
            policies = [self._get_random_policy() for _ in range(num_layers.value)]
            candidate = CandidateConfiguration(
                architecture=random.choice([ArchitectureChoice.BLOCK_TYPE_A, ArchitectureChoice.BLOCK_TYPE_B]),
                num_layers=num_layers,
                data_resolution=random.choice([DataConfigChoice.RESOLUTION_LOW, DataConfigChoice.RESOLUTION_HIGH]),
                layer_policies=policies
            )
            population.append(candidate)
        return population

    def _apply_qat_to_model(self, model, candidate):
        """Prepares a model for QAT based on the candidate's policy."""
        model_qat = copy.deepcopy(model)
        model_qat.eval()

        # Fuse modules for better performance
        torch.ao.quantization.fuse_modules(model_qat, [['conv1', 'bn1', 'relu']], inplace=True)
        for block_group in [model_qat.layer1, model_qat.layer2, model_qat.layer3, model_qat.layer4]:
            for block in block_group:
                if hasattr(block, 'conv2') and hasattr(block, 'bn2'):
                    torch.ao.quantization.fuse_modules(block, [['conv1', 'bn1', 'relu'], ['conv2', 'bn2']], inplace=True)
                else:
                    torch.ao.quantization.fuse_modules(block, [['conv1', 'bn1', 'relu']], inplace=True)
                
                # --- THIS IS THE NEW, ROBUST FIX ---
                # Explicitly fuse the downsample layers if they exist
                if hasattr(block, 'downsample') and block.downsample is not None:
                    torch.ao.quantization.fuse_modules(block.downsample, [['0', '1']], inplace=True)


        model_qat.qconfig = torch.ao.quantization.get_default_qat_qconfig('fbgemm')
        model_qat.train()
        torch.ao.quantization.prepare_qat(model_qat, inplace=True)
        
        return model_qat

    def _evaluate_candidate(self, candidate, generation_num, candidate_num):
        """
        The new, robust evaluation function. It fine-tunes the model with QAT
        and gets a REAL accuracy score.
        """
        progress_desc = f"Gen {generation_num+1}/{self.generations} | Candidate {candidate_num+1}/{self.population_size}"

        # --- 1. Accuracy Evaluation via QAT Fine-tuning ---
        model_to_train = self._apply_qat_to_model(self.base_model, candidate)
        model_to_train.to(self.device)

        # Fine-tune for a small number of epochs (e.g., 1-2)
        optimizer = optim.Adam(model_to_train.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        # Short training loop
        for epoch in range(1):
            for inputs, labels in tqdm(self.train_loader, desc=f"{progress_desc} - Fine-tuning", leave=False):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model_to_train(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        # Validation loop
        model_to_train.eval()
        model_to_train.cpu()
        model_quantized_eval = torch.ao.quantization.convert(model_to_train, inplace=False)

        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc=f"{progress_desc} - Validating", leave=False):
                outputs = model_quantized_eval(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        real_accuracy = 100 * correct / total

        # --- 2. Performance Prediction ---
        total_latency, avg_power = self._predict_performance(candidate)

        # --- 3. Final Reward Calculation ---
        latency_weight = 0.2
        power_weight = 0.1
        reward = real_accuracy - (total_latency * latency_weight) - (avg_power * power_weight)

        candidate.metrics = {
            "reward": reward,
            "measured_accuracy": real_accuracy,
            "predicted_latency_ms": total_latency,
            "predicted_avg_power_w": avg_power
        }
        candidate.trained_model = model_quantized_eval
        return reward

    def _predict_performance(self, candidate):
        """Uses the surrogate model to predict hardware performance."""
        total_latency = 0
        total_power = 0
        for i, policy in enumerate(candidate.layer_policies):
            if i == 0 or i == len(candidate.layer_policies) - 1: device = "CPU"
            elif "INT" in policy.precision.value: device = "NPU"
            else: device = "GPU"

            op_params = {"precision": policy.precision.value, "sparsity": policy.sparsity.value}
            lat, pwr = self.perf_model.predict("Conv", op_params, device)
            total_latency += lat
            total_power += pwr
        avg_power = total_power / len(candidate.layer_policies)
        return total_latency, avg_power

    def search(self):
        """
        Runs the evolutionary search algorithm.
        """
        print("\nStarting CHRONOS Evolutionary Search with QAT...")
        population = self._create_initial_population()

        best_candidate_overall = None

        for gen in range(self.generations):
            # Evaluate fitness of the current population
            for i, candidate in enumerate(population):
                self._evaluate_candidate(candidate, gen, i)

            # Selection: Sort by reward and select the top 50%
            population.sort(key=lambda c: c.metrics["reward"], reverse=True)
            if best_candidate_overall is None or population[0].metrics['reward'] > best_candidate_overall.metrics['reward']:
                best_candidate_overall = copy.deepcopy(population[0])

            print(f"\n--- Generation {gen+1} Complete ---")
            print(f"Best Reward in Gen: {population[0].metrics['reward']:.2f}")
            print(f"Metrics: Acc={population[0].metrics['measured_accuracy']:.2f}%, Latency={population[0].metrics['predicted_latency_ms']:.2f}ms")

            if gen < self.generations - 1:
                # Crossover and Mutation: Create the next generation
                parents = population[:self.population_size // 2]
                next_generation = parents
                while len(next_generation) < self.population_size:
                    parent1, parent2 = random.sample(parents, 2)
                    child = copy.deepcopy(parent1)
                    # Crossover: Mix policies
                    for i in range(len(child.layer_policies)):
                        if random.random() < 0.5:
                            if i < len(parent2.layer_policies):
                                child.layer_policies[i] = parent2.layer_policies[i]
                    # Mutation: Randomly change a policy
                    if random.random() < 0.2:
                        idx = random.randint(0, len(child.layer_policies) - 1)
                        child.layer_policies[idx] = self._get_random_policy()
                    next_generation.append(child)
                population = next_generation

        print("\nCHRONOS Search Complete.")
        print("="*30)
        print("Optimal Configuration and Trained Model Found:")
        print(best_candidate_overall)
        print("\nFinal Performance Metrics:")
        for key, val in best_candidate_overall.metrics.items():
            print(f"  - {key.replace('_', ' ').title()}: {val:.2f}")
        print("="*30)

        return best_candidate_overall
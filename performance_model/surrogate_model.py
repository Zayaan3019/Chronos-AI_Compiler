# chronos_poc/performance_model/surrogate_model.py

import random

class SurrogatePerformanceModel:
    """
    A mock surrogate model that simulates performance predictions for the 
    Intel Core Ultra 7 155H's heterogeneous units.
    
    In a real implementation, this class would load a pre-trained model 
    (e.g., XGBoost or a small NN) that was trained on extensive 
    micro-benchmark data collected from the actual hardware.
    """
    def __init__(self):
        # Base latencies (in ms) and power (in W) for a "standard" op.
        # These values are chosen to reflect the relative strengths of each unit.
        self.base_metrics = {
            "CPU": {"latency": 1.0, "power": 15.0},  # P-Core: fast, but power-hungry
            "GPU": {"latency": 0.5, "power": 20.0},  # iGPU: great for parallel tasks
            "NPU": {"latency": 1.2, "power": 5.0},   # NPU: slower, but extremely power-efficient
        }

    def _get_precision_multiplier(self, precision: str):
        """ INT8 is faster than FP16, which is faster than FP32. """
        return {"FP32": 1.5, "FP16": 1.0, "INT8": 0.6, "INT4": 0.4}.get(precision, 1.0)

    def _get_sparsity_multiplier(self, sparsity: str, device: str):
        """ NPU gets a huge boost from structured sparsity. Others don't. """
        if device == "NPU" and sparsity != "NONE":
            return 0.6  # 40% speedup on NPU
        return 1.0 # No benefit on CPU/GPU for this mock

    def predict(self, op_type: str, op_params: dict, device: str) -> tuple[float, float]:
        """
        Predicts the latency (ms) and power (W) for a given operation on a device.
        
        Args:
            op_type (str): Type of operation (e.g., 'Conv', 'MatMul').
            op_params (dict): A dict with 'precision', 'sparsity', etc.
            device (str): "CPU", "GPU", or "NPU".

        Returns:
            A tuple of (predicted_latency_ms, predicted_power_w).
        """
        if device not in self.base_metrics:
            raise ValueError(f"Unknown device: {device}")

        base = self.base_metrics[device]
        
        # Apply multipliers based on operation properties
        precision = op_params.get("precision", "FP32")
        sparsity = op_params.get("sparsity", "NONE")

        prec_mult = self._get_precision_multiplier(precision)
        sparse_mult = self._get_sparsity_multiplier(sparsity, device)

        # NPU is best at INT8/INT4, penalize it for FP types
        fp_penalty_npu = 1.8 if device == "NPU" and "FP" in precision else 1.0
        
        # GPU is best at FP16/FP32, penalize it slightly for INT8
        int_penalty_gpu = 1.2 if device == "GPU" and "INT" in precision else 1.0

        # Simulate variability and impact of op size (e.g., channels, dimensions)
        op_size_factor = random.uniform(0.8, 1.5)

        latency = base["latency"] * prec_mult * sparse_mult * fp_penalty_npu * int_penalty_gpu * op_size_factor
        power = base["power"] * (1 / prec_mult) * op_size_factor # Lower precision often lowers power

        # Add a small amount of random noise to simulate real-world conditions
        latency *= random.uniform(0.98, 1.02)
        power *= random.uniform(0.95, 1.05)
        
        return latency, power
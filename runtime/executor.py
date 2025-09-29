# chronos_poc/runtime/executor.py

import openvino as ov
import numpy as np
import time

class ChronosExecutor:
    """
    Executes inference requests using the compiled models from the scheduler.
    """
    def __init__(self, compiled_models: dict, core: ov.Core):
        self.compiled_models = compiled_models
        self.core = core
        
    def _run_benchmark(self, model_key: str, input_data: np.ndarray, num_runs: int = 100):
        compiled_model = self.compiled_models[model_key]
        infer_request = compiled_model.create_infer_request()
        
        latencies = []
        
        for _ in range(10):
            infer_request.infer([input_data])

        for _ in range(num_runs):
            start = time.perf_counter()
            infer_request.infer([input_data])
            end = time.perf_counter()
            latencies.append((end - start) * 1000)

        avg_latency = np.mean(latencies)
        fps = 1000 / avg_latency
        
        print(f"Results for '{model_key}':")
        print(f"  - Average Latency: {avg_latency:.3f} ms")
        print(f"  - Throughput: {fps:.2f} FPS")

    def benchmark_all(self, input_resolution: int):
        print("\n" + "="*30)
        print("Starting Benchmarking...")
        
        dummy_input = np.random.rand(1, 3, input_resolution, input_resolution).astype(np.float32)

        self._run_benchmark("chronos_hetero", dummy_input)

        print("\n--- Comparing against baseline: OpenVINO AUTO ---")
        try:
            auto_model = self.core.compile_model(self.compiled_models["chronos_hetero"].get_runtime_model(), "AUTO")
            self.compiled_models["baseline_auto"] = auto_model
            self._run_benchmark("baseline_auto", dummy_input)
        except Exception as e:
            print(f"Could not run AUTO baseline: {e}")
        
        print("="*30)
        print("Benchmarking Complete.")
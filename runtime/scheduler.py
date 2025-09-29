# chronos_poc/runtime/scheduler.py

import openvino as ov
from search_engine.space import CandidateConfiguration, CompressionChoice

class ChronosScheduler:
    """
    Partitions an ONNX model graph and compiles subgraphs for heterogeneous execution
    based on the optimal policy found by the search engine.
    """
    def __init__(self, model_path: str, optimal_config: CandidateConfiguration):
        self.core = ov.Core()
        self.model = self.core.read_model(model_path)
        self.config = optimal_config
        self.device_list = self.core.available_devices
        print(f"OpenVINO available devices: {self.device_list}")
        
        self.has_npu = any("NPU" in dev for dev in self.device_list)

    def _get_target_device(self, op_type: str, layer_idx: int) -> str:
        policy = self.config.layer_policies[layer_idx % len(self.config.layer_policies)]
        
        if self.has_npu and "INT" in policy.precision.value:
            return "NPU"
        
        if "GPU" in self.device_list and policy.precision == CompressionChoice.PRECISION_FP16:
            if op_type in ["Add", "Concat", "Shape", "Softmax"]:
                return "CPU"
            return "GPU"
        
        return "CPU"

    def schedule_and_compile(self) -> dict:
        print("\nCHRONOS Runtime: Scheduling and compiling for heterogeneous execution...")
        
        used_devices = set()
        conv_idx = 0
        
        for op in self.model.get_ops():
            op_type = op.get_type_name()
            
            if op_type == "Convolution":
                target_device = self._get_target_device(op_type, conv_idx)
                conv_idx += 1
            else:
                target_device = "CPU"
            
            op.set_rt_info(target_device, "affinity")
            used_devices.add(target_device)
            
            print(f"  - Scheduling Op '{op.get_friendly_name()}' ({op_type}) -> {target_device}")

        hetero_device_string = f"HETERO:{','.join(sorted(list(used_devices)))}"
        print(f"\nCompiling model with HETERO plugin for: {hetero_device_string}")
        
        compiled_model = self.core.compile_model(self.model, hetero_device_string)
        
        print("Model compiled successfully.")
        return {"chronos_hetero": compiled_model}
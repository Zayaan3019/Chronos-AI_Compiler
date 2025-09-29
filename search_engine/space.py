# chronos_poc/search_engine/space.py

from enum import Enum
from dataclasses import dataclass, field
from typing import List

class ArchitectureChoice(Enum):
    BLOCK_TYPE_A = "MobileNetV2-Block"
    BLOCK_TYPE_B = "ResNet-Block"
    NUM_LAYERS_SHALLOW = 8
    NUM_LAYERS_DEEP = 12

class DataConfigChoice(Enum):
    RESOLUTION_LOW = 192
    RESOLUTION_HIGH = 224

class CompressionChoice(Enum):
    PRECISION_FP16 = "FP16"
    PRECISION_INT8 = "INT8"
    PRECISION_INT4 = "INT4" # For NPU
    SPARSITY_NONE = "NONE"
    SPARSITY_2_4 = "2:4" # NPU-accelerated structured sparsity

@dataclass
class LayerCompressionPolicy:
    """ Fine-grained policy for a single layer or block. """
    precision: CompressionChoice = CompressionChoice.PRECISION_FP16
    sparsity: CompressionChoice = CompressionChoice.SPARSITY_NONE

@dataclass
class CandidateConfiguration:
    """ Represents a single point in the Tri-Factor Search Space. """
    architecture: ArchitectureChoice = ArchitectureChoice.BLOCK_TYPE_A
    num_layers: ArchitectureChoice = ArchitectureChoice.NUM_LAYERS_SHALLOW
    data_resolution: DataConfigChoice = DataConfigChoice.RESOLUTION_HIGH
    layer_policies: List[LayerCompressionPolicy] = field(default_factory=list)
    
    def __post_init__(self):
        # Create a default list of policies if none is provided
        if not self.layer_policies:
            num_layers_val = self.num_layers.value
            self.layer_policies = [LayerCompressionPolicy() for _ in range(num_layers_val)]
            
    def __str__(self):
        policy_str = ", ".join([f"(L{i}:{p.precision.value},{p.sparsity.value})" for i, p in enumerate(self.layer_policies)])
        return (
            f"Arch: {self.architecture.value}, Layers: {self.num_layers.value}, "
            f"Res: {self.data_resolution.value}\nPolicies: [{policy_str}]"
        )
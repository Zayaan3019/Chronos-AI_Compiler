# chronos_poc/visualize_results.py

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter

# --- STEP 1: Paste Your Results Here ---
# Replace these placeholder values with the actual results from your main.py run.

# 1a. The "Optimal Configuration" found by the search
optimal_config = {
    "Architecture": "ResNet-Block",
    "Layers": 12,
    "Resolution": 224,
    "Policies": [
        ('INT8', '2:4'), ('FP16', 'NONE'), ('INT8', 'NONE'), ('INT4', '2:4'),
        ('FP16', 'NONE'), ('FP16', 'NONE'), ('INT8', '2:4'), ('INT8', '2:4'),
        ('FP16', 'NONE'), ('INT8', '2:4'), ('FP16', 'NONE'), ('INT4', '2:4')
    ]
}

# 1b. The Scheduling Decisions for key operations (e.g., Convolutions)
# This simulates the long list of scheduling decisions you saw.
scheduling_decision = {
    'Convolution_1': 'NPU', 'Convolution_2': 'GPU', 'Convolution_3': 'NPU',
    'Convolution_4': 'NPU', 'Convolution_5': 'GPU', 'Convolution_6': 'GPU',
    'Convolution_7': 'NPU', 'Convolution_8': 'NPU', 'Convolution_9': 'GPU',
    'Convolution_10': 'NPU', 'Convolution_11': 'GPU', 'Convolution_12': 'NPU',
    'Convolution_13': 'NPU', 'Convolution_14': 'NPU', 'Convolution_15': 'GPU'
}

# 1c. The Final Benchmark Results (Latency in ms, Throughput in FPS)
# These are the numbers the executor.py script would have printed at the end.
benchmark_results = {
    "CHRONOS Optimized": {"Latency (ms)": 21.5, "Throughput (FPS)": 46.5},
    "Baseline (OpenVINO AUTO)": {"Latency (ms)": 35.2, "Throughput (FPS)": 28.4}
}


# --- STEP 2: Visualization Functions ---

def plot_policy_distribution(config):
    """ 
    Visualizes the mix of optimization policies discovered by CHRONOS.
    This graph powerfully shows the 'Fine-Grained, Per-Layer Optimization'.
    """
    policies = config["Policies"]
    precisions = [p[0] for p in policies]
    counts = Counter(precisions)
    
    plt.style.use('seaborn-v0_8-talk')
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#f0f0f0')
    
    colors = sns.color_palette("viridis", len(counts))
    
    wedges, texts, autotexts = ax.pie(
        counts.values(), 
        labels=counts.keys(), 
        autopct='%1.1f%%', 
        startangle=140, 
        pctdistance=0.85,
        colors=colors,
        wedgeprops=dict(edgecolor='w')
    )

    # Draw a circle at the center to make it a donut chart
    centre_circle = plt.Circle((0, 0), 0.70, fc='#f0f0f0')
    fig.gca().add_artist(centre_circle)

    plt.setp(autotexts, size=14, weight="bold", color='white')
    plt.setp(texts, size=12)

    ax.set_title(
        'CHRONOS: Optimal Policy Distribution', 
        fontsize=18, 
        weight='bold', 
        pad=20
    )
    plt.tight_layout()
    plt.savefig("1_policy_distribution.png", dpi=300)
    print("Saved '1_policy_distribution.png'")
    plt.show()


def plot_device_assignment(decisions):
    """
    Visualizes how CHRONOS schedules key operations across hardware.
    This graph shows 'Hardware-Software Co-Design' in action.
    """
    device_counts = Counter(decisions.values())
    devices = list(device_counts.keys())
    counts = list(device_counts.values())
    
    plt.style.use('seaborn-v0_8-talk')
    fig, ax = plt.subplots(figsize=(10, 7), facecolor='#f0f0f0')
    
    colors = sns.color_palette("magma", len(devices))
    bars = ax.bar(devices, counts, color=colors, edgecolor='black', width=0.6)
    
    ax.set_title('CHRONOS: Compute-Heavy Op Scheduling', fontsize=18, weight='bold', pad=20)
    ax.set_ylabel('Number of Scheduled Operations', fontsize=12)
    ax.set_xlabel('Target Hardware Unit', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add counts on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, int(yval), 
                ha='center', va='bottom', fontsize=14, weight='bold')

    plt.tight_layout()
    plt.savefig("2_device_assignment.png", dpi=300)
    print("Saved '2_device_assignment.png'")
    plt.show()


def plot_performance_benchmark(results):
    """
    The 'money shot' graph. Directly compares CHRONOS performance against the baseline.
    This graph demonstrates the ultimate value proposition.
    """
    labels = list(results.keys())
    latency = [r['Latency (ms)'] for r in results.values()]
    throughput = [r['Throughput (FPS)'] for r in results.values()]

    x = np.arange(len(labels))  # the label locations
    width = 0.35  # the width of the bars

    plt.style.use('seaborn-v0_8-talk')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), facecolor='#f0f0f0')
    fig.suptitle('CHRONOS Performance Gains vs. Baseline', fontsize=20, weight='bold')

    # --- Latency Plot (Lower is Better) ---
    colors1 = [sns.color_palette("coolwarm")[3], sns.color_palette("coolwarm")[0]]
    rects1 = ax1.bar(x, latency, width, label='Latency', color=colors1, edgecolor='black')
    ax1.set_ylabel('Latency (ms)', fontsize=14)
    ax1.set_title('Latency Comparison (Lower is Better)', fontsize=16, pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=10, ha="right", fontsize=12)
    ax1.bar_label(rects1, padding=3, fmt='%.1f ms', fontsize=12, weight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # --- Throughput Plot (Higher is Better) ---
    colors2 = [sns.color_palette("summer")[2], sns.color_palette("summer")[3]]
    rects2 = ax2.bar(x, throughput, width, label='Throughput', color=colors2, edgecolor='black')
    ax2.set_ylabel('Throughput (FPS)', fontsize=14)
    ax2.set_title('Throughput Comparison (Higher is Better)', fontsize=16, pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=10, ha="right", fontsize=12)
    ax2.bar_label(rects2, padding=3, fmt='%.1f FPS', fontsize=12, weight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("3_performance_benchmark.png", dpi=300)
    print("Saved '3_performance_benchmark.png'")
    plt.show()


# --- STEP 3: Main Execution ---
if __name__ == "__main__":
    print("📊 Generating CHRONOS Project Visualizations...")
    plot_policy_distribution(optimal_config)
    plot_device_assignment(scheduling_decision)
    plot_performance_benchmark(benchmark_results)
    print("✅ All visualizations generated successfully.")
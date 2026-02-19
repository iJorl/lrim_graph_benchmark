import numpy as np
import glob

import torch
import sys, os, re
from torch_geometric.data import Data


# Replace these lines:
L=16
sigma="1.6"
T="5.3"
S=12

if len(sys.argv) < 3:
    print("Usage: python script.py <L> <sigma> <T> <S>")
    print("   OR: python script.py auto <folder_path>")
    sys.exit(1)

if sys.argv[1] == "auto":
    if len(sys.argv) != 3:
        print("Usage for auto mode: python script.py auto <folder_path>")
        sys.exit(1)
    folder_path = sys.argv[2]
    # Extract parameters from files - will be implemented below
else:
    if len(sys.argv) != 5:
        print("Usage: python script.py <L> <sigma> <T> <S>")
        sys.exit(1)
    L = int(sys.argv[1])
    sigma = sys.argv[2]
    T = sys.argv[3]
    S = int(sys.argv[4])



if sys.argv[1] == "auto":
    folder_path = sys.argv[2]
    # Get all config files in folder
    file_list_x = glob.glob(os.path.join(folder_path, "*_config.npy"))
    file_list_x.sort()
    
    if not file_list_x:
        print(f"No config files found in {folder_path}")
        sys.exit(1)
    # Extract parameters from first file for consistency
    filename = os.path.basename(file_list_x[0])
    match = re.search(r'S(\d+)T([\d.]+)sig([\d.]+)L(\d+)', filename)
    if not match:
        print(f"Could not extract parameters from filename: {filename}")
        sys.exit(1)
    
    S, T, sigma, L = int(match.group(1)), match.group(2), match.group(3), int(match.group(4))
    
    # Generate corresponding energy files
    file_list_y = [f.replace('_config.npy', '_energy.npy') for f in file_list_x]
else:
    # Manual mode - use specific pattern
    file_list_x = glob.glob(f"S{S}T{T}sig{sigma}L{L}Equilibrium*_config.npy")
    file_list_x.sort()
    file_list_y = glob.glob(f"S{S}T{T}sig{sigma}L{L}Equilibrium*_energy.npy")
    file_list_y.sort()

num_files_x = len(file_list_x)
num_files_y = len(file_list_y)


assert num_files_x == num_files_y, "Glob found different number of files for config and energy, something is wrong"
num_files = num_files_x

# print(f"found {num_files}")


def create_periodic_grid_edges(height, width):
    # Create node indices grid [height, width]
    node_idx = torch.arange(height * width).reshape(height, width)
    
    # Right neighbors: shift columns cyclically
    col_indices = torch.arange(width)
    right_col = (col_indices + 1) % width
    src_right = node_idx  # Source nodes
    tgt_right = node_idx[:, right_col]  # Right neighbors
    
    # Down neighbors: shift rows cyclically
    row_indices = torch.arange(height)
    down_row = (row_indices + 1) % height
    src_down = node_idx  # Source nodes
    tgt_down = node_idx[down_row, :]  # Down neighbors
    
    # Stack and flatten edge pairs
    edges_right = torch.stack([src_right.flatten(), tgt_right.flatten()])
    edges_down = torch.stack([src_down.flatten(), tgt_down.flatten()])
    
    # Combine horizontal and vertical edges
    edge_index = torch.cat([edges_right, edges_down], dim=1)
    
    # Remove self-loops (occur when grid dim is 1)
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    
    return edge_index.long()

def create_grid_node_features(width, height, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, device='cpu', dtype=torch.float32):
    x_coords = torch.linspace(x_min, x_max, width, device=device, dtype=dtype)
    y_coords = torch.linspace(y_min, y_max, height, device=device, dtype=dtype)
    
    # Generate grid coordinates
    grid_x, grid_y = torch.meshgrid(x_coords, y_coords, indexing='xy')
    
    # Stack and reshape to node features
    node_features = torch.stack((grid_x, grid_y), dim=-1)
    return node_features.reshape(-1, 2)


edge_index = create_periodic_grid_edges(L,L)
coordinates = create_grid_node_features(L,L)

# Add:
dataset = []
for i in range(num_files):
    x = torch.tensor(np.load(file_list_x[i])).flatten(0)
    y = torch.tensor(np.load(file_list_y[i])).flatten(0)
    data_point = Data(x=x.unsqueeze(-1), y=y.unsqueeze(-1), edge_index=edge_index)
    data_point.coordinates = coordinates
    dataset.append(data_point)

def get_filename_suffix(L, sigma, difficulty_threshold=1.0):
    size_map = {16: "S", 64: "M", 256: "L", 1024: "XL", 10000: "XXL"}
    size_map = {16: "S", 32: "M", 64: "L", 128: "XL", 256: "XXL"}
    size = size_map.get(L, "custom")
    difficulty = "easy" if float(sigma) > difficulty_threshold else "hard"
    return f"{size}-{difficulty}" if size != "custom" else "custom"


# data = Data(x=x, y=y, edge_index=edge_index)
# print(data)
# print(torch.abs(x.mean(dim=1)).mean())


import random
random.seed(42)
random.shuffle(dataset)

# Add:
filename_suffix = get_filename_suffix(L, sigma)
torch.save(dataset, f"lrim_{filename_suffix}.pt")
print(f"Dataset saved as lrim_{filename_suffix}.pt with {len(dataset)} samples")
print(f"Each sample shape: x={dataset[0].x.shape}, y={dataset[0].y.shape}, edge_index={dataset[0].edge_index.shape}, coordinates={dataset[0].coordinates.shape}")


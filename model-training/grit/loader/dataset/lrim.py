import os
import torch
from torch_geometric.data import InMemoryDataset, Data
from huggingface_hub import hf_hub_download

class LRIM(InMemoryDataset):
    """
    Dataset class for Ising model data following PyG InMemoryDataset format.
   
    Args:
        root (str): Root directory where the dataset should be saved.
        split (str): Which split to use ('train', 'val', 'test').
        task (str): Task to perform.
        transform (callable, optional): A function/transform that takes in an
            :obj:`torch_geometric.data.Data` object and returns a transformed
            version. The data object will be transformed before every access.
        pre_transform (callable, optional): A function/transform that takes in
            an :obj:`torch_geometric.data.Data` object and returns a
            transformed version. The data object will be transformed before
            being saved to disk.
    """
    def __init__(self, root, name, hf_repo='jmathys/lrim_graph_benchmark', pre_transform=None, transform=None):
        self.version = repr(pre_transform)
        self.name = name
        self.hf_repo = hf_repo

        super().__init__(root, transform=transform, pre_transform=pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        print(f'Loaded {self.processed_paths[0]}')

    @property
    def raw_file_names(self):
        return [f'{self.name}.pt']

    @property
    def processed_file_names(self):
        return [f'{self.name}_{self.version}_data.pt']

    def download(self):
        """
        Download dataset from HuggingFace if not present locally.
        The filename in HF repo should match the dataset name (e.g., 'lrim_16_0.6_1k.pt').
        """
        dataset_path = os.path.join(self.raw_dir, f'{self.name}.pt')

        if os.path.exists(dataset_path):
            print(f"Dataset already exists at {dataset_path}")
            return

        if self.hf_repo is None:
            raise FileNotFoundError(
                f"Dataset file not found at {dataset_path} and hf_repo is None. "
                f"Please provide the dataset file or set hf_repo to download from HuggingFace."
            )

        # The name directly specifies which file to download from HF
        # e.g., name='lrim_16_0.6_1k' downloads 'lrim_16_0.6_1k.pt' from the repo
        print(f"Downloading {self.name}.pt from HuggingFace repository: {self.hf_repo}")
        try:
            hf_hub_download(
                repo_id=self.hf_repo,
                filename=f'{self.name}.pt',
                repo_type='dataset',
                local_dir=self.raw_dir,
                local_dir_use_symlinks=False
            )
            print(f"Successfully downloaded to {dataset_path}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to download {self.name}.pt from HuggingFace. "
                f"Make sure the file exists in repo {self.hf_repo}. Error: {e}"
            )

    def process(self):
        """
        Loads the entire dataset from a .pt file and splits based on fixed percentages:
        - Train: first 80% of the data
        - Validation: next 10% of the data
        - Test: last 10% of the data
        """
        # Path to the raw dataset file (one file containing all data)
        dataset_path = os.path.join(self.raw_dir, f'{self.name}.pt')
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"Dataset file not found at {dataset_path}. "
                f"The download() method should have been called automatically."
            )
        
        # Load the entire dataset
        print(f"Loading dataset from {dataset_path}")
        full_dataset = torch.load(dataset_path, weights_only=False)
                

        data_list = full_dataset
            
        for data in data_list:
            # only keep .x, edge_index and .y attributes
            data.x = data.x.float()
            data.edge_index = data.edge_index.long()
            data.y = data.y.float()

            # Ensure data is a PyG Data object
            # Ensure data has the required attributes
            if not hasattr(data, 'x') or not hasattr(data, 'edge_index') or not hasattr(data, 'y'):
                raise ValueError("Data object must have .x, .edge_index and .y attributes")
            
            # ensure the edge_index has each edge twice (undirected)
            edge_index = data.edge_index
            if edge_index.size(0) != 2:
                raise ValueError("edge_index must have shape [2, num_edges]")
            

            # if there are not 4*as many edges as nodes, print a warning, and add the reverse edges
            if edge_index.size(1) < 4 * data.x.size(0):
                # now add all the reverse edges
                rev_edges = edge_index[[1, 0], :]
                data.edge_index = torch.cat([edge_index, rev_edges], dim=1)
                edge_index = data.edge_index
                print("added reverse edges to make the graph undirected")

            # remove any other attributes
            for attr in list(data.keys()):
                if attr not in ['x', 'edge_index', 'y']:
                    del data[attr]




        self.data_size = len(data_list)
        print(f"Total dataset size: {self.data_size} samples")
        # Collate the data into a single batch
        data, slices = self.collate(data_list)
        
        # Ensure processed directory exists
        os.makedirs(os.path.dirname(self.processed_paths[0]), exist_ok=True)
        
        # Save processed data
        torch.save((data, slices), self.processed_paths[0])
        print(f"Saved processed data to {self.processed_paths[0]}")

    def get_idx_split(self):
        """
        Get dataset splits based on dataset size extracted from filename.

        Returns:
            Dict with 'train', 'val', 'test' splits indices.
        """
        import re
        match = re.search(r'(\d+)k', self.name, re.IGNORECASE)
        if match:
            total_size = int(match.group(1)) * 1000
        else:
            raise ValueError(f"Dataset name '{self.name}' must contain size pattern like 1k or 10k")

        # 80% train, 10% val, 10% test
        train_size = int(0.8 * total_size)
        val_size = int(0.1 * total_size)

        splits = {
            'train': torch.arange(0, train_size, dtype=torch.long),
            'val': torch.arange(train_size, train_size + val_size, dtype=torch.long),
            'test': torch.arange(train_size + val_size, total_size, dtype=torch.long)
        }

        return splits

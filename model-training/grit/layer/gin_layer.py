import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn

from torch_geometric.graphgym.models.layer import LayerConfig
from torch_geometric.graphgym.register import register_layer
from torch_geometric.nn import Linear as Linear_pyg
from torch_geometric.graphgym.models.layer import new_layer_config, MLP

class GINConvLayer(nn.Module):
    """Graph Isomorphism Network layer.
    """
    def __init__(self, dim_in, dim_out, dropout, residual, cfg=None):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dropout = dropout
        self.residual = residual

        # this was changed to use the MLP implementation, previously there was no dropout and no configurable batchnorm, numlayers 2 means there is one dedicated hidden layer
        #gin_nn = MLP(in_channels=dim_in, out_channels=dim_out, hidden_channels=dim_out, num_layers=2, dropout=dropout, act='relu', norm=None)
        gin_nn = MLP(new_layer_config(dim_in, dim_out, 2, has_act=True, has_bias=True, cfg=cfg))
        self.model = pyg_nn.GINConv(gin_nn)

    def forward(self, batch):
        x_in = batch.x

        batch.x = self.model(batch.x, batch.edge_index)

        if self.residual:
            batch.x = x_in + batch.x  # residual connection

        return batch


@register_layer('gin_conv')
class GINConvGraphGymLayer(nn.Module):
    """Graph Isomorphism Network layer.
    """
    def __init__(self, layer_config: LayerConfig, **kwargs):
        super().__init__()
        gin_nn = nn.Sequential(
            Linear_pyg(layer_config.dim_in, layer_config.dim_out), nn.ReLU(),
            Linear_pyg(layer_config.dim_out, layer_config.dim_out))
        self.model = pyg_nn.GINConv(gin_nn)

    def forward(self, batch):
        batch.x = self.model(batch.x, batch.edge_index)
        return batch

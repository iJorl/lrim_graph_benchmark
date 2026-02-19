import torch
import torch_geometric.graphgym.models.head  # noqa, register module
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import FeatureEncoder, GNNPreMP
from torch_geometric.graphgym.models.layer import MLP
from torch_geometric.graphgym.register import register_network
from grit.layer.gatedgcn_layer import ResGatedGCNConvLayer
from grit.layer.gatedgcn_layer import GatedGCNLayer
from grit.layer.gine_conv_layer import GINEConvLayer
from grit.layer.gin_layer import GINConvLayer
from grit.layer.gcn_conv_layer import GCNConvLayer

from torch_geometric.graphgym.models.layer import new_layer_config


@register_network('custom_gnn')
class CustomGNN(torch.nn.Module):
    """
    GNN model that customizes the torch_geometric.graphgym.models.gnn.GNN
    to support specific handling of new conv layers.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.encoder = FeatureEncoder(dim_in)
        dim_in = self.encoder.dim_in

        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = MLP(
            new_layer_config(dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp,
                             has_act=True, has_bias=True, cfg=cfg))


            dim_in = cfg.gnn.dim_inner

        assert cfg.gnn.dim_inner == dim_in, \
            "The inner and hidden dims must match."

        conv_model = self.build_conv_model(cfg.gnn.layer_type)
        layers = []
        for _ in range(cfg.gnn.layers_mp):
            layers.append(conv_model(dim_in,
                                     dim_in,
                                     dropout=cfg.gnn.dropout,
                                     residual=cfg.gnn.residual, 
                                     cfg=cfg))

        self.gnn_layers = torch.nn.Sequential(*layers)

        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=cfg.gnn.dim_inner, dim_out=dim_out)

    def build_conv_model(self, model_type):
        if model_type == 'gatedgcnconv':
            return GatedGCNLayer
        elif model_type == 'gineconv':
            return GINEConvLayer
        elif model_type == 'resgatedgcnconv':
            return ResGatedGCNConvLayer
        elif model_type == 'gcnconv':
            return GCNConvLayer
        elif model_type == 'ginconv':
            return GINConvLayer
        else:
            raise ValueError("Model {} unavailable".format(model_type))

    def forward(self, batch):
        for module in self.children():
            batch = module(batch)
        return batch

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.graphgym.register as register
import torch_geometric.nn as pyg_nn
from torch_geometric.graphgym.models.layer import LayerConfig
from torch_geometric.graphgym.register import register_layer
from torch_scatter import scatter

import torch_scatter
from torch_geometric.nn.norm import PairNorm

from ..layer.equivariant_ds import EquivariantDS
from torch_geometric.utils import to_dense_batch


# Code is taken from https://openreview.net/forum?id=NmcOAwRyH5, Understanding Virtual Nodes: Oversquashing and Node Heterogeneity ICLR 2025

class GatedGCNLayerVN(pyg_nn.conv.MessagePassing):
    """
        GatedGCN layer
        Residual Gated Graph ConvNets
        https://arxiv.org/pdf/1711.07553.pdf
    """
    
    def __init__(self, in_dim, out_dim, dropout, dropout_global, pooling_layer, 
                 residual, add_layer_pooling, add_feedforward, 
                 add_norm_weighting, act='relu',
                 equivstable_pe=False, **kwargs):
        super().__init__(**kwargs)
        self.activation = register.act_dict[act]
        self.A = pyg_nn.Linear(in_dim, out_dim, bias=True)
        self.B = pyg_nn.Linear(in_dim, out_dim, bias=True)
        self.C = pyg_nn.Linear(in_dim, out_dim, bias=True)
        self.D = pyg_nn.Linear(in_dim, out_dim, bias=True)
        self.E = pyg_nn.Linear(in_dim, out_dim, bias=True)

        # Handling for Equivariant and Stable PE using LapPE
        # ICLR 2022 https://openreview.net/pdf?id=e95i1IHcWj
        self.EquivStablePE = equivstable_pe
        if self.EquivStablePE:
            self.mlp_r_ij = nn.Sequential(
                nn.Linear(1, out_dim),
                self.activation(),
                nn.Linear(out_dim, 1),
                nn.Sigmoid())

        self.bn_node_x = nn.BatchNorm1d(out_dim)
        self.bn_edge_e = nn.BatchNorm1d(out_dim)
        self.act_fn_x = self.activation()
        self.act_fn_e = self.activation()
        self.dropout = dropout
        self.global_dropout = nn.Dropout(dropout_global)
        self.residual = residual
        self.e = None

        self.pooling_layer = pooling_layer
        self.add_layer_pooling = add_layer_pooling

        
        self.add_feedforward = add_feedforward
        self.add_norm_weighting = add_norm_weighting

        if self.add_layer_pooling == 'learnable_mean':
            self.layer_norm = pyg_nn.Linear(in_dim, in_dim, bias=True)

        if self.add_layer_pooling == 'pairnorm':
            self.pair_norm = PairNorm()

        if self.add_feedforward:
            # Feed Forward block.
            self.activation = F.relu
            self.ff_linear1 = nn.Linear(in_dim, in_dim * 2)
            self.ff_linear2 = nn.Linear(in_dim * 2, in_dim)
            self.norm2 = nn.BatchNorm1d(in_dim)
            self.ff_dropout1 = nn.Dropout(dropout)
            self.ff_dropout2 = nn.Dropout(dropout)

        if self.add_layer_pooling == 'VN':
            self.self_attn = EquivariantDS(in_dim, 1, reduction='mean', nonlinear='relu')

    def forward(self, batch):
        x, e, edge_index = batch.x, batch.edge_attr, batch.edge_index

        # if there are no edge_attr, we initialize it to ones, also added to make it compatible with graphgps interface
        if e is None:
            e = torch.ones((edge_index.size(1), x.size(1)), device=x.device)

        """
        x               : [n_nodes, in_dim]
        e               : [n_edges, in_dim]
        edge_index      : [2, n_edges]
        """
        if self.residual:
            x_in = x
            e_in = e

        Ax = self.A(x)
        Bx = self.B(x)
        Ce = self.C(e)
        Dx = self.D(x)
        Ex = self.E(x)

        # Handling for Equivariant and Stable PE using LapPE
        # ICLR 2022 https://openreview.net/pdf?id=e95i1IHcWj
        pe_LapPE = batch.pe_EquivStableLapPE if self.EquivStablePE else None

        x, e = self.propagate(edge_index,
                              Bx=Bx, Dx=Dx, Ex=Ex, Ce=Ce,
                              e=e, Ax=Ax,
                              PE=pe_LapPE)

        x = self.bn_node_x(x)
        e = self.bn_edge_e(e)

        x = self.act_fn_x(x)
        e = self.act_fn_e(e)

        x = F.dropout(x, self.dropout, training=self.training)
        e = F.dropout(e, self.dropout, training=self.training)

        if self.add_layer_pooling and self.add_layer_pooling != 'JK':
            indices = batch.batch.batch ## adapted to work with graphgps interface, its weird imo
            if self.add_layer_pooling == 'subtract_mean':
                x = x - torch_scatter.scatter(x, indices, dim = 0, reduce=self.pooling_layer)[indices]
            elif self.add_layer_pooling == 'add_mean':
                x = x + torch_scatter.scatter(x, indices, dim = 0, reduce=self.pooling_layer)[indices]
            elif self.add_layer_pooling == 'pairnorm':
                x = self.pair_norm(x, indices)
            elif self.add_layer_pooling == 'VN':
                x_dense, mask = to_dense_batch(x, indices)
                x_global = self.self_attn(x_dense, mask=mask)[mask]
                x = x + x_global 
            elif self.add_layer_pooling == 'learnable_mean':
                x_global = self.layer_norm(x)
                if self.add_norm_weighting:
                    sizes = torch.diff(batch.ptr)
                    deg_inv_sqrt = torch.pow(sizes, -0.5)
                    norm = deg_inv_sqrt
                    x_global = (norm * torch_scatter.scatter(x_global, indices, dim = 0, reduce=self.pooling_layer).T).T[indices]
                else:
                    x_global = torch_scatter.scatter(x_global, indices, dim = 0, reduce=self.pooling_layer)[indices]
                
                x_global = self.global_dropout(x_global)
                x = x + x_global        

        if self.residual:
            x = x_in + x
            e = e_in + e

        if self.add_feedforward:
            x = x + self._ff_block(x)
            x = self.norm2(x)

        if self.add_layer_pooling == 'JK':
            if 'layer_values' not in batch:
                batch.layer_values = [x_in]
                batch.layer_values.append(x)
            else:
                batch.layer_values.append(x)

        batch.x = x
        batch.edge_attr = e

        return batch

    def _ff_block(self, x):
        """Feed Forward block.
        """
        x = self.ff_dropout1(self.activation(self.ff_linear1(x)))
        return self.ff_dropout2(self.ff_linear2(x))

    def message(self, Dx_i, Ex_j, PE_i, PE_j, Ce):
        """
        {}x_i           : [n_edges, out_dim]
        {}x_j           : [n_edges, out_dim]
        {}e             : [n_edges, out_dim]
        """
        e_ij = Dx_i + Ex_j + Ce
        sigma_ij = torch.sigmoid(e_ij)

        # Handling for Equivariant and Stable PE using LapPE
        # ICLR 2022 https://openreview.net/pdf?id=e95i1IHcWj
        if self.EquivStablePE:
            r_ij = ((PE_i - PE_j) ** 2).sum(dim=-1, keepdim=True)
            r_ij = self.mlp_r_ij(r_ij)  # the MLP is 1 dim --> hidden_dim --> 1 dim
            sigma_ij = sigma_ij * r_ij

        self.e = e_ij
        return sigma_ij

    def aggregate(self, sigma_ij, index, Bx_j, Bx):
        """
        sigma_ij        : [n_edges, out_dim]  ; is the output from message() function
        index           : [n_edges]
        {}x_j           : [n_edges, out_dim]
        """
        dim_size = Bx.shape[0]  # or None ??   <--- Double check this

        sum_sigma_x = sigma_ij * Bx_j
        numerator_eta_xj = scatter(sum_sigma_x, index, 0, None, dim_size,
                                   reduce='sum')

        sum_sigma = sigma_ij
        denominator_eta_xj = scatter(sum_sigma, index, 0, None, dim_size,
                                     reduce='sum')

        out = numerator_eta_xj / (denominator_eta_xj + 1e-6)
        return out

    def update(self, aggr_out, Ax):
        """
        aggr_out        : [n_nodes, out_dim] ; is the output from aggregate() function after the aggregation
        {}x             : [n_nodes, out_dim]
        """
        x = Ax + aggr_out
        e_out = self.e
        del self.e
        return x, e_out
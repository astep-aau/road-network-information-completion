#src/ml/models/graphsage/graphsage_model.py

"""Imports"""
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGE(torch.nn.Module):
    """
    A graph neural network: it scores the road type of each segment from its own features and those of the segments
    it is connected to. Each SAGEConv layer mixes in the neighbours once, so with two layers a segment can receive
    information from segments up to two hops away, and with three layers up to three hops away.
    """
    def __init__(self, road_features, working_space, road_types, dropout, *, num_layers = 2):
        """
        road_features: The number of features each road segment has.
        working_space: The hidden size of each hidden layer.
        road_types:    The output layer produces one class score for each road type.
        dropout:       The share of values set to zero during training (e.g. 0.5 = half).
        num_layers:    The number of SAGEConv layers, including the output layer (2 or 3).
        """
        # Sets up torch.nn.Module, which keeps track of the layers' weights so the optimizer can train them
        super().__init__()

        if num_layers not in (2, 3):
            raise ValueError("GraphSAGE must have either 2 or 3 layers")

        self.layer1 = SAGEConv(in_channels = road_features, out_channels = working_space)

        # Optionally add another hidden layer to increase the message-passing reach by one hop.
        self.extra_hidden_layer = None

        if num_layers == 3:
            self.extra_hidden_layer = SAGEConv(in_channels = working_space, out_channels = working_space)

        self.layer2 = SAGEConv(in_channels = working_space, out_channels = road_types)
        self.dropout = dropout

    def forward(self, x, edge_index):
        """
        Runs the model once (PyTorch calls this when you write model(x, edge_index)).
        x: The features of every road segment from the graph builder (one row per segment).
        edge_index: The connected pairs of segments (2 rows: "from" and "to").
        Returns one row of class scores per segment.
        """
        x = self.layer1(x, edge_index)
        x = F.relu(x)

        # self.training comes from torch.nn.Module: model.train() sets it to True (dropout on),
        # model.eval() sets it to False (dropout off). Always call model.eval() before validation and testing.
        x = F.dropout(x, p = self.dropout, training = self.training)

        # Apply the additional hidden layer if the three-layer architecture is selected.
        if self.extra_hidden_layer is not None:
            x = self.extra_hidden_layer(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p = self.dropout, training = self.training)

        return self.layer2(x, edge_index)
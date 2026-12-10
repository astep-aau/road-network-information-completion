import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(torch.nn.Module):
    """A graph neural network: it scores the road type of each segment from its own features and those of the segments
    it is connected to. Each SAGEConv layer mixes in the neighbours once, so with two layers a segment also sees its
    neighbours' neighbours. It has the same two-layer shape as the MLP (mlp_model.py), so they can be compared.
    """
    def __init__(self, road_features, working_space, road_types, dropout):
        """
        road_features: The number of features each road segment has.
        working_space: The hidden size. The first layer describes each segment with this many learned numbers,
                       which the second layer uses to score the road types.
        road_types:    The second layer outputs one class score for each road type.
        dropout:       The share of values set to zero during training (e.g. 0.5 = half).
        """
        # Sets up torch.nn.Module, which keeps track of the layers' weights so the optimizer can train them
        super().__init__()
        self.layer1 = SAGEConv(in_channels=road_features, out_channels=working_space)
        self.layer2 = SAGEConv(in_channels=working_space, out_channels=road_types)
        self.dropout = dropout

    def forward(self, x, edge_index):
        """Runs the model once (PyTorch calls this when you write model(x, edge_index)).
        x: The features of every road segment from the graph builder (one row per segment).
        edge_index: The connected pairs of segments (2 rows: "from" and "to").
        Returns one row of class scores per segment.
        """
        x = self.layer1(x, edge_index)
        x = F.relu(x)
        # self.training comes from torch.nn.Module: model.train() sets it to True (dropout on),
        # model.eval() sets it to False (dropout off). Always call model.eval() before validation and testing.
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.layer2(x, edge_index)

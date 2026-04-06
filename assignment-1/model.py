import torch.nn as nn
import torch
import torch.nn.functional as F


class Decoder(nn.Module):
    def __init__(
        self,
        dims,
        dropout=None,
        dropout_prob=0.1,
        norm_layers=(),
        latent_in=(),
        weight_norm=True,
        use_tanh=True
    ):
        super(Decoder, self).__init__()

        ##########################################################
        # <================START MODIFYING CODE<================>
        ##########################################################
        # **** YOU SHOULD IMPLEMENT THE MODEL ARCHITECTURE HERE ****
        # Define the network architecture based on the figure shown in the assignment page.
        # Read the instruction carefully for layer details.
        # Pay attention that your implementation should include FC layers, weight_norm layers,
        # Leaky ReLU layers, Dropout layers and a tanh layer.
        #self.fc = nn.Linear(3, 1)
        #self.dropout_prob = dropout_prob
        #self.th = nn.Tanh()
        

        self.dropout_prob = dropout_prob

        self.fc_layers = nn.ModuleList()
        self.dropouts = nn.Dropout(p=self.dropout_prob)

        self.leaky_relu_slope = 0.01

        layer_dims = [3,512,512,512,509,512,512,512]
        for i in range(len(layer_dims)-1):
            in_dim = layer_dims[i]
            out_dim = layer_dims[i+1]

            if i == 4:
                in_dim = 512

            linear = nn.Linear(in_dim,out_dim)

            if weight_norm:
                linear = nn.utils.weight_norm(linear)
            self.fc_layers.append(linear)

        self.final_fc = nn.Linear(512,1)

        self.tanh = nn.Tanh()

        # ***********************************************************************
        ##########################################################
        # <================END MODIFYING CODE<================>
        ##########################################################
    
    # input: N x 3
    def forward(self, input):

        ##########################################################
        # <================START MODIFYING CODE<================>
        ##########################################################
        # **** YOU SHOULD IMPLEMENT THE FORWARD PASS HERE ****
        # Based on the architecture defined above, implement the feed forward procedure
        #x = self.fc(input)
        #x = self.th(x)
        x = input
        input_point = x  # Save original input (x, y, z) for skip connection

        for i, layer in enumerate(self.fc_layers):
            x = layer(x)
            x = F.leaky_relu(x, negative_slope=self.leaky_relu_slope)
            x = F.dropout(x, p=self.dropout_prob, training=self.training)

            # After the 4th FC (i == 3), concatenate original input
            if i == 3:
                x = torch.cat([x, input_point], dim=-1)

        x = self.final_fc(x)
        x = self.tanh(x)
        return x
        # ***********************************************************************
        ##########################################################  
        # <================END MODIFYING CODE<================>
        ##########################################################

        return x

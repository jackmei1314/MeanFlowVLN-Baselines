import torch
import torch.nn as nn
import torch.nn.functional as F
from gym import Space
from Model.encoders.resnet_encoders import TorchVisionResNet50, TorchVisionResNet50Place365, VlnResnetDepthEncoder
from Model.encoders.instruction_encoder import InstructionEncoder, InstructionBertEncoder
from Model.encoders.rnn_state_encoder import build_rnn_state_encoder


class direction_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.direction_embedding = nn.Linear(2, 256)

    def forward(self, direction):
        return self.direction_embedding(direction)
    

class Seq2SeqNet(nn.Module):
    #
    def __init__(
        self, args_params, observation_space: Space, num_actions, 
        device=torch.device("cpu"),
    ):
        super().__init__()

        self.args_params = args_params
        self.device = device

        # Init the instruction encoder 1
        if args_params.tokenizer_use_bert:
            self.instruction_encoder = InstructionBertEncoder(args_params)
        else:
            self.instruction_encoder = InstructionEncoder(args_params)

        # direction model
        self.dire_model = direction_model()

        # Init the RGB visual encoder 3
        if args_params.rgb_encoder_use_place365:
            self.rgb_encoder = TorchVisionResNet50Place365(args_params,
                observation_space, device,
            )
        else:
            self.rgb_encoder = TorchVisionResNet50(args_params,
                observation_space, device,
            )

        if args_params.SEQ2SEQ_use_prev_action:
            self.prev_action_embedding = nn.Embedding(num_actions + 1, 32)

        # Init the RNN state decoder 4
        rnn_input_size = (
            self.instruction_encoder.output_size
            + self.rgb_encoder.output_size
            + 256
        )

        if args_params.SEQ2SEQ_use_prev_action:
            rnn_input_size += self.prev_action_embedding.embedding_dim

        self.state_encoder = build_rnn_state_encoder(
            input_size=rnn_input_size,
            hidden_size=512,
            num_layers=3,
        )

        self.progress_monitor = nn.Linear(
            self.state_encoder.hidden_size, 1
        )
        self.action_linear = nn.Linear(
            self.state_encoder.hidden_size, 3
        )

        self._init_layers()

        self.train()

    #
    @property
    def output_size(self):
        return self.state_encoder.hidden_size

    #
    @property
    def is_blind(self):
        return self.rgb_encoder.is_blind or self.depth_encoder.is_blind

    #
    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers

    #
    def _init_layers(self):
        nn.init.kaiming_normal_(
            self.progress_monitor.weight, nonlinearity="tanh"
        )
        nn.init.constant_(self.progress_monitor.bias, 0)

    
    def forward(self, instruction_embedding,  rgb_embedding, direction_embedding, rnn_states, prev_actions, masks):
        r"""
        instruction_embedding: [batch_size x INSTRUCTION_ENCODER.output_size]
        depth_embedding: [batch_size x DEPTH_ENCODER.output_size]
        rgb_embedding: [batch_size x RGB_ENCODER.output_size]
        """

        # instruction_embedding = self.instruction_encoder(observations)
        # rgb_embedding = self.rgb_encoder(observations)

        x = torch.cat(
            [instruction_embedding,  rgb_embedding, direction_embedding], dim=1
        )
        # print('x:',x.shape,instruction_embedding.shape,rgb_embedding.shape,direction_embedding.shape)

        if self.args_params.SEQ2SEQ_use_prev_action:
            prev_actions_embedding = self.prev_action_embedding(
                ((prev_actions.float() + 1) * masks).long().view(-1)
            )
            x = torch.cat([x, prev_actions_embedding], dim=1)

        x, rnn_states_out = self.state_encoder(x, rnn_states, masks)

        progress_hat = self.progress_monitor(x)
        action = self.action_linear(x)

        return x, action, progress_hat, rnn_states_out


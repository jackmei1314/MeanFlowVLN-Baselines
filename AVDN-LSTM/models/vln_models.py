import torch
from torch import nn
import numpy as np
import torch
import math
import torch.nn.functional as F
from models.encodings import PosEncoding
from models import model_util
from transformers import AutoModel
from models.Transformer import TransformerEncoder,TransformerEncoderLayer
from models.backboneV3 import Darknet

class BERTModel(nn.Module):
    def __init__(self,args):
        super(BERTModel, self).__init__()
        self.bert =  AutoModel.from_pretrained('bert-base-uncased')

        self.linears = nn.Sequential(nn.Linear(768, 64),
            # nn.BatchNorm1d(64, eps=1e-12),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 49),
            # nn.BatchNorm1d(768, eps=1e-12),
            nn.ReLU())
        
    def forward(self, ids, mask):
        bert_output = self.bert(ids,attention_mask=mask)
        sequence_output = bert_output['last_hidden_state']  
        cls_hidden = bert_output['pooler_output']
        linear_output = self.linears(cls_hidden)
        return sequence_output, linear_output, linear_output


class VISIONModel(nn.Module):
    def __init__(self,args):
        super(VISIONModel, self).__init__()
        self.model = Darknet(args.darknet_model_file, img_size=224)

  

    def forward(self, image):
        features = self.model(image)
 
        return features
    

class SoftDotAttention(nn.Module):
    '''Soft Dot Attention. 

    Ref: http://www.aclweb.org/anthology/D15-1166
    Adapted from PyTorch OPEN NMT.
    '''

    def __init__(self, dim):
        '''Initialize layer.'''
        super(SoftDotAttention, self).__init__()
        self.linear_in = nn.Linear(dim, dim, bias=False)
        self.sm = nn.Softmax(dim=1)
        self.linear_out = nn.Linear(dim * 2, dim, bias=False)
        self.tanh = nn.Tanh()

    def forward(self, h, context, mask=None): # context will be weighted and concat with h
        '''Propagate h through the network.

        h: batch x dim
        context: batch x seq_len x dim
        mask: batch x seq_len indices to be masked
        '''
        target = self.linear_in(h).unsqueeze(2)  # batch x dim x 1
        # Get attention
        attn = torch.bmm(context, target).squeeze(2)  # batch x seq_len
        if mask is not None:
            # -Inf masking prior to the softmax 
            attn.data.masked_fill_(mask, -float('inf'))              
        attn = self.sm(attn)
        attn3 = attn.view(attn.size(0), 1, attn.size(1))  # batch x 1 x seq_len

        weighted_context = torch.bmm(attn3, context).squeeze(1)  # batch x dim
        lang_embeds = torch.cat((weighted_context, h), 1)

        lang_embeds = self.tanh(self.linear_out(lang_embeds))
        return lang_embeds, attn
    


class ActionModel(nn.Module):
    def __init__(self, args,  hidden_size=768, 
                      dropout_ratio = 0.5, im_channel_size=512, im_feature_size = 49, embedding_size = 32):
        super().__init__()
        print('\nInitalizing the CLIP_LSTM model ...')
        
        self.args = args
        self.direction_embedding = nn.Linear(2, embedding_size)
        self.pos_embedding = nn.Linear(2, embedding_size)

        self.attention_layer_lang = SoftDotAttention(hidden_size)
        self.attention_layer_vision_lang = SoftDotAttention(hidden_size)
        self.attention_layer_vision = SoftDotAttention(im_feature_size)
        self.vision_lstm = nn.LSTMCell(im_feature_size, 576)

        self.drop = nn.Dropout(p=0.2)
        self.direct_lstm = nn.LSTMCell(embedding_size, 192)
        
        self.decoder_2_action_full = nn.Sequential(
            nn.Linear(hidden_size, 256),
            # nn.BatchNorm1d(64, eps=1e-12),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 32),
            # nn.BatchNorm1d(64, eps=1e-12),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 4),
            # nn.BatchNorm1d(768, eps=1e-12),
            )


    def forward(self, direction, im_feature, cls_hidden, lang_feature, h_0=None, c_0=None, hh_0=None, cc_0=None):
        # image_embeds = self.vision_conv(im_embeds)
        # Size([8, 512, 7,7])
        im_feature=im_feature.view(im_feature.size(0), im_feature.size(1), -1)
        input_lstm_0, beta = self.attention_layer_vision(cls_hidden, im_feature)
        drop = self.drop(input_lstm_0)
        
        if hh_0 is None or cc_0 is None:
            hh_1,cc_1 = self.vision_lstm(drop)
        else:
            hh_1,cc_1 = self.vision_lstm(drop, (hh_0,cc_0))
       
        direction_embeds = self.direction_embedding(direction)   # (batch, embedding_size)

        # batch_size * 37888
        if h_0 is None or c_0 is None:
            h_1,c_1 = self.direct_lstm(direction_embeds)
        else:
            h_1,c_1 = self.direct_lstm(direction_embeds, (h_0,c_0))

        action_module_input, alpha = self.attention_layer_lang(torch.cat((h_1,hh_1), 1),
                                                        lang_feature) 
        # lang_embeds torch.Size([6, 768])
        # h_sali = self.decoder_to_sali(im_embeds).squeeze(2)
        # # batch_size * 197
        
        # lang_embeds = self.fc(lang_embeds)
        output = self.decoder_2_action_full(action_module_input)

        return h_1, c_1, hh_1, cc_1, output
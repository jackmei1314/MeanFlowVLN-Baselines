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
import torchvision.models as models

    
class BERTModel(nn.Module):
    def __init__(self,args):
        super(BERTModel, self).__init__()
        self.bert =  AutoModel.from_pretrained('bert-base-uncased')

        self.linears = nn.Sequential(nn.Linear(768, 128))
        
    def forward(self, ids, mask):
        bert_output = self.bert(ids,attention_mask=mask)
        cls_hidden = bert_output['pooler_output']
        linear_output = self.linears(cls_hidden)
        return linear_output

# class BERTModel(nn.Module):
#     def __init__(self,args):
#         super(BERTModel, self).__init__()

#         embedding_size = 50
#         hidden_size = 128
#         bidirectional = False
        
#         self.embedding_layer = AutoModel.from_pretrained('bert-base-uncased')
#         self.encoder_rnn = nn.LSTM(
#             input_size=embedding_size,
#             hidden_size=hidden_size,
#             bidirectional=bidirectional,
#         )
#         self.drop = nn.Dropout(p=0.25)
#         self.fc = nn.Sequential(
#             nn.Linear(
#                 self.embedding_layer.config.hidden_size,
#                 embedding_size,
#             ),
#             nn.Tanh(),
#         )

#     def forward(self, ids, mask):
        
#         lengths = (ids != 0.0).long().sum(dim=1)

#         # self.embedding_layer.eval()
#         # with torch.no_grad():
#         #     embedded = self.embedding_layer(ids, mask)
#         #     embedded = embedded[0]
#         #     # print(embedded.shape)

#         embedded = self.embedding_layer(ids, mask)
#         # embedded = embedded[0]
#         print(embedded.shape)

#         # embedded = self.drop(embedded)

#         embedded = self.fc(embedded)

#         packed_seq = nn.utils.rnn.pack_padded_sequence(
#             embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
#         )
#         # packed_seq = embedded
#         # print('packed_seq:',packed_seq.shape)

#         output, final_state = self.encoder_rnn(packed_seq)
#         final_state = final_state[0]
#         print('final_state:',final_state.shape)
#         return final_state.squeeze(0)


class VISIONModel(nn.Module):
    def __init__(self,args):
        super(VISIONModel, self).__init__()
        self.resnet_layer_size = 2048
        linear_layer_input_size = self.resnet_layer_size
        output_size = 256

        self.cnn = models.resnet50(pretrained=True)
        # # disable gradients for resnet, params frozen
        # for param in self.cnn.parameters():
        #     param.requires_grad = False
        # self.cnn.eval()

        self.cnn.fc = nn.Identity()
        self.fc = nn.Linear(linear_layer_input_size, output_size)
        self.activation = nn.ReLU()


    def forward(self, image):
        resnet_output = self.cnn(image)
        return self.activation(
                self.fc(torch.flatten(resnet_output, 1))
        )

    
    
class ActionModel(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.args = args
        # direction model
        self.dire_model = direction_model(self.args).to(args.device_id)

        self.num_recurrent_layers = 3

        input_size = 640
        hidden_size = 512
        num_layers = 3
        
        self._hidden_size = hidden_size
        self.rnn = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.progress_monitor = nn.Linear(
            self.rnn.hidden_size, 1
        )
        self.action_linear = nn.Linear(
            self.rnn.hidden_size, 3
        )

    def forward(self, **inputs):
        direction, im_feature_g = inputs['directions'][-1], inputs['frames'][-1]
        direction_g = self.dire_model(direction)
        inputs['frames'][-1] = im_feature_g
        inputs['directions'][-1] = direction_g

        # print(inputs['lang'].shape,  im_feature_g.shape, direction_g.shape)
        x = torch.cat(
            [inputs['lang'],  im_feature_g, direction_g], dim=1
        )
        x, rnn_states_out = self.rnn(x, inputs['rnn_states'] )

        progress_hat = self.progress_monitor(x)
        action = self.action_linear(x)
        return action, progress_hat, rnn_states_out, direction_g, im_feature_g
    

    
class RotatedDetectionHead(nn.Module):
    def __init__(self, hidden_dim, num_queries, num_classes):
        """
        Args:
            hidden_dim: ViT 输出的特征维度
            num_queries: 检测框数量 (DETR 风格)
            num_classes: 类别数（含背景）
        """
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        # 可学习查询 (DETR 风格)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        
        # 检测头
        self.cls_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.reg_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 5),  # (cx, cy, w, h, θ)
            nn.Sigmoid()  # 归一化到 [0,1] (需根据数据集调整)
        )
        
        # 角度参数化 (可选)
        self.angle_scale = nn.Parameter(torch.tensor([1.0]))  # 学习角度缩放因子

    def forward(self, vit_features):
        """
        Args:
            vit_features: ViT 输出特征 [batch_size, num_patches + 1, hidden_dim]
        Returns:
            pred_logits: 分类logits [batch_size, num_queries, num_classes]
            pred_boxes: 旋转框参数 [batch_size, num_queries, 5] (x,y,w,h,θ)
        """
        patch_features = vit_features.unsqueeze(1)
        # 移除 [CLS] token 并重整特征
        # patch_features = vit_features[:, 1:, :]  # [b, n_patches, d]
        b, n, d = patch_features.shape
        
        # 可学习查询 [num_queries, d] -> [b, num_queries, d]
        queries = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        
        # 特征交互 (简化版 cross-attention)
        attn = torch.einsum('bnd,bqd->bnq', patch_features, queries) / math.sqrt(d)
        attn = F.softmax(attn, dim=1)
        fused_features = torch.einsum('bnq,bnd->bqd', attn, patch_features)
        
        # 预测
        pred_logits = self.cls_head(fused_features)
        
        # 回归预测 (x,y,w,h 归一化到 [0,1], θ 到 [-π/2, π/2])
        pred_boxes = self.reg_head(fused_features)
        return {
            "pred_logits" :pred_logits, 
            "pred_boxes":  pred_boxes[..., :4],
            "pred_angle":  pred_boxes[..., 4].unsqueeze(-1) * math.pi
        }
    

class head_model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.detect = RotatedDetectionHead(hidden_dim=args.demb, num_queries=60, num_classes=60)
        # action prediction;
        self.action_backbone = nn.Sequential(
            nn.Linear(args.demb, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 4) )
        

    def forward(self, action_decoder_input, decoder_input):
        bbox_output = self.detect(decoder_input)
        # position predicton;
        position_output = self.action_backbone(action_decoder_input)
        return position_output,bbox_output
    
    
class direction_model(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.direction_embedding = nn.Linear(2, args.demb)

    def forward(self, direction):
        return self.direction_embedding(direction)
    
    
class EncoderVL(nn.Module):
    def __init__(self, args):
        """
        transformer encoder for language, frames and action inputs
        """
        super(EncoderVL, self).__init__()
        self.args = args
        # transofmer layers
        mlp_ratio = 1
        encoder_layer = TransformerEncoderLayer(
            args.demb,
            args.encoder_heads,
            args.demb * mlp_ratio,
            args.dropout_transformer_encoder,
        )
        self.enc_transformer = TransformerEncoder(encoder_layer, args.encoder_layers)

        # how many last actions to attend to
        self.num_input_actions = args.num_input_actions

        # encodings
        self.enc_pos = PosEncoding(args.demb)
        self.enc_pos_learn = None
        self.enc_token = None
        self.enc_layernorm = nn.LayerNorm(args.demb)
        self.enc_dropout = nn.Dropout(args.dropout_emb, inplace=True)

    def forward(
            self,
            emb_lang,
            emb_frames,
            emb_directions,
            lengths
    ):
        """
        pass embedded inputs through embeddings and encode them using a transformer
        """
        length_max = np.max(lengths)
        # emb_lang is processed on each GPU separately so they size can vary
        length_lang = emb_lang.shape[1]
        # create a mask for padded elements
        length_mask_pad = length_lang + length_max * 2
        mask_pad = torch.zeros((len(emb_lang), length_mask_pad), device=emb_lang.device).bool()
        for i, l in enumerate(lengths):
            # mask padded frames
            mask_pad[i, (length_lang + l):(length_lang + length_max)] = True
            # mask padded directions
            mask_pad[i, (length_lang + length_max + l):] = True
        
        # encode the inputs
        emb_all = self.encode_inputs(emb_lang, emb_frames, emb_directions, length_lang)

        # create a mask for attention (prediction at t should not see frames at >= t+1)
        mask_attn = model_util.generate_attention_mask(
            length_lang,
            length_max,
            emb_all.device,
        )
        # print('here0:',mask_attn.shape, mask_pad.shape)
        # mask_attn: [len, len], len=language_len+vision_len+actin_len
        # [len, len] -> [bs*n_head,len,len]
        mask_attn = mask_attn.unsqueeze(0).repeat(emb_lang.shape[0] * self.args.encoder_heads, 1, 1)
        output = self.enc_transformer(emb_all.transpose(0, 1), mask_attn, mask_pad).transpose(0, 1)
        
        return output, mask_pad

    def encode_inputs(self, emb_lang, emb_frames, emb_directions, lengths_lang):
        """
        add encodings (positional, token and so on)
        """

        emb_lang, emb_frames, emb_directions = self.enc_pos(
            emb_lang, emb_frames, emb_directions, lengths_lang
        )

        emb_cat = torch.cat((emb_lang, emb_frames, emb_directions), dim=1)
        emb_cat = self.enc_layernorm(emb_cat)
        emb_cat = self.enc_dropout(emb_cat)
        return emb_cat

    
class cross_vision_lang_model(nn.Module):
    def __init__(self, args):
        """
        transformer agent
        """
        super().__init__()
        self.args = args

        # multi-modal fusion;
        self.encoder_vl = EncoderVL(args)


    def forward(self, **inputs):
        """
        forward the model for multiple time-steps (used for training)
        """
        # [bs,l,dim]
        emb_lang = inputs["lang"]
        # [ [bs,768] [bs,768],... ]
        im_features = inputs["frames"]
        # [ [bs,768] [bs,768],... ]
        direct_features = inputs["directions"]
        
        emb_frames = torch.stack(im_features, dim=1)
        emb_directions = torch.stack(direct_features, dim=1)

        # concatenate language, frames and actions and add encodings
        encoder_out, _ = self.encoder_vl(
            emb_lang,
            emb_frames,
            emb_directions,
            inputs['lenths'])
        
        # print('encoder_out:',encoder_out.shape)
        # use outputs corresponding to last visual frames for prediction only
        encoder_out_visual = encoder_out[:, emb_lang.shape[1] + np.max(inputs['lenths']) - 1]
        encoder_out_direction = encoder_out[:, emb_lang.shape[1] + 2 * np.max(inputs['lenths']) - 1]
        # print('encoder_out_visual:',encoder_out_visual.shape,emb_lang.shape[1])
        # get the output actions
        decoder_input = encoder_out_visual.reshape(-1, self.args.demb)
        action_decoder_input = encoder_out_direction.reshape(-1, self.args.demb)
        return action_decoder_input,decoder_input


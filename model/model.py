from transformers import PretrainedConfig
import torch
import math
import torch.nn as nn
from typing import Optional, Tuple, Union
from torch.nn import functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


class RMSNorm(nn.Module):
    def __init__(self,dim:int,eps:float=1e-5):
        super().__init__()
        self.eps=eps
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self,x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)

    def forward(self,x):
        return self.weight * self._norm(x.float()).type_as(x)


def percompute_freqs_cis(dim:int,end:int=int(32*1024),rope_base:float=1e6, rope_scaling:Optional[dict]=None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0

    if rope_scaling is not None:
        orig_max,factor,beta_fast,beta_slow = (
            rope_scaling["original_max_position_embeddings"],
            rope_scaling["factor"],
            rope_scaling["beta_fast"],
            rope_scaling["beta_slow"],
        )

        # 推断长度大于训练长度，使用缩放
        if end > orig_max:
            inv_dim=lambda b:(dim*math.log(orig_max/(b*2*math.pi)))/(2*math.log(rope_base))
            # 划分高低维
            # low：不需要缩放的高频部分
            # hight：需要缩放的低频部分
            low,high = (max(math.floor(inv_dim(beta_fast)),0), min(math.ceil(inv_dim(beta_slow)),dim//2))
            # 计算缩放因子
            # low之前，ramp为0，high之后，ramp为1，中间线性变化
            ramp = torch.clamp((torch.arange(dim // 2, device = freqs.device).float() - low)/max(high-low,0.001),0,1)

            freqs = freqs*(1-ramp+ramp/factor)

        # 根据end,生成位置索引t
    t = torch.arange(end, device=freqs.device).float()

    # 计算外积，将t和频率部分相乘，得到每个位置的旋转角度
    freqs = torch.outer(t, freqs).float()

    freqs_cos = (
        torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    )

    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor

    return freqs_cos, freqs_sin


# 编写RoPE
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # [a,b] -> [-b,a]
    def rotate_half(x):
        # x.shape[-1]去除最后一维，x[..., : x.shape[-1] // 2]表示前半部分，x[..., x.shape[-1] // 2 :]表示后半部分
        return torch.cat(
            (-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim = -1
        )

    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


def repeat_kv(x:torch.Tensor, n_rep:int)->torch.Tensor:
    bs,slen,num_key_value_heads,head_dim = x.shape
    if n_rep == 1:
        return x
    return x[:,:,:,None,:].expand(bs,slen,num_key_value_heads,n_rep,head_dim).reshape(bs,slen,num_key_value_heads*n_rep,head_dim)


class Attention(nn.Module):
    def __init__(self, args:MokioMindConfig):
        super().__init__()

        self.num_key_vlaue_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads

        assert args.hidden_size % args.num_attention_heads == 0, "hidden_size must be divisible by num_attention_heads"

        self.n_local = args.num_attention_heads
        self.n_rep = self.n_local // self.num_key_vlaue_heads
        self.head_dim = args.hidden_size // args.num_attention_heads

        self.q_proj = nn.Linear(args.hidden_size,args.num_attention_heads*self.head_dim,bias=False)
        self.k_proj = nn.Linear(args.hidden_size,self.num_key_vlaue_heads*self.head_dim,bias=False)
        self.v_proj = nn.Linear(args.hidden_size,self.num_key_vlaue_heads*self.head_dim,bias=False)

        self.o_proj = nn.Linear(args.num_attention_heads*self.head_dim,args.hidden_size,bias=False)


        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.droupout = args.dropout

        self.flash=hasattr(torch.nn.functional,'scaled_dot_product_attention') and args.flash_attention

    def forward(self, x:torch.Tensor,position_embdding:Tuple[torch.Tensor,torch.Tensor],past_key_value:Optional[Tuple[torch.Tensor,torch.Tensor]]=None,use_cache=False, attention_mask:Optional[torch.Tensor]=None,):
        # 投影，计算Q K V 
        bsz, seq_len,_=x.shape
        xq,xk,xv = self.q_proj(x),self.k_proj(x),self.v_proj(x)
        # 把输入拆分成多个头，用view
        xq = xq.view(bsz, seq_len, self.n_local, self.head_dim)
        xk = xk.view(bsz, seq_len, self.num_key_vlaue_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.num_key_vlaue_heads, self.head_dim)
        # q和k，使用roPE
        cos,sin = position_embdding
        xq,xk=apply_rotary_pos_emb(xq,xk,cos[:seq_len],sin[:seq_len])
        # 对于k和v，使用repeat（注意力使用kv cache）
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_key_value = (xk, xv) if use_cache else None

        xq,xk,xv = (
            xq.transpose(1,2),

            repeat_kv(xk,self.n_rep).transpose(1,2),
            repeat_kv(xv,self.n_rep).transpose(1,2),
        )
        # 进行attention计算，
        if self.flash and seq_len > 1 and past_key_value is None and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                attn_mask=None,
                dropout_p=self.droupout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores+torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=scores.device), diagonal=1
                                       ).unsqueeze(0).unsqueeze(0)
        # 最后拼接头，输出投影，返回
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask
            # else:
            scores = F.softmax(scores.float(),dim=-1).type_as(xq)
            scores= self.attn_dropout(scores)
            output = scores @ xv
        
        output= output.transpose(1,2).reshape(bsz, seq_len,-1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_key_value


class FeedForward(nn.Module):
    # 初始化
    def __init__(self, args:MokioMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size*8/3)
            args.intermediate_size = 64*((intermediate_size+64-1)//64)
    # 升维
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
    # 降维
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
    # 门控
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
    # dropout
        self.dropout = nn.Dropout(args.dropout)
    # 激活函数
        self.act_fn = ACT2FN[args.hidden_act]
    # 前向传播
    def forward(self, x):
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))

    
# block
class MokioMindBlock(nn.Module):
    def __init__(self, layer_id:int, config:MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self,hidden_states,position_embdding,past_key_value=None,use_cache=False,attention_mask=None):
        residual = hidden_states
        hidden_states,present_key_value = self.attn(
            self.input_layernorm(hidden_states),
            position_embdding,
            past_key_value=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

# model
class MokioMindModel(nn.Module):
    def __init__(self, config:MokioMindConfig):
        super().__init__()
        self.vocab_size,self.num_hidden_layers=(
            config.vocab_size,
            config.num_hidden_layers
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [MokioMindBlock(i,config) for i in range(self.num_hidden_layers)]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # RoPE预计算
        freqs_cos, freqs_sin = percompute_freqs_cis(
            dim=config.hidden_size//config.num_attention_heads,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling
        )

        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
            use_cache: Optional[bool] = False,
            **kwargs,
    ):
        batch_size,seq_len = input_ids.shape

        if  hasattr(
            past_key_values, "layers"
        ):
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)

        start_pos = (
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )

        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embdding = (
            self.freqs_cos[start_pos : start_pos + seq_len],
            self.freqs_sin[start_pos : start_pos + seq_len]
        )

        presents=[]

        for layer_idx, (layer, past_key_value) in enumerate(
            zip(self.layers, past_key_values)
        ):
            hidden_states, present = layer(
                hidden_states,
                position_embdding,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)

        return hidden_states, presents

class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig

    def __init__(self, config: MokioMindConfig):
        self.config = config
        super().__init__(config)
        self.model = MokioMindModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # 权重共享
        # 输出层权重和嵌入层权重共享
        self.model.embed_tokens.weight = self.lm_head.weight
        self.OUTPUT = CausalLMOutputWithPast()

    def forward(self,input_ids: Optional[torch.LongTensor] = None, 
                attention_mask: Optional[torch.FloatTensor] = None, 
                labels: Optional[torch.LongTensor] = None,
                past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None, 
                use_cache: Optional[bool] = False, 
                logits_to_keep:Union[int,torch.Tensor]=0,
                **args):
        hidden_states, past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
            )
        logits = self.lm_head(hidden_states)[:, slice_indices, :]

        loss = None
        if labels is not None:
            # 自回归错位预测：用前 L-1 个位置的 logits 预测后 L-1 个位置的真实 token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
        )
        output.aux_loss = 0.0
        return output
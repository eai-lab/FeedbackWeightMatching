import torch
from tqdm import tqdm
import os
import hydra
import sys
import datetime
import logging
from typing import Optional, Set, Tuple, Union, Callable, Type
from functools import partial

from omegaconf import DictConfig

import math
import torch
import torch.nn.functional as F
from torch import nn
from utils import green
import pickle
    
from data.utils import get_dataloader
from utils import (manual_seed, green, seed_worker, add_file_logger)

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from timm.layers import PatchEmbed, DropPath, \
    trunc_normal_, resample_abs_pos_embed, \
    get_act_layer, get_norm_layer, LayerType, helpers
from timm.models._manipulate import named_apply
import timm

def init_weights_vit_timm(module: nn.Module, name: str = '') -> None:
    """ ViT weight initialization, original timm impl (for reproducibility) """
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif hasattr(module, 'init_weights'):
        module.init_weights()
        
    
class Attention(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            feedback_matrix = None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.feedback_matrix = feedback_matrix

    def forward(self, x: torch.Tensor, nth: int) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        if nth !=0:
            feedout = x @ ((self.feedback_matrix[3*nth].t()) @ self.feedback_matrix[3*nth-1]).t()
        x = self.proj(x)
        loss = 0
        if nth !=0:
            loss = torch.nn.MSELoss()(x, feedout)

        x = self.proj_drop(x)
        return x, loss


class Mlp(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            use_conv=False,
            feedback_matrix=None,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = helpers.to_2tuple(bias)
        drop_probs = helpers.to_2tuple(drop)
        linear_layer = partial(nn.Conv2d, kernel_size=1) if use_conv else nn.Linear

        self.fc1 = linear_layer(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = linear_layer(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])
        self.feedback_matrix = feedback_matrix

    def forward(self, res: torch.Tensor, nth: int) -> torch.Tensor:
        feedout = res @ ((self.feedback_matrix[3*nth+1].t()) @ self.feedback_matrix[3*nth]).t()
        x = self.fc1(res)
        loss = torch.nn.MSELoss()(feedout,x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        
        feedout = x @ ((self.feedback_matrix[3*nth+2].t()) @ self.feedback_matrix[3*nth+1]).t()
        x = self.fc2(x)
        loss = loss + torch.nn.MSELoss()(feedout,x)

        x = self.drop2(x)
        x = x + res
       
        return x, loss
    

class LayerScale(nn.Module):
    def __init__(
            self,
            dim: int,
            init_values: float = 1e-5,
            inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
            mlp_layer: nn.Module = Mlp,
            feedback_matrix = None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            feedback_matrix=feedback_matrix
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
            feedback_matrix = feedback_matrix,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, nth: int) -> torch.Tensor:
        x, attn_loss = self.attn(self.norm1(x), nth)
        x = x + self.drop_path1(self.ls1(x))
        x, mlp_loss = self.mlp(self.norm2(x), nth)
        x = self.drop_path2(self.ls2(x))
        return x, attn_loss+mlp_loss



class VisionTransformer(nn.Module):
    """ Vision Transformer

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929
    """
    def __init__(
            self,
            log,
            img_size: Union[int, Tuple[int, int]] = 224,
            patch_size: Union[int, Tuple[int, int]] = 16,
            in_chans: int = 3,
            num_classes: int = 1000,
            global_pool: Literal['', 'avg', 'avgmax', 'max', 'token', 'map'] = 'token',
            embed_dim: int = 768,
            depth: int = 12,
            num_heads: int = 12,
            mlp_ratio: float = 4.,
            qkv_bias: bool = True,
            qk_norm: bool = False,
            init_values: Optional[float] = None,
            class_token: bool = True,
            pos_embed: str = 'learn',
            no_embed_class: bool = False,
            reg_tokens: int = 0,
            pre_norm: bool = False,
            final_norm: bool = True,
            fc_norm: Optional[bool] = None,
            dynamic_img_size: bool = False,
            dynamic_img_pad: bool = False,
            drop_rate: float = 0.,
            pos_drop_rate: float = 0.,
            patch_drop_rate: float = 0.,
            proj_drop_rate: float = 0.,
            attn_drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            weight_init: Literal['skip', 'jax', 'jax_nlhb', 'moco', ''] = '',
            fix_init: bool = False,
            embed_layer: Callable = PatchEmbed,
            norm_layer: Optional[LayerType] = None,
            act_layer: Optional[LayerType] = None,
            block_fn: Type[nn.Module] = Block,
            mlp_layer: Type[nn.Module] = Mlp,
            device = 'cpu',
            **kwarg
    ) -> None:
        """
        Args:
            img_size: Input image size.
            patch_size: Patch size.
            in_chans: Number of image input channels.
            num_classes: Number of classes for classification head.
            global_pool: Type of global pooling for final sequence (default: 'token').
            embed_dim: Transformer embedding dimension.
            depth: Depth of transformer.
            num_heads: Number of attention heads.
            mlp_ratio: Ratio of mlp hidden dim to embedding dim.
            qkv_bias: Enable bias for qkv projections if True.
            init_values: Layer-scale init values (layer-scale enabled if not None).
            class_token: Use class token.
            no_embed_class: Don't include position embeddings for class (or reg) tokens.
            reg_tokens: Number of register tokens.
            pre_norm: Enable norm after embeddings, before transformer blocks (standard in CLIP ViT).
            final_norm: Enable norm after transformer blocks, before head (standard in most ViT).
            fc_norm: Move final norm after pool (instead of before), if None, enabled when global_pool == 'avg'.
            drop_rate: Head dropout rate.
            pos_drop_rate: Position embedding dropout rate.
            attn_drop_rate: Attention dropout rate.
            drop_path_rate: Stochastic depth rate.
            weight_init: Weight initialization scheme.
            fix_init: Apply weight initialization fix (scaling w/ layer index).
            embed_layer: Patch embedding layer.
            norm_layer: Normalization layer.
            act_layer: MLP activation layer.
            block_fn: Transformer block layer.
        """
        super().__init__()
        assert global_pool in ('', 'avg', 'avgmax', 'max', 'token', 'map')
        assert class_token or global_pool != 'token'
        assert pos_embed in ('', 'none', 'learn')
        use_fc_norm = global_pool in ('avg', 'avgmax', 'max') if fc_norm is None else fc_norm
        norm_layer = get_norm_layer(norm_layer) or partial(nn.LayerNorm, eps=1e-6)
        act_layer = get_act_layer(act_layer) or nn.GELU

        self.log = log
        self.num_classes = num_classes
        self.global_pool = global_pool
        self.num_features = self.head_hidden_size = self.embed_dim = embed_dim  # for consistency with other models
        self.num_prefix_tokens = 1 if class_token else 0
        self.num_prefix_tokens += reg_tokens
        self.num_reg_tokens = reg_tokens
        self.has_class_token = class_token
        self.no_embed_class = no_embed_class  # don't embed prefix positions (includes reg)
        self.dynamic_img_size = dynamic_img_size
        self.grad_checkpointing = False
        self.mlp_ratio = mlp_ratio
        self.device = device
        self.depth = depth

        embed_args = {}
        if dynamic_img_size:
            # flatten deferred until after pos embed
            embed_args.update(dict(strict_img_size=False, output_fmt='NHWC'))
        self.patch_embed = embed_layer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            bias=not pre_norm,  # disable bias if pre-norm is used (e.g. CLIP)
            dynamic_img_pad=dynamic_img_pad,
            **embed_args,
        )
        num_patches = self.patch_embed.num_patches
        reduction = self.patch_embed.feat_ratio() if hasattr(self.patch_embed, 'feat_ratio') else patch_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.reg_token = nn.Parameter(torch.zeros(1, reg_tokens, embed_dim)) if reg_tokens else None
        embed_len = num_patches if no_embed_class else num_patches + self.num_prefix_tokens
        if not pos_embed or pos_embed == 'none':
            self.pos_embed = None
        else:
            self.pos_embed = nn.Parameter(torch.randn(1, embed_len, embed_dim) * .02)
        self.pos_drop = nn.Dropout(p=pos_drop_rate)
  
        self.patch_drop = nn.Identity()
        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        # init feedback
        self.set_feedback()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                init_values=init_values,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_layer=mlp_layer,
                feedback_matrix=self.feedback_matrix
            )
            for i in range(depth)])
        self.feature_info = [
            dict(module=f'blocks.{i}', num_chs=embed_dim, reduction=reduction) for i in range(depth)]
        self.norm = norm_layer(embed_dim) if final_norm and not use_fc_norm else nn.Identity()

        self.attn_pool = None
        self.fc_norm = norm_layer(embed_dim) if final_norm and use_fc_norm else nn.Identity()
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if weight_init != 'skip':
            self.init_weights(weight_init)
        

    def init_weights(self, mode: str = '') -> None:
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        if self.reg_token is not None:
            nn.init.normal_(self.reg_token, std=1e-6)
        named_apply(init_weights_vit_timm, self)

    @torch.jit.ignore
    def no_weight_decay(self) -> Set:
        return {'pos_embed', 'cls_token', 'dist_token'}

    def load_pretrained(self, pretrained_state_dict):
        print(f"load pre-trained weight...")
        
        model_state_dict = self.state_dict()
        
        for pre_key in list(pretrained_state_dict.keys()):
            if pre_key in model_state_dict:
                origin_value = model_state_dict[pre_key]
                pre_value = pretrained_state_dict[pre_key]
                if origin_value.size() != pre_value.size():
                    del pretrained_state_dict[pre_key]
                    self.log.info(f"{pre_key} is removed due to size mismatch")
            else:
                del pretrained_state_dict[pre_key]
                self.log.info(f"{pre_key} is removed because it is not in the model state dict")
                
        self.load_state_dict(pretrained_state_dict, strict=False)

    def set_feedback(self, feedback = None):
        self.n_dfas_per_layer = 3
        self.n_dfas = self.depth* self.n_dfas_per_layer
        self.log.info(green((f"Using {self.n_dfas} feedbacks for DFA")))
        
        
        feedback_matrix = []
        
        # init feedback
        for i in range(self.n_dfas):
            # 0 1 2 3 4 5
            if (i%self.n_dfas_per_layer)==(self.n_dfas_per_layer-2):
                Bl = torch.randn(self.num_classes, self.num_features * self.mlp_ratio)
            else:
                Bl = torch.randn(self.num_classes, self.num_features)
            Bl = nn.init.orthogonal_(Bl)
            Bl = torch.nn.functional.normalize(Bl, dim=1)
            print(f"{i} feedback shape : {Bl.shape}")
            
            # trainable parameter
            Bl = nn.Parameter(Bl,requires_grad=True)
            Bl = Bl.to(self.device)
            
            feedback_matrix.append(Bl)
        
        self.feedback_matrix = torch.nn.ParameterList(feedback_matrix)
        self.log.info(green((f"Making {len(feedback_matrix)} feedbacks for DFA")))
        return feedback_matrix


    def reset_classifier(self, num_classes: int, global_pool: Optional[str] = None):
        self.num_classes = num_classes
        if global_pool is not None:
            assert global_pool in ('', 'avg', 'avgmax', 'max', 'token', 'map')
            if global_pool == 'map' and self.attn_pool is None:
                assert False, "Cannot currently add attention pooling in reset_classifier()."
            elif global_pool != 'map' and self.attn_pool is not None:
                self.attn_pool = None  # remove attention pooling
            self.global_pool = global_pool
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()


    def _pos_embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is None:
            return x.view(x.shape[0], -1, x.shape[-1])

        if self.dynamic_img_size:
            B, H, W, C = x.shape
            prev_grid_size = self.patch_embed.grid_size
            pos_embed = resample_abs_pos_embed(
                self.pos_embed,
                new_size=(H, W),
                old_size=prev_grid_size,
                num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens,
            )
            x = x.view(B, -1, C)
        else:
            pos_embed = self.pos_embed

        to_cat = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))

        if self.no_embed_class:
            # deit-3, updated JAX (big vision)
            # position embedding does not overlap with class token, add then concat
            x = x + pos_embed
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
        else:
            # original timm, JAX, and deit vit impl
            # pos_embed has entry for class token, concat then add
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
            x = x + pos_embed

        return self.pos_drop(x)


    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        loss = 0
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        for i in range(len(self.blocks)):
            x, block_loss = self.blocks[i](x, i)
            loss += block_loss
        x = self.norm(x)
        return x, loss

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_norm(x)
        x = self.head_drop(x)
        x = self.head(x)
        return x 

    def forward(self, x: torch.Tensor, labels:torch.Tensor) -> torch.Tensor:
        x, loss = self.forward_features(x)
        x = self.forward_head(x)
        
        x = x.mean(dim=1)

        return x, loss/self.n_dfas

def calculate_identity(model):
    
    iden_loss = 0.
    for name, param in model.named_parameters():
        if param.requires_grad:
            p = param
            matrix = p @ p.T
            
            iden_loss += torch.nn.MSELoss()(matrix, torch.eye(matrix.size(0)).to(matrix.device))
    
    return iden_loss


@hydra.main(version_base=None, config_path='conf', config_name='feed_cfg')
def main(cfg: DictConfig) -> None:
    print(cfg)
    manual_seed(cfg.seed)
    
    execution_time = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))
    log = logging.getLogger(__name__)
    log = add_file_logger(cfg, log, execution_time)
        
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = cfg.device

    # Dataloader
    log.info(green('Data preprocessing...'))
 
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    
    train_loader, _ = get_dataloader(cfg, train=True, seed_worker=seed_worker)
    cfg.model.num_classes = train_loader.dataset.num_classes
    log.info(green("Done!"))
        
    # Model
    log.info(green("Training feedback"))
    cfg.model.img_size = cfg.data.size
    print(cfg.model.img_size)
    model = VisionTransformer(log, **cfg.model, device=device)
    
    if cfg.model.pretrained:
        pretrained_model = timm.create_model(cfg.model.ckpt_path, pretrained=True)
        model_state_dict = pretrained_model.state_dict()
        
        model.load_pretrained(model_state_dict)
    
    for name, param in model.named_parameters():
        if 'feedback_matrix' not in name:
            param.requires_grad_(False)
        log.info(f"{name} requires_grad : {param.requires_grad}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.trainer.optimizer.lr)
    
    model.to(device)

    for epoch in range(cfg.trainer.epoch):
        model.train()
        train_loss = 0.
        with tqdm(train_loader, unit="batch") as pbar:
            for data in pbar:
                pbar.set_description(f"Epoch {epoch+1}")
                imgs, labels = data[0].to(device), data[1].to(device)
                
                optimizer.zero_grad()
                _, loss = model(imgs, labels=labels)
                
                iden_loss = calculate_identity(model)
                if cfg.use_iden:
                    loss = loss + 2 * iden_loss

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                
                pbar.set_postfix({
                    'loss': loss.item(),
                    'iden_loss' : iden_loss.item(),
                    })
                
        train_loss = train_loss/len(train_loader)
        
        print(f"{epoch} TRAIN_LOSS : {train_loss:.4f}")

        if epoch==0:
            save_name = f"{os.path.join(cfg.output_path, 'feedback0.pkl')}"
            feedback = {key: value.cpu() for key, value in model.feedback_matrix.state_dict().items()}
            with open(save_name, 'wb') as f:
                pickle.dump(feedback, f)
    
    save_name = f"{os.path.join(cfg.output_path, 'feedback.pkl')}"
    feedback = {key: value.cpu() for key, value in model.feedback_matrix.state_dict().items()}
    with open(save_name, 'wb') as f:
        pickle.dump(feedback, f)
    
if __name__=='__main__':
    sys.argv.append("hydra.job.chdir=False")
    main()
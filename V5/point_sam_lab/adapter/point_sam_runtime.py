"""Single-scene explicit click inference, using upstream Point-SAM and real ViT-L weights."""
from pathlib import Path
import sys

import numpy as np
import torch
import timm
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "vendor" / "Point-SAM"
sys.path.insert(0,str(UPSTREAM))
sys.path.insert(0,str(HERE/"fallback"))
from pc_sam.model.pc_encoder import PatchEmbed, PointCloudEncoder
from pc_sam.model.prompt_encoder import MaskEncoder
from pc_sam.model.mask_decoder import AuxInputs, MaskDecoder
from pc_sam.model.transformer import TwoWayTransformer
from pc_sam.model.pc_sam import PointCloudSAM
from pc_sam.model.common import (KNNGrouper, batch_index_select, group_with_centers_and_knn,
                                 knn_points, sample_farthest_points)


class _BoundedGrouper(KNNGrouper):
    """For large clouds, search each group against all source points in batches of centres."""
    distance_budget = 64 * 1024 * 1024  # float32 distance elements, 256 MiB

    def forward(self, xyz, features, use_fps=True):
        b,n,_ = xyz.shape
        batch = max(1,self.distance_budget//(b*n))
        if batch>=self.num_groups or not use_fps:
            return super().forward(xyz,features,use_fps=use_fps)
        fps = sample_farthest_points(xyz.float(),self.num_groups)
        centres = batch_index_select(xyz,fps,dim=1)
        idx = torch.cat([knn_points(q,xyz,self.group_size)[1]
                         for q in centres.split(batch,dim=1)],dim=1)
        patches = group_with_centers_and_knn(xyz,features,centres,idx,self.radius,
                                             self.centralize_features,fps)
        return dict(features=patches,centers=centres,knn_idx=idx,fps_idx=fps)


class PointSAMRuntime:
    """One model, one active cloud. No training, pseudo-label input or geometry-based masking."""

    dense_threshold = 131072
    decode_block = 65536

    def __init__(self, checkpoint, device="cuda:0", num_groups=512, group_size=64):
        self.device = torch.device(device)
        if self.device.type=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot use CUDA in this environment")
        self.num_groups,self.group_size = int(num_groups),int(group_size)
        if min(self.num_groups,self.group_size) < 1:
            raise ValueError("num_groups and group_size must be positive")
        # configs/large.yaml -> configs/model/default.yaml. Group counts are
        # inference settings without weights; README recommends 512 x 64.
        model = PointCloudSAM(
            PointCloudEncoder(PatchEmbed(6,512,self.num_groups,self.group_size),
                              timm.create_model("eva02_large_patch14_448",pretrained=False),256),
            MaskEncoder(256),
            MaskDecoder(256,TwoWayTransformer(depth=2,embedding_dim=256,num_heads=8,mlp_dim=2048)),
            prompt_iters=5,
        )
        orig = model.pc_encoder.patch_embed.grouper
        model.pc_encoder.patch_embed.grouper = _BoundedGrouper(
            orig.num_groups,orig.group_size,orig.radius,orig.centralize_features)
        state = load_file(str(checkpoint),device="cpu")
        model.load_state_dict(state,strict=True)
        self.checkpoint_tensor_count = len(state)
        del state
        self.model = model.eval().to(self.device)
        self._ready = False

    @torch.inference_mode()
    def encode(self,xyz,rgb01):
        """Cache the encoder outputs. xyz is in ORIGINAL world coordinates; rgb01 is in [0,1]."""
        # A failed scene change must never leave the previous cloud selectable.
        self._ready = False
        xyz = np.asarray(xyz,dtype=np.float64)
        rgb = np.asarray(rgb01,dtype=np.float32)
        if xyz.ndim!=2 or xyz.shape[1]!=3 or xyz.shape!=rgb.shape or len(xyz)<3:
            raise ValueError("Expected matched (N,3) coordinate and feature arrays with N>=3")
        if not np.isfinite(xyz).all() or not np.isfinite(rgb).all() or rgb.min()<0. or rgb.max()>1.:
            raise ValueError("Non-finite coordinates or color features outside [0,1]")
        shift = xyz.mean(0)
        centered = xyz - shift
        scale = np.linalg.norm(centered,axis=1).max()
        if not float(scale)>0 or not np.isfinite(scale):
            raise ValueError("Point cloud has no spatial extent")
        self.center = shift
        self.scale = float(scale)
        # The released indoor/outdoor eval transforms use unit sphere XYZ
        # and (RGB/255 - .5)/.5. Do not pass the raw PTS scalar as a fourth coordinate.
        c = torch.from_numpy(np.ascontiguousarray(centered/scale,dtype=np.float32)).unsqueeze(0).to(self.device)
        f = torch.from_numpy(np.ascontiguousarray((rgb-.5)/.5)).unsqueeze(0).to(self.device)
        g = self.model.pc_encoder.patch_embed.grouper
        g.num_groups = min(self.num_groups,len(xyz)); g.group_size = min(self.group_size,len(xyz))
        emb,patch = self.model.pc_encoder(c,f)
        centres = patch["centers"]
        self.coords,self.features,self.embedding,self.patch=c,f,emb,patch
        self.pos = self.model.point_encoder.pe_layer(centres)
        self.aux = AuxInputs(coords=c,features=f,centers=centres)
        # Every block uses the SAME global scene embedding, centres and prompts.
        # Only the pointwise interpolation/output layer is evaluated in pieces.
        self.aux_blocks = ([self.aux] if len(xyz)<=self.dense_threshold else [
            AuxInputs(coords=c[:,i:i+self.decode_block],features=f[:,i:i+self.decode_block],centers=centres)
            for i in range(0,len(xyz),self.decode_block)])
        self._ready=True

    @torch.inference_mode()
    def predict(self,indices,labels,prev_logits=None):
        """Decode 0-based row clicks; return full-resolution masks without reordering."""
        if not self._ready:
            raise RuntimeError("Call encode before predict")
        ii = np.asarray(indices); ll = np.asarray(labels)
        n = self.coords.shape[1]
        if ii.ndim!=1 or len(ii)==0 or ii.shape!=ll.shape or ii.dtype.kind not in "iu":
            raise ValueError("Click rows and labels must be two matching one-dimensional lists")
        if ii.min()<0 or ii.max()>=n or not np.isin(ll,[0,1]).all():
            raise ValueError("Clicked row out of bounds, or labels outside {0,1}")
        if prev_logits is None:
            prev = None
        else:
            arr = np.asarray(prev_logits,dtype=np.float32)
            if arr.shape!=(n,) or not np.isfinite(arr).all():
                raise ValueError("Previous logits must be for this encoded cloud")
            prev=torch.tensor(arr,device=self.device)[None,:]
        clicks = self.coords[:,torch.as_tensor(ii.astype(np.int64),device=self.device)]
        signs = torch.tensor(ll.astype(np.int64),device=self.device)[None,:]
        sparse = self.model.point_encoder(clicks,signs)
        dense = self.model.mask_encoder(prev,self.coords,self.patch["centers"],self.patch["knn_idx"])
        result=[];scores=None;best=None
        for block in self.aux_blocks:
            masks,quality = self.model.mask_decoder(self.embedding,self.pos,sparse,dense,
                                                   aux_inputs=block,multimask_output=prev is None)
            # Quality is computed before the output point interpolation.
            if scores is None:
                scores=quality[0].float().cpu().numpy()
                best=int(scores.argmax())
            result.append(masks[0,best].float().cpu().numpy())
        logits=result[0] if len(result)==1 else np.concatenate(result)
        if not np.isfinite(logits).all() or not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite model output")
        return dict(mask=logits>0,logits=logits,scores=scores,selected_index=best)

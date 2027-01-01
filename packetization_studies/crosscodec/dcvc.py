"""DCVC-DC with reliable hyperlatents and receiver-side spatial/temporal priors."""
from unittest.mock import patch

import torch

from packetization.codecs import Frame, check_parameters
from packetization.datasets import digest
from packetization_studies.audit import require
from . import WEIGHTS
from .adapters import inputs, tensors

INTRA = "75907ad25a572e64dc58fd832c0c8877c0a39734d77b80383066f656240eec37"
INDEX = 2


def restore(net, q, params, prefix):
    step, _, mu = net.separate_prior(params)
    masks = net.get_mask_four_parts(*q.shape[-2:], q.dtype, q.device)
    parts = []
    for i, order in enumerate(((0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 0, 1), (1, 0, 3, 2))):
        if i:
            adapt = getattr(net, prefix+"_adaptor_"+str(i))
            prior = getattr(net, prefix)
            mu = prior(adapt(torch.cat((sum(parts), params), 1))).chunk(2, 1)[1]
        parts.append(torch.cat([(v+m)*masks[j] for v, m, j in
                                zip(q.chunk(4, 1), mu.chunk(4, 1), order)], 1))
    return sum(parts)*step.clamp_min(.5)


class DCVC:
    def __init__(self, root, name):
        from src.models.image_model import IntraNoAR
        from src.models.video_model import DMC
        self.intra = IntraNoAR()
        self.net = DMC()
        for module, filename, sha in ((self.net, "video.pt", WEIGHTS[name]),
                                      (self.intra, "image.pt", INTRA)):
            path = root/"inputs/cross-v1"/filename
            require(digest(path) == sha, "DCVC weights")
            state = torch.load(path, map_location="cpu", weights_only=True)
            module.load_state_dict(state)
            check_parameters(module, state)
            module.cuda().eval()
        _, self.mv_scale, _, self.scale = self.net.get_q_for_inference(True, INDEX)

    def encode(self, path):
        x = tensors(inputs(path))
        first = self.intra.encode_decode(x[0][None], True, INDEX)["x_hat"]
        self.initial = first[0]
        dpb = self.start = dict(ref_frame=first, ref_feature=None, ref_mv_feature=None,
                                ref_y=None, ref_mv_y=None)
        net = self.net
        frames = []
        prior = net.forward_four_part_prior

        def capture(*args):
            result = prior(*args)
            symbols.append(result[1])
            return result

        for t, image in enumerate(x[1:], 1):
            symbols = []
            with patch.object(net, "forward_four_part_prior", capture), \
                    patch.object(net, "mv_prior_param_decoder", wraps=net.mv_prior_param_decoder) as mv, \
                    patch.object(net, "res_prior_param_decoder", wraps=net.res_prior_param_decoder) as res:
                data = net.forward_one_frame(image[None], dpb, True, INDEX, t % 4)
            dpb = data["dpb"]
            q = torch.cat(symbols, 1)
            planes = tuple(v[0].cpu().numpy() for v in symbols)
            payload = (q, mv.call_args.args[0], res.call_args.args[0], mv.call_args.args[-1], t % 4)
            f = Frame(image, dpb["ref_frame"][0], payload, planes, tuple(v.shape for v in planes))
            f.state = dpb
            f.rate = float(data["bpp"])
            frames.append(f)
        return frames

    def batch(self, f, masks, patches, refs):
        net = self.net
        q, mv_z, z, crop, index = f.encoded
        n = len(masks)
        mv, res = (q*masks.view(n, *q.shape[1:])).split([64, 128], 1)
        p = net.mv_prior_param_decoder(mv_z.expand(n, -1, -1, -1), refs, crop)
        mv_y = restore(net, mv, p, "mv_y_spatial_prior")
        flow, mv_feat = net.mv_decoder(mv_y, self.mv_scale)
        a, b, c, _ = net.motion_compensation(refs, flow, index)
        p = net.res_prior_param_decoder(z.expand(n, -1, -1, -1), refs, c, crop)
        y = restore(net, res, p, "y_spatial_prior")
        frame, feat = net.get_recon_and_feature(y, a, b, c, self.scale)
        return dict(ref_frame=frame, ref_feature=feat, ref_mv_feature=mv_feat, ref_y=y, ref_mv_y=mv_y)

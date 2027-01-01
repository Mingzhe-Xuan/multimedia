"""Differentiable P-frame paths. Use frozen entropy models with hard forward symbols."""
import torch

from packetization.codecs import check_parameters, model_files, upstream
from packetization.codecs.grace import driver_directory
from packetization.datasets import digest
from packetization_studies.audit import require
from packetization_studies.crosscodec import WEIGHTS
from packetization_studies.crosscodec.adapters import SSF
from . import ste


def bits(p):
    return -p.clamp(1e-9, 1).log2().flatten(1).sum(1)


class GraceP:
    blocks = ("mvEncoder", "mvDecoder", "warpnet", "resEncoder", "resDecoder")

    def __init__(self, root):
        file = root/"inputs/cross-v1/gracep.pt"
        require(digest(file) == WEIGHTS["gracep"], "weight")
        repo = upstream(root, "grace")
        with driver_directory(repo, model_files(root, "grace")[0]):
            from grace.net import VideoCompressor
            self.net = VideoCompressor()
        state = torch.load(file, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        check_parameters(self.net, state)
        self.net.cuda().eval()

    def encode(self, x, ref):
        n = self.net
        mv = ste(n.mvEncoder(n.opticFlow(x, ref)))
        pred = n.motioncompensation(ref, n.mvDecoder(mv))[0]
        res = ste(n.resEncoder(x-pred))
        y = (pred+n.resDecoder(res)).clamp(0, 1)
        z = ste(n.respriorEncoder(res))
        sigma = n.respriorDecoder(z).clamp(1e-5, 1e10)
        def cdf(v):
            return .5+.5*v.sign()*(1-(-v.abs()/sigma).exp())
        rate = bits(cdf(res+.5)-cdf(res-.5)+1e-5)
        for latent, prior in ((mv, n.bitEstimator_mv), (z, n.bitEstimator_z)):
            rate = rate+bits(prior(latent+.5)-prior(latent-.5)+1e-5)
        return torch.cat([mv, res], 1), None, y, rate/(x.size(2)*x.size(3))

    def decode(self, q, means, ref):
        mv, res = q.split([128, 96], 1)
        return self.net.decode(ref, mv, res).clamp(0, 1)

    def native(self, x, ref):
        return self.net.encode(x, ref)[-1]


def symbols(prior, y):
    z = prior.hyper_encoder(y)
    zhat, likelihood = prior.entropy_bottleneck(z)
    means = prior.hyper_decoder_mean(zhat)
    scales = prior.hyper_decoder_scale(zhat)
    q = ste(y-means)
    gaussian = prior.gaussian_conditional
    prob = gaussian._likelihood(q+means, scales, means)
    return q, means, bits(prob)+bits(likelihood)


class Flow:
    blocks = ("motion_encoder", "motion_decoder", "res_encoder", "res_decoder")

    def __init__(self, root):
        self.net = SSF(root, "ssf5").net

    def encode(self, x, ref):
        n = self.net
        mv, mm, r1 = symbols(n.motion_hyperprior, n.motion_encoder(torch.cat([x, ref], 1)))
        pred = n.forward_prediction(ref, n.motion_decoder(mv+mm))
        res, rm, r2 = symbols(n.res_hyperprior, n.res_encoder(x-pred))
        y = pred+n.res_decoder(torch.cat([res+rm, mv+mm], 1))
        return (torch.cat([mv, res], 1), torch.cat([mm, rm], 1), y,
                (r1+r2)/(x.size(2)*x.size(3)))

    def decode(self, q, means, ref):
        mv, res = (q+means).chunk(2, 1)
        n = self.net
        return n.forward_prediction(ref, n.motion_decoder(mv))+n.res_decoder(torch.cat([res, mv], 1))

    def native(self, x, ref):
        return self.net.forward_inter(x, ref)[0]


def parameters(codec):
    codec.net.requires_grad_(False)
    for name in codec.blocks:
        getattr(codec.net, name).requires_grad_(True)
    return [p for p in codec.net.parameters() if p.requires_grad]

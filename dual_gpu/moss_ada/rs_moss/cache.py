"""Low-peak full-frame FLUX.2 VAE cache. Only used by the no-grad encoder."""
import torch


def install(vae):
    def swish(x):
        if torch.is_grad_enabled() or x.nbytes < 512*2**20:
            return x * torch.sigmoid(x)
        # Called on the disposable GroupNorm output. Same fp32 elementary ops.
        for part in x.split(8, 1):
            part.mul_(torch.sigmoid(part))
        return x

    def forward(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("Cache only")
        h = self.conv_in(x)
        for level, stage in enumerate(self.down):
            for j, block in enumerate(stage.block):
                h = block(h)
                if len(stage.attn):
                    h = stage.attn[j](h)
            if level + 1 < self.num_resolutions:
                h = stage.downsample(h)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        h = swish(self.norm_out(h))
        return self.quant_conv(self.conv_out(h))

    vae.swish = swish
    vae.Encoder.forward = forward

# load and run DynaCell
import numpy as np
import torch
from weights import CACHE, MODELS

torch.set_num_threads(min(6, torch.get_num_threads()))
torch.manual_seed(2026)


def load(key):
    # virtual staining model
    if key == "h2b":
        from viscy_models.unet.fcmae import FullyConvolutionalMAE

        model = FullyConvolutionalMAE(
            in_channels=1,
            out_channels=1,
            in_stack_depth=15,
            dims=[96, 192, 384, 768],
            encoder_blocks=[3, 3, 9, 3],
            encoder_drop_path_rate=0.1,
            stem_kernel_size=[5, 4, 4],
            decoder_conv_blocks=2,
            pretraining=False,
        )
    # embedding model
    else:
        from viscy_models.contrastive import ContrastiveEncoder

        model = ContrastiveEncoder(
            backbone="convnext_tiny",
            in_channels=1,
            in_stack_depth=1,
            stem_kernel_size=[1, 4, 4],
            stem_stride=[1, 4, 4],
            embedding_dim=768,
            projection_dim=32,
            drop_path_rate=0.1,
            pretrained=False,
        )
    path = CACHE / MODELS[key][0].split("/")[-1]
    ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state = {
        k.removeprefix("model."): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    print(
        key,
        ckpt.get("epoch"),
        ckpt.get("global_step"),
        len(state),
        "tensors",
        flush=True,
    )
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def infer(model, tile):
    x = ((tile["phase"] - tile["mean"]) / tile["std"]).astype("float32")
    pred = model(torch.from_numpy(x[None, None]))[0, 0].numpy()
    if pred.shape != x.shape or not np.isfinite(pred).all():
        raise ValueError(pred.shape)
    # back to intensity units
    return (pred * tile["iqr"] + tile["median"]).astype("float32")


@torch.inference_mode()
def embed(model, crops):
    x = torch.tensor(np.stack(crops), dtype=torch.float32)[:, None, None]
    return torch.cat([model(batch)[0] for batch in x.split(12)]).numpy()

"""Fine-tune eWaSR-T (ResNet-18 + Temporal Context Module).
Put in the eWaSR repo root. Needs the datasets_t/ folder (frame-history dataset, copied from WaSR-T) next to it.

Example (WaSR-T-style decoder, initialized from released eWaSR backbone weights):
  python train_t.py --train_config /data/mastr1325_train_t.yaml --val_config /data/mastr1325_val_t.yaml \
     --arch wasrt_r18 --tcm_mode concat --model_name wasrt_r18 \
     --init_weights pretrained/ewasr_resnet18.pth \
     --batch_size 4 --epochs 30 --hist_len 5 --backbone_grad_steps 2
"""
import argparse, os
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from datasets_t.mastr import MaSTr1325Dataset as MaSTrHist          # supports image_hist_dir
from datasets_t.transforms import get_augmentation_transform, PytorchHubNormalization


from wasr.train import LitModel
from wasr.utils import ModelExporter
from wasr.temporal import ewasr_t_resnet18, wasrt_r18


def get_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--train_config", required=True)
    p.add_argument("--val_config", default=None)
    p.add_argument("--model_name", required=True)
    p.add_argument("--output_dir", default="output")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpus", default=1)
    p.add_argument("--precision", type=int, default=32, choices=[16, 32])
    p.add_argument("--num_classes", type=int, default=3)
    p.add_argument("--hist_len", type=int, default=5)
    p.add_argument("--backbone_grad_steps", type=int, default=2,
                   help="1 = gradients only through the target frame (least memory).")
    p.add_argument("--arch", default="ewasr_t", choices=["ewasr_t", "wasrt_r18"],
                   help="ewasr_t uses the eWaSR decoder; wasrt_r18 uses the WaSR-T-style decoder.")
    p.add_argument("--tcm_mode", default="residual", choices=["residual", "concat"])
    p.add_argument("--init_weights", default=None, help="Released eWaSR (no-IMU) weights to start from.")
    p.add_argument("--resume_from", default=None)
    p.add_argument("--no_augmentation", action="store_true")
    p.add_argument("--random_seed", type=int, default=None)
    p.add_argument("--monitor_metric", default="val/iou/obstacle")
    p.add_argument("--monitor_metric_mode", default="max", choices=["min", "max"])
    p = LitModel.add_argparse_args(p)   # learning_rate, epochs, mixer, enricher, project, losses...
    return p.parse_args()


def main():
    args = get_args()
    print(args)
    args.random_seed = pl.seed_everything(args.random_seed)
    norm = PytorchHubNormalization()

    transform = None if args.no_augmentation else get_augmentation_transform()
    train_ds = MaSTrHist(args.train_config, transform=transform, normalize_t=norm)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=True)
    val_dl = None
    if args.val_config:
        val_ds = MaSTrHist(args.val_config, normalize_t=norm, include_original=True)
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers)

    if args.arch == "ewasr_t":
        model = ewasr_t_resnet18(
            num_classes=args.num_classes, hist_len=args.hist_len, mode=args.tcm_mode,
            pretrained_backbone=args.init_weights is None,
            ewasr_weights=args.init_weights, mixer=args.mixer, enricher=args.enricher,
            backbone_grad_steps=args.backbone_grad_steps,
        )
    else:
        model = wasrt_r18(
            num_classes=args.num_classes, hist_len=args.hist_len, mode=args.tcm_mode,
            pretrained_backbone=args.init_weights is None, init_weights=args.init_weights,
            backbone_grad_steps=args.backbone_grad_steps,
        )
    model = LitModel(model, args.num_classes, args)

    logger = pl_loggers.TensorBoardLogger(os.path.join(args.output_dir, "logs"), args.model_name)
    logger.log_hyperparams(args)
    callbacks = [LearningRateMonitor(logging_interval="step"), ModelExporter()]
    if val_dl is not None:
        callbacks.append(ModelCheckpoint(save_last=True, save_top_k=1,
                                         monitor=args.monitor_metric, mode=args.monitor_metric_mode))
    kw = dict(logger=logger, max_epochs=args.epochs, callbacks=callbacks,
              sync_batchnorm=True, precision=args.precision)
    if int(pl.__version__.split(".")[0]) >= 2:     # PyTorch Lightning 2.x API
        kw.update(accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1)
        trainer = pl.Trainer(**kw)
        trainer.fit(model, train_dl, val_dl, ckpt_path=args.resume_from)
    else:                                           # PyTorch Lightning 1.x API
        trainer = pl.Trainer(gpus=args.gpus, resume_from_checkpoint=args.resume_from, **kw)
        trainer.fit(model, train_dl, val_dl)


if __name__ == "__main__":
    main()

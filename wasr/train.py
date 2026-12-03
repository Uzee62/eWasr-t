# from PIL import Image

# import torch
# from torch.optim.lr_scheduler import LambdaLR
# import torchvision.transforms.functional as TF
# import pytorch_lightning as pl

# from .loss import focal_loss, water_obstacle_separation_loss
# from .metrics import PixelAccuracy, ClassIoU

# NUM_EPOCHS = 100
# LEARNING_RATE = 1e-6
# MOMENTUM = 0.9
# WEIGHT_DECAY = 1e-6
# LR_DECAY_POW = 0.9
# FOCAL_LOSS_SCALE = 'labels'
# SL_LAMBDA = 0.01

# class LitModel(pl.LightningModule):
#     """ Pytorch Lightning wrapper for a model, ready for distributed training. """

#     @staticmethod
#     def add_argparse_args(parser):
#         """Adds model specific parameters to parser."""

#         parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE,
#                             help="Base learning rate for training with polynomial decay.")
#         parser.add_argument("--momentum", type=float, default=MOMENTUM,
#                             help="Momentum component of the optimiser.")
#         parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
#                             help="Number of training epochs.")
#         parser.add_argument("--lr_decay_pow", type=float, default=LR_DECAY_POW,
#                             help="Decay parameter to compute the learning rate decay.")
#         parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY,
#                             help="Regularisation parameter for L2-loss.")
#         parser.add_argument("--focal_loss_scale", type=str, default=FOCAL_LOSS_SCALE, choices=['logits', 'labels'],
#                             help="Which scale to use for focal loss computation (logits or labels).")
#         parser.add_argument("--no_separation_loss", action='store_true', help="Disable separation loss.")
#         parser.add_argument("--separation_loss_lambda", default=SL_LAMBDA, type=float,
#                             help="The separation loss lambda (weight).")
#         parser.add_argument("--mixer", type=str, default="CCCCSS", help="Token mixers in feature mixer.")
#         #parser.add_argument("-l", "--transformer_blocks", type=int, default=6, help="Number of transformer blocks in TopFormer")
#         #parser.add_argument("--skip", type=str, default=None, choices=[None, 'arm', 'sarm'], help="Use 2 transformer blocks on SKIP connection")
#         #parser.add_argument("--short", type=str, default=None, choices=[None, 'arm', 'sarm'], help="Last two of L blocks type")
#         parser.add_argument("--project", action='store_true', help="Project encoder features to less channels.")
#         #parser.add_argument("--ablation", type=str, default=None, choices=["noarm1","noarm2", "noaspp", "noaspp1", "noffm", "noffm1"])
#         parser.add_argument("--enricher", type=str, default="SS", help="Token mixers in long-skip feature enricher.")
    
#         return parser

#     def __init__(self, model, num_classes, args):
#         super().__init__()

#         self.model = model
#         self.num_classes = num_classes

#         self.epochs = args.epochs
#         self.learning_rate = args.learning_rate
#         self.momentum = args.momentum
#         self.weight_decay = args.weight_decay
#         self.lr_decay_pow = args.lr_decay_pow
#         self.focal_loss_scale = args.focal_loss_scale
#         self.separation_loss = not args.no_separation_loss
#         self.separation_loss_lambda = args.separation_loss_lambda

#         # Metrics
#         self.val_accuracy = PixelAccuracy(num_classes)
#         self.val_iou_0 = ClassIoU(0, num_classes)
#         self.val_iou_1 = ClassIoU(1, num_classes)
#         self.val_iou_2 = ClassIoU(2, num_classes)

#     def forward(self, x):
#         output = self.model(x)
#         return output['out']

#     def training_step(self, batch, batch_idx):
#         features, labels = batch

#         out = self.model(features)

#         fl = focal_loss(out['out'], labels['segmentation'], target_scale=self.focal_loss_scale)

#         if self.separation_loss:
#             separation_loss = water_obstacle_separation_loss(out['aux'], labels['segmentation'])
#         else:
#             separation_loss = torch.tensor(0.0)

#         separation_loss = self.separation_loss_lambda * separation_loss
#         loss = fl + separation_loss

#         # log losses
#         self.log('train/loss', loss.item())
#         self.log('train/focal_loss', fl.item())
#         self.log('train/separation_loss', separation_loss.item())

#         return loss

#     # def training_epoch_end(self, outputs):
#     #     # Bugfix
#     #     pass

#     def validation_step(self, batch, batch_idx):
#         features, labels = batch

#         out = self.model(features)

#         loss = focal_loss(out['out'], labels['segmentation'], target_scale=self.focal_loss_scale)

#         # Log loss
#         self.log('val/loss', loss.item())

#         # Metrics
#         labels_size = (labels['segmentation'].size(2), labels['segmentation'].size(3))
#         logits = TF.resize(out['out'], labels_size, interpolation=Image.BILINEAR)
#         preds = logits.argmax(1)

#         # Create hard labels from soft
#         labels_hard = labels['segmentation'].argmax(1)
#         ignore_mask = labels['segmentation'].sum(1) < 0.9
#         labels_hard = labels_hard * ~ignore_mask + 4 * ignore_mask

#         self.val_accuracy(preds, labels_hard)
#         self.val_iou_0(preds, labels_hard)
#         self.val_iou_1(preds, labels_hard)
#         self.val_iou_2(preds, labels_hard)

#         self.log('val/accuracy', self.val_accuracy)
#         self.log('val/iou/obstacle', self.val_iou_0)
#         self.log('val/iou/water', self.val_iou_1)
#         self.log('val/iou/sky', self.val_iou_2)

#         return {'loss': loss, 'preds': preds}

#     def configure_optimizers(self):
#         # Separate parameters for different LRs
#         encoder_parameters = []
#         decoder_w_parameters = []
#         decoder_b_parameters = []
#         for name, parameter in self.model.named_parameters():
#             if name.startswith('backbone'):
#                 encoder_parameters.append(parameter)
#             elif 'weight' in name:
#                 decoder_w_parameters.append(parameter)
#             else:
#                 decoder_b_parameters.append(parameter)

#         optimizer = torch.optim.RMSprop([
#             {'params': encoder_parameters, 'lr': self.learning_rate},
#             {'params': decoder_w_parameters, 'lr': self.learning_rate * 10},
#             {'params': decoder_b_parameters, 'lr': self.learning_rate * 20},
#         ], momentum=self.momentum, alpha=0.9, weight_decay=self.weight_decay)

#         # Decaying LR function
#         lr_fn = lambda epoch: (1 - epoch/self.epochs) ** self.lr_decay_pow

#         # Decaying learning rate (updated each epoch)
#         scheduler = LambdaLR(optimizer, lr_fn)

#         return [optimizer], [scheduler]

#     def on_save_checkpoint(self, checkpoint):
#         # Export the model weights
#         checkpoint['model'] = self.model.state_dict()


"""Fine-tune eWaSR-T (ResNet-18 + Temporal Context Module).
Put in the eWaSR repo root. Needs the datasets_t/ folder (frame-history dataset, copied from WaSR-T) next to it.

Example (starts from released eWaSR weights, TCM zero-init 'residual' mode):
  python train_t.py --train_config /data/mastr1325_train_t.yaml --val_config /data/mastr1325_val_t.yaml \
     --model_name ewasr_t --init_weights pretrained/ewasr_resnet18.pth \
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

from torch.optim.lr_scheduler import LambdaLR
from wasr.train import LitModel
from wasr.utils import ModelExporter
from wasr.temporal import ewasr_t_resnet18, wasrt_r18


class LitModelT(LitModel):
    """LitModel with its own (higher) learning rate for the TCM and optional frozen backbone/decoder."""
    def __init__(self, model, num_classes, args):
        super().__init__(model, num_classes, args)
        self.tcm_lr, self.freeze_rest = args.tcm_lr, args.freeze_rest

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_rest:      # keep BatchNorm/dropout of the pretrained parts fixed
            for name, child in self.model.named_children():
                if name != "tcm":
                    child.eval()
        return self

    def configure_optimizers(self):
        tcm, enc, dec_w, dec_b = [], [], [], []
        for n, p in self.model.named_parameters():
            if n.startswith("tcm."): tcm.append(p)
            elif self.freeze_rest: p.requires_grad_(False)
            elif n.startswith("backbone"): enc.append(p)
            elif "weight" in n: dec_w.append(p)
            else: dec_b.append(p)
        groups = [{"params": tcm, "lr": self.tcm_lr}]
        if not self.freeze_rest:
            groups += [{"params": enc, "lr": self.learning_rate},
                       {"params": dec_w, "lr": self.learning_rate * 10},
                       {"params": dec_b, "lr": self.learning_rate * 20}]
        opt = torch.optim.RMSprop(groups, momentum=self.momentum, alpha=0.9, weight_decay=self.weight_decay)
        lr_fn = lambda epoch: (1 - epoch / self.epochs) ** self.lr_decay_pow
        return [opt], [LambdaLR(opt, lr_fn)]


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
                   help="ewasr_t: eWaSR decoder + TCM. wasrt_r18: WaSR-T-style decoder (ResNet-18 sizes) + TCM.")
    p.add_argument("--tcm_mode", default="residual", choices=["residual", "concat"])
    p.add_argument("--init_weights", default=None, help="Released eWaSR (no-IMU) weights to start from.")
    p.add_argument("--tcm_lr", type=float, default=None,
                   help="Separate learning rate for the TCM (e.g. 1e-4). Default: repo's optimizer setup.")
    p.add_argument("--freeze_rest", action="store_true",
                   help="Train only the TCM; keep backbone and decoder fixed (needs --tcm_lr).")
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
        model = ewasr_t_resnet18(num_classes=args.num_classes, hist_len=args.hist_len, mode=args.tcm_mode,
                                 pretrained_backbone=args.init_weights is None,
                                 ewasr_weights=args.init_weights, mixer=args.mixer, enricher=args.enricher,
                                 backbone_grad_steps=args.backbone_grad_steps)
    else:
        model = wasrt_r18(num_classes=args.num_classes, hist_len=args.hist_len, mode=args.tcm_mode,
                          pretrained_backbone=args.init_weights is None, init_weights=args.init_weights,
                          backbone_grad_steps=args.backbone_grad_steps)
    if args.freeze_rest and args.tcm_lr is None:
        raise SystemExit("--freeze_rest needs --tcm_lr")
    model = (LitModelT if args.tcm_lr is not None else LitModel)(model, args.num_classes, args)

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
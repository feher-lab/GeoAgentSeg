"""nnU-Net trainer with early stopping - copied into the nnU-Net environment, run by nnUNetv2_train.

This file is NOT imported by sinus_vlm (nnunetv2 is not installed in the workstation
environment). ``nnunet.install_trainer`` copies it into ``.venv-nnunet``'s nnunetv2 package,
where ``nnUNetv2_train ... -tr nnUNetTrainer_SinusEarlyStop`` finds it.

Rule (no test data involved): in the few-label experiments nnU-Net's "validation" cases are
the 26 held-out TEST cases, so stopping on validation Dice would let the test set choose the
model. Training therefore stops on the TRAINING loss: after at least MIN_EPOCHS, when the
smoothed training loss (EMA, 0.9) has not improved by MIN_DELTA in the last PATIENCE epochs.
The final weights are used for the predictions (checkpoint_best, which nnU-Net picks on the
validation cases, is never used). MAX_EPOCHS caps the run; the learning-rate schedule is
nnU-Net's polynomial decay over MAX_EPOCHS.
"""
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class StopTraining(Exception):
    pass


def should_stop(losses, *, min_epochs, patience, min_delta):
    """(stop, improvement) from the list of per-epoch training losses (lower = better)."""
    if len(losses) < max(min_epochs, patience + 5):
        return False, None
    ema, value = [], None
    for loss in losses:
        value = float(loss) if value is None else 0.9 * value + 0.1 * float(loss)
        ema.append(value)
    improvement = min(ema[:-patience]) - min(ema[-patience:])
    return improvement < min_delta, improvement


class nnUNetTrainer_SinusEarlyStop(nnUNetTrainer):
    MAX_EPOCHS = 250
    MIN_EPOCHS = 50
    PATIENCE = 20
    MIN_DELTA = 0.002

    # The same signature as nnUNetTrainer (nnunetv2 2.5-2.8): nnU-Net records the constructor's
    # arguments by name, so a generic *args/**kwargs wrapper breaks it.
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.MAX_EPOCHS

    def _training_losses(self):
        try:
            values = self.logger.get_value('train_losses', step=None)
        except Exception:
            values = getattr(self.logger, 'my_fantastic_logging', {}).get('train_losses', [])
        return [float(v) for v in (values or [])]

    def on_epoch_end(self):
        super().on_epoch_end()
        losses = self._training_losses()
        stop, improvement = should_stop(losses, min_epochs=self.MIN_EPOCHS, patience=self.PATIENCE,
                                        min_delta=self.MIN_DELTA)
        if stop:
            self.print_to_log_file(
                f'EARLY STOP after epoch {len(losses)}: smoothed training loss improved by {improvement:.4f} '
                f'(< {self.MIN_DELTA}) in the last {self.PATIENCE} epochs. The final weights are used.')
            raise StopTraining

    def run_training(self):
        try:
            super().run_training()
        except StopTraining:
            self.on_train_end()          # saves checkpoint_final and shuts the data loaders down

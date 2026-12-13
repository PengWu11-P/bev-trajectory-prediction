import os
import torch
from torch.utils.data import DataLoader
from dataset import BEVDataset
from models import BEVNet

# End-to-end ablation settings.
RUN_NAME = 'E_unfreeze_step'      # Checkpoint name.
FREEZE_BACKBONE = False          # Set to True to keep the visual encoder fixed.
LR_HEAD = 1e-3                  # Prediction head learning rate.
LR_BACKBONE = 1e-5              # Used only for a trainable backbone.
LR_STEP = 5                     # Epochs between learning rate reductions.
LR_GAMMA = 0.5
EPOCHS = 10
# -------------------------------------------------------

DATA_DIR = 'data/processed_full'
TRAIN_SPLIT = 'train'
VAL_SPLIT = 'train_val'
TEST_SPLIT = 'val'
BATCH_SIZE = 16
SEED = 0


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def ade_fde(pred, gt):
    dist = torch.linalg.norm(pred - gt, dim=-1)
    return dist.mean(), dist[:, -1].mean()


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    if FREEZE_BACKBONE:
        model.backbone.eval()   # Keep batch normalization statistics fixed as well.
    total, n = 0.0, 0
    for imgs, states, futures in loader:
        imgs, states, futures = imgs.to(device), states.to(device), futures.to(device)

        pred = model(imgs, states)
        loss, _ = ade_fde(pred, futures)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(imgs)
        n += len(imgs)
    return total / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ade_sum, fde_sum, n = 0.0, 0.0, 0
    for imgs, states, futures in loader:
        imgs, states, futures = imgs.to(device), states.to(device), futures.to(device)
        pred = model(imgs, states)
        ade, fde = ade_fde(pred, futures)
        ade_sum += ade.item() * len(imgs)
        fde_sum += fde.item() * len(imgs)
        n += len(imgs)
    return ade_sum / n, fde_sum / n


def build_optimizer(model):
    if FREEZE_BACKBONE:
        for p in model.backbone.parameters():
            p.requires_grad = False
        groups = [{'params': model.head.parameters(), 'lr': LR_HEAD}]
    else:
        # Fine-tune the backbone at a lower rate than the prediction head.
        groups = [
            {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
            {'params': model.head.parameters(), 'lr': LR_HEAD},
        ]
    return torch.optim.Adam(groups)


def main():
    torch.manual_seed(SEED)
    device = get_device()
    print(f'run: {RUN_NAME} | device: {device} | freeze: {FREEZE_BACKBONE}', flush=True)

    train_loader = DataLoader(BEVDataset(DATA_DIR, TRAIN_SPLIT), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(BEVDataset(DATA_DIR, VAL_SPLIT), batch_size=BATCH_SIZE, shuffle=False)

    model = BEVNet().to(device)
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP, gamma=LR_GAMMA)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n_train:,}', flush=True)

    os.makedirs('checkpoints', exist_ok=True)
    ckpt = f'checkpoints/{RUN_NAME}.pt'
    best_ade, best_epoch = float('inf'), 0

    for epoch in range(1, EPOCHS + 1):
        lr_now = optimizer.param_groups[-1]['lr']
        train_ade = train_one_epoch(model, train_loader, optimizer, device)
        val_ade, val_fde = evaluate(model, val_loader, device)
        print(f'epoch {epoch:2d} | lr {lr_now:.1e} | train ADE {train_ade:5.2f} m | '
              f'train_val ADE {val_ade:5.2f} m | FDE {val_fde:5.2f} m', flush=True)
        if val_ade < best_ade:
            best_ade, best_epoch = val_ade, epoch
            torch.save(model.state_dict(), ckpt)
            print('  -> saved best model', flush=True)
        scheduler.step()

    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_loader = DataLoader(BEVDataset(DATA_DIR, TEST_SPLIT), batch_size=BATCH_SIZE, shuffle=False)
    test_ade, test_fde = evaluate(model, test_loader, device)
    print(f'Validation (best epoch {best_epoch})| ADE {test_ade:.2f} m | FDE {test_fde:.2f} m', flush=True)


if __name__ == '__main__':
    main()

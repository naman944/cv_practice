import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import wandb
import random
import time

from data import PetDataset,get_train_transforms,get_val_transforms
from model import petResNet50

CFG = {
    "csv_path": "week_3/splits/split.csv",
    "img_dir": "oxford_pet_data/oxford-iiit-pet/images",
    "num_classes": 37,
    "batch_size": 32,
    "backbone_lr": 1e-4,
    "head_lr": 1e-3,
    "weight_decay": 1e-2,
    "lp_epochs": 10,
    "epochs": 20,
    "num_workers": 2,
    "seed": 42,
    "weights": "IMAGENET1K_V2",
    "strategy": "full_ft",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg):
    train_ds = PetDataset(cfg["csv_path"], cfg["img_dir"], split="train", transform=get_train_transforms())
    val_ds   = PetDataset(cfg["csv_path"], cfg["img_dir"], split="val", transform=get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"])
    val_loader   = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                              num_workers=cfg["num_workers"])
    return train_loader, val_loader


def build_optimizer_fine_tune(model,CFG):
    head_param = list(model.backbone.fc.parameters())
    head_ids = {id(p) for p in head_param}
    backbone_param=[p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    optim = torch.optim.AdamW(
        [
            {"params":backbone_param,"lr":CFG["backbone_lr"]},
            {"params":head_param,"lr":CFG["head_lr"]}
        ],
        weight_decay=CFG["weight_decay"]
    )
    return optim

def build_optimizer(model,CFG):
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=CFG["head_lr"],
        weight_decay=CFG["weight_decay"]
    )
    return optim

def train_one_epoch(model,loader,optimizer,criterion,device):
    # There are two ways to handle BatchNorm with a frozen backbone:
# A. Strictly frozen: keep BN layers in eval() mode so both the frozen
#    BN weights (gamma/beta) and running_mean/running_var stay fixed at ImageNet stats.
# B. Update BN stats only: leave model.train() on so BN weights (gamma/beta) stay
#    frozen (requires_grad=False), while running_mean/running_var update on this dataset.
    model.train()
    total_loss,total_correct,total_samples=0.0,0,0
    for images,labels in loader:
        images,labels=images.to(device),labels.to(device)
        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()*images.size(0)
        _,preds=torch.max(outputs,1)
        total_correct+=(preds==labels).sum().item()
        total_samples+=images.size(0)
    return total_loss/total_samples,total_correct/total_samples

def evaluate(model,loader,criterion,device):
    model.eval()
    total_loss,total_correct,total_samples=0.0,0,0
    with torch.no_grad():
        for images,labels in loader:
            images,labels=images.to(device),labels.to(device)
            outputs=model(images)
            loss=criterion(outputs,labels)

            total_loss+=loss.item()*images.size(0)
            _,preds=torch.max(outputs,1)
            total_correct+=(preds==labels).sum().item()
            total_samples+=images.size(0)
    return total_loss/total_samples,total_correct/total_samples


def sanity_check():
    set_seed(CFG["seed"])
    train_loader,val_loader=build_loaders(CFG)
    batch= [next(iter(train_loader))]
    model=petResNet50(num_classes=CFG["num_classes"],freeze_backbone=True).to(device)
    optimizer=build_optimizer(model,CFG)
    criterion=torch.nn.CrossEntropyLoss()

    step0_loss,_=evaluate(model,batch,criterion,device)
    print("step0 loss: {}".format(step0_loss))
    for epoch in range(200):
            start_time=time.time()
            train_loss,train_acc=train_one_epoch(model,batch,optimizer,criterion,device)
            # val_loss,val_acc=evaluate(model,val_loader,criterion,device)
            epoch_time=time.time()-start_time
            if epoch%20==0:
                print(f"Epoch [{epoch+1}/{200}], "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                    #   f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                    f"Time: {epoch_time:.2f}s")




def main():
    set_seed(CFG["seed"])
    train_loader,val_loader=build_loaders(CFG)
    model=petResNet50(num_classes=CFG["num_classes"],freeze_backbone=True).to(device)
    criterion=torch.nn.CrossEntropyLoss()
    optimizer=build_optimizer(model,CFG)
    wandb.init(project="pet-classification",config=CFG , name=f"resnet50_{CFG['strategy']}")
    scheduler = None
    print(f"Number of trainable parameters: {model.count_required_grad_params()}")
    val_accuracy=0.0
    for epoch in range(CFG["epochs"]):
        if epoch == CFG["lp_epochs"]:
            print("fine-tuning the backbone... starting ")
            model.unfreeze_backbone()
            optimizer=build_optimizer_fine_tune(model,CFG)
            ft_epoch = CFG["epochs"] - CFG["lp_epochs"]
            scheduler = CosineAnnealingLR(optimizer,T_max=ft_epoch,eta_min=1e-6) # including cosine annealing scheduler for fine-tuning phase 
            print(f"Number of trainable parameters after unfreezing: {model.count_required_grad_params()}")
        start_time=time.time()
        train_loss,train_acc=train_one_epoch(model,train_loader,optimizer,criterion,device)
        val_loss,val_acc=evaluate(model,val_loader,criterion,device)
        epoch_time=time.time()-start_time
        if scheduler is not None:
            scheduler.step()
        print(f"Epoch [{epoch+1}/{CFG['epochs']}], "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
              f"Time: {epoch_time:.2f}s")
        if val_acc>val_accuracy:
            val_accuracy=val_acc
            torch.save(model.state_dict(),f"best_{CFG['strategy']}.pth")

        wandb.log({"epoch": epoch+1,
                   "train_loss": train_loss,
                   "train_acc": train_acc,
                   "val_loss": val_loss,
                   "val_acc": val_acc,
                   "epoch_time": epoch_time}
            )

    wandb.finish()

if __name__ == "__main__":
    main()

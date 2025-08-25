import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights, efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
import os
import time
import random
import numpy as np
from collections import Counter

# =========================
# Reproducibility
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

def set_deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_deterministic()

# =========================
# Streamlit Sidebar Config
# =========================
st.set_page_config(page_title="Cloth Detection Trainer", layout="wide")

st.title(" Cloth Detection with Transfer Learning (Upgraded)")
st.caption("Fine-tuning • Early stopping • Class weights • AMP • Safe checkpoints • ResNet18/EfficientNet")

with st.sidebar:
    st.header(" Settings")
    train_dir = st.text_input("Train folder", value="dataset")
    val_dir   = st.text_input("Validation folder", value="dataset  validation")
    ckpt_path = st.text_input("Checkpoint file", value="best_model.pth")

    model_name = st.selectbox("Backbone", ["resnet18", "efficientnet_b0"], index=0)

    batch_size = st.number_input("Batch size", 8, 256, 32, 8)
    num_workers = st.number_input("Num workers", 0, 8, 0, 1, help="Use 0 on Windows/Streamlit to avoid issues")

    # Stage 1: head-only
    st.subheader("Stage 1: Head-only training")
    s1_epochs = st.number_input("Epochs (stage 1)", 1, 100, 5, 1)
    s1_lr = st.number_input("LR (stage 1)", 1e-6, 1.0, 5e-4, format="%g")

    # Stage 2: full/partial fine-tune
    st.subheader("Stage 2: Fine-tune")
    s2_epochs = st.number_input("Epochs (stage 2)", 1, 200, 20, 1)
    s2_lr = st.number_input("LR (stage 2)", 1e-6, 1.0, 1e-5, format="%g")
    unfreeze_mode = st.selectbox("Unfreeze scope", ["last_block", "all"], index=0)

    patience = st.number_input("Early stopping patience", 1, 50, 7, 1)
    use_amp = st.checkbox("Use mixed precision (AMP)", value=True)

    train_btn = st.button(" Train / Re-train")
    delete_btn = st.button(" Delete Checkpoint")

# =========================
# Transforms (stronger train aug)
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# =========================
# Load datasets (with validations)
# =========================
def verify_folders(train_dir: str, val_dir: str) -> bool:
    ok = True
    if not os.path.isdir(train_dir):
        st.error(f"Train folder not found: {train_dir}")
        ok = False
    if not os.path.isdir(val_dir):
        st.error(f"Validation folder not found: {val_dir}")
        ok = False
    return ok

@st.cache_resource(show_spinner=False)
def load_datasets(train_dir: str, val_dir: str):
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset   = datasets.ImageFolder(val_dir,   transform=val_transform)
    return train_dataset, val_dataset

if verify_folders(train_dir, val_dir):
    train_dataset, val_dataset = load_datasets(train_dir, val_dir)
    class_names = train_dataset.classes
    num_classes = len(class_names)

    st.write(f"**Detected classes ({num_classes})**: `{class_names}`")

    # Class distribution
    counts = Counter([y for _, y in train_dataset.samples])
    dist = {class_names[i]: counts.get(i, 0) for i in range(num_classes)}
    st.write("**Train class counts:**", dist)

    # DataLoaders
    def make_loaders():
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        return train_loader, val_loader

    train_loader, val_loader = make_loaders()
else:
    st.stop()

# =========================
# Model Factory
# =========================

def create_model(name: str, num_classes: int):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("Unsupported model")
    model = model.to(device)
    return model, device

model, device = create_model(model_name, num_classes)

# =========================
# Safe checkpoint loading
# =========================

def safe_load_checkpoint(model: nn.Module, path: str, device):
    if not os.path.exists(path):
        return "No checkpoint found.", False
    try:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state, strict=True)
        model.eval()
        return "Loaded checkpoint (exact match).", True
    except RuntimeError:
        state = torch.load(path, map_location=device)
        # Drop final classifier keys depending on backbone
        drop_prefixes = ["fc.", "classifier.1."]
        filtered = {k: v for k, v in state.items() if not any(k.startswith(p) for p in drop_prefixes)}
        model.load_state_dict(filtered, strict=False)
        model.eval()
        return "Head mismatch: loaded backbone weights; classification head re-initialized.", True
    except Exception as e:
        return f"Failed to load checkpoint: {e}", False

# Try load existing
if os.path.exists(ckpt_path):
    msg, ok = safe_load_checkpoint(model, ckpt_path, device)
    st.info(msg)
else:
    st.warning("No saved model found yet. Train the model to create one.")

# =========================
# Loss with class weights (handles imbalance)
# =========================
labels_list = [y for _, y in train_dataset.samples]
class_counts = np.bincount(labels_list, minlength=num_classes)
weights = (class_counts.sum() / (num_classes * np.maximum(class_counts, 1))).astype(np.float32)
class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# =========================
# Utilities
# =========================

def set_trainable(model: nn.Module, mode: str, backbone: str):
    """mode: 'head', 'last_block', 'all'"""
    for p in model.parameters():
        p.requires_grad = False

    if backbone == "resnet18":
        if mode == 'head':
            for p in model.fc.parameters():
                p.requires_grad = True
        elif mode == 'last_block':
            for name, p in model.named_parameters():
                if name.startswith('layer4') or name.startswith('fc'):
                    p.requires_grad = True
        elif mode == 'all':
            for p in model.parameters():
                p.requires_grad = True
    else:  # efficientnet_b0
        if mode == 'head':
            for p in model.classifier.parameters():
                p.requires_grad = True
        elif mode == 'last_block':
            # Unfreeze last conv block (features.6/7) + classifier
            for name, p in model.named_parameters():
                if name.startswith('features.6') or name.startswith('features.7') or name.startswith('classifier'):
                    p.requires_grad = True
        elif mode == 'all':
            for p in model.parameters():
                p.requires_grad = True


def run_epoch(model, loader, optimizer, scaler, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size_local = inputs.size(0)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)

        if train:
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * batch_size_local
        running_corrects += (preds == labels).sum().item()
        total += batch_size_local

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = running_corrects / max(total, 1)
    return epoch_loss, epoch_acc


def train_with_early_stopping(model, train_loader, val_loader, s1_epochs, s2_epochs, s1_lr, s2_lr, unfreeze_mode, patience, ckpt_path):
    best_val_acc = 0.0
    epochs_no_improve = 0
    history = []
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Stage 1: head-only
    set_trainable(model, 'head', model_name)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=float(s1_lr))

    for epoch in range(1, int(s1_epochs)+1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, scaler, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, optimizer, scaler, device, train=False)
        dt = time.time() - t0
        history.append({"stage": 1, "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc, "time": dt})
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
        st.write(f"Stage 1 | Epoch {epoch}/{s1_epochs} • train_acc={tr_acc:.4f} • val_acc={va_acc:.4f} • time={dt:.1f}s")
        if epochs_no_improve >= patience:
            st.info("Early stopping triggered in Stage 1")
            break

    # Stage 2: fine-tune
    set_trainable(model, unfreeze_mode, model_name)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=float(s2_lr))

    epochs_no_improve = 0
    for epoch in range(1, int(s2_epochs)+1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, scaler, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, optimizer, scaler, device, train=False)
        dt = time.time() - t0
        history.append({"stage": 2, "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc, "time": dt})
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
        st.write(f"Stage 2 | Epoch {epoch}/{s2_epochs} • train_acc={tr_acc:.4f} • val_acc={va_acc:.4f} • time={dt:.1f}s")
        if epochs_no_improve >= patience:
            st.info("Early stopping triggered in Stage 2")
            break

    return best_val_acc, history

# =========================
# Train / Delete buttons
# =========================
colA, colB = st.columns(2)
with colA:
    if train_btn:
        with st.spinner("Training in progress..."):
            best_acc, history = train_with_early_stopping(
                model, train_loader, val_loader,
                s1_epochs=s1_epochs, s2_epochs=s2_epochs,
                s1_lr=s1_lr, s2_lr=s2_lr,
                unfreeze_mode=unfreeze_mode, patience=patience,
                ckpt_path=ckpt_path
            )
        st.success(f"Training complete. Best validation accuracy: **{best_acc:.4f}**")

with colB:
    if delete_btn:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            st.warning("Deleted saved checkpoint. Please train again.")
        else:
            st.info("No checkpoint file to delete.")

# =========================
# Prediction utilities
# =========================

def predict_image(img_pil: Image.Image, model: nn.Module, device, transform, class_names):
    img_t = transform(img_pil).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return class_names[pred_idx.item()], float(conf.item())

st.subheader(" Predict on an image")
up = st.file_uploader("Upload a clothing image", type=["jpg", "jpeg", "png"])

if up is not None:
    img = Image.open(up).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Reload best checkpoint (if exists) before predicting
    if os.path.exists(ckpt_path):
        _msg, _ = safe_load_checkpoint(model, ckpt_path, device)

    if st.button("Predict"):
        label, conf = predict_image(img, model, device, val_transform, class_names)
        st.success(f"Prediction: **{label}**  |  Confidence: **{conf*100:.1f}%**")

# =========================
# Tips
# =========================
with st.expander(" Training Tips"):
    st.markdown(
        """
- Ensure **balanced classes** or add more images to classes with low counts.
- If validation accuracy plateaus, try switching **Unfreeze scope** to `all` and reduce **LR (stage 2)**.
- Increase **Epochs** for both stages gradually if underfitting.
- Keep validation set clean (no augmentations) and non-overlapping with train.
- Use a **GPU** for faster training: training on CPU will work but be slow.
        """
    )

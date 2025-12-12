import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
from medmnist import RetinaMNIST
from medmnist.dataset import INFO
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 参数设置
data_flag = 'retinamnist'
download = True
batch_size = 16
lr = 0.001
epochs = 50

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据信息
info = INFO[data_flag]
task = info['task']
n_channels = info['n_channels']
n_classes = len(info['label'])

# 数据预处理
data_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[.5], std=[.5])
])

# 加载数据集
train_dataset = RetinaMNIST(split='train', transform=data_transform, download=download)
val_dataset = RetinaMNIST(split='val', transform=data_transform, download=download)
test_dataset = RetinaMNIST(split='test', transform=data_transform, download=download)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)


def plot_auc_acc_roc(model, test_loader, device, n_classes):
    """
    绘制测试集上的 Accuracy, AUC 和 ROC 曲线（适用于多分类）

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 'cuda' 或 'cpu'
        n_classes: 类别数量（RetinaMNIST 为 5）
    """
    model.eval()

    all_probs = []
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device).squeeze().long()
            output = model(data)  # [B, C]
            probs = F.softmax(output, dim=1)  # 转为概率
            pred = output.max(1)[1]  # 预测类别

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.asarray(all_labels)
    all_preds = np.asarray(all_preds)

    # === 1. 计算 Accuracy ===
    acc = accuracy_score(all_labels, all_preds)

    # === 2. 计算多类 ROC 和 AUC（One-vs-Rest）===
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    # 将标签 one-hot 编码
    all_labels_bin = label_binarize(all_labels, classes=list(range(n_classes)))

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(all_labels_bin[:, i], all_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # 计算宏平均 AUC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr_macro = all_fpr
    tpr_macro = mean_tpr
    roc_auc_macro = auc(fpr_macro, tpr_macro)

    # === 3. 绘图 ===
    plt.figure(figsize=(10, 8))

    colors = ['aqua', 'darkorange', 'cornflowerblue', 'deeppink', 'green']
    class_names = [f'Class {i}' for i in range(n_classes)]

    for i, color in zip(range(n_classes), colors[:n_classes]):
        plt.plot(fpr[i], tpr[i], lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})',
                 color=color)

    # 绘制宏平均 ROC
    plt.plot(fpr_macro, tpr_macro,
             label=f'Macro-average (AUC = {roc_auc_macro:.2f})',
             color='navy', linestyle='--', lw=2)

    # 对角线
    plt.plot([0, 1], [0, 1], 'k--', lw=1)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'RetinaMNIST - ROC Curve\nAccuracy = {acc:.2f}%, Macro AUC = {roc_auc_macro:.2f}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # === 4. 输出结果 ===
    print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro-average AUC: {roc_auc_macro:.4f}")
    for i in range(n_classes):
        print(f"AUC (Class {i}): {roc_auc[i]:.4f}")

    return acc, roc_auc_macro
# 构建模型（以简单的 CNN 为例）
from model import UNetClassifier


model = UNetClassifier(in_channels=n_channels, num_classes=n_classes).to(device)

# 损失函数和优化器

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
# 训练循环
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device).squeeze().long()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    acc = 100. * correct / total
    return running_loss / len(loader), acc

# 验证循环
def val_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device).squeeze().long()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100. * correct / total
    return running_loss / len(loader), acc

# 开始训练
best_val_acc = 0.0
for epoch in range(epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = val_epoch(model, val_loader, criterion, device)

    print(f"Epoch [{epoch+1}/{epochs}], "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_retinamnist_model.pth")

print(f"Training finished. Best validation accuracy: {best_val_acc:.2f}%")
acc, auc_score = plot_auc_acc_roc(model, test_loader, device, n_classes=5)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

# -----------------------------
# Modèle
# -----------------------------
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# -----------------------------
# PGD Attack (pour l'entraînement)
# -----------------------------
def pgd_attack(model, images, labels, epsilon, alpha, num_iter):
    ori_images = images.clone().detach()

    adv_images = images.clone().detach()
    adv_images += torch.empty_like(adv_images).uniform_(-epsilon, epsilon)
    adv_images = torch.clamp(adv_images, 0, 1)

    for _ in range(num_iter):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)

        model.zero_grad()
        loss.backward()

        adv_images = adv_images + alpha * adv_images.grad.sign()

        # Projection L∞
        eta = torch.clamp(adv_images - ori_images, -epsilon, epsilon)
        adv_images = torch.clamp(ori_images + eta, 0, 1).detach()

    return adv_images

# -----------------------------
# Données
# -----------------------------
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=64, shuffle=True
)

# -----------------------------
# Entraînement PGD robuste
# -----------------------------
model = SimpleNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epsilon = 0.2
alpha = 0.01
pgd_steps = 20
epochs = 10

for epoch in range(epochs):
    total_loss = 0

    for images, labels in train_loader:
        # Génération PGD
        images_adv = pgd_attack(
            model,
            images,
            labels,
            epsilon,
            alpha,
            pgd_steps
        )

        # Entraînement sur images adversariales
        outputs = model(images_adv)
        loss = F.cross_entropy(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.3f}")

torch.save(model.state_dict(), "mnist_model_pgd_robust.pth")
print("Modèle robuste PGD sauvegardé")

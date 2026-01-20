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
# FGSM
# -----------------------------
def fgsm_attack(model, image, label, epsilon):
    image.requires_grad = True
    output = model(image)
    loss = F.cross_entropy(output, label)

    model.zero_grad()
    loss.backward()

    grad_sign = image.grad.sign()
    adv_image = image + epsilon * grad_sign
    return torch.clamp(adv_image, 0, 1).detach()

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
# Entraînement adversarial
# -----------------------------
model = SimpleNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epsilon = 0.15
epochs = 5

for epoch in range(epochs):
    total_loss = 0

    for images, labels in train_loader:
        # Images normales
        output_clean = model(images)
        loss_clean = F.cross_entropy(output_clean, labels)

        # Images adversariales
        images_adv = fgsm_attack(model, images, labels, epsilon)
        output_adv = model(images_adv)
        loss_adv = F.cross_entropy(output_adv, labels)

        # Perte combinée
        loss = 0.5 * loss_clean + 0.5 * loss_adv

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.3f}")

torch.save(model.state_dict(), "mnist_model_robust.pth")
print("Modèle robuste sauvegardé : mnist_model_robust.pth")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from pgd_attack import pgd_attack


# -----------------------------
# 1. Modèle simple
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
# 2. Chargement des données
# -----------------------------
transform = transforms.ToTensor()

test_dataset = torchvision.datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=1, shuffle=True
)

# -----------------------------
# 3. Charger un modèle entraîné
# -----------------------------
model = SimpleNN()
# model.load_state_dict(torch.load("mnist_model.pth", map_location="cpu")) # Pour présentation vidéo enlever en fonction de si on veut montrer attaque
# model.load_state_dict(torch.load("mnist_model_robust.pth"))  # Pour présentation vidéo enlever en fonction de si on veut montrer attaque + protection
model.load_state_dict(torch.load("mnist_model_pgd_robust.pth")) # Entrainement modèle contre attaque PGD
model.eval()

# -----------------------------
# 4. Méthode FGSM
# -----------------------------
def fgsm_attack(image, epsilon, gradient):
    sign_gradient = gradient.sign()
    perturbed_image = image + epsilon * sign_gradient
    return torch.clamp(perturbed_image, 0, 1)

# -----------------------------
# 5. Démonstration
# -----------------------------
epsilon = 0.15

for image, label in test_loader:
    image.requires_grad = True

    output = model(image)
    pred = output.argmax(dim=1)

    if pred.item() != label.item():
        continue  # on veut un exemple bien classé

    loss = F.cross_entropy(output, label)
    model.zero_grad()
    loss.backward()

    gradient = image.grad.data
#   adv_image = fgsm_attack(image, epsilon, gradient) # à décommenter si on veut générer attaque par FGSM

    adv_image = pgd_attack(                           # à décommenter si on veut générer attaque par FGSM
        model,
        image,
        label,
        epsilon=0.3,
        alpha=0.01,
        num_iter=40
    )

    # Prédiction sur l'image adversariale
    adv_output = model(adv_image)
    adv_pred = adv_output.argmax(dim=1)

    # Affichage
    plt.figure(figsize=(8,4))

    plt.subplot(1,2,1)
    plt.title(f"Original - Prédit: {pred.item()}")
    plt.imshow(image.detach().squeeze(), cmap="gray")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.title(f"Adversarial - Prédit: {adv_pred.item()}")
    plt.imshow(adv_image.detach().squeeze(), cmap="gray")
    plt.axis("off")

    diff = (adv_image - image).abs()

    plt.figure()
    plt.title("Perturbation (amplifiée x10)")
    plt.imshow((diff * 10).detach().squeeze(), cmap="gray")
    plt.axis("off")

    plt.show()


    
    

    break

import torch
import torch.nn.functional as F

def pgd_attack(
    model,
    images,
    labels,
    epsilon=0.3,
    alpha=0.01,
    num_iter=40
):
    """
    PGD attack (L_inf)

    model    : réseau de neurones
    images   : images originales
    labels   : vraies classes
    epsilon  : perturbation maximale (L∞)
    alpha    : taille du pas
    num_iter : nombre d'itérations
    """

    # Image de départ
    ori_images = images.clone().detach()

    # Initialisation (optionnelle mais recommandée)
    adv_images = images.clone().detach()
    adv_images += torch.empty_like(adv_images).uniform_(-epsilon, epsilon)
    adv_images = torch.clamp(adv_images, 0, 1)

    for _ in range(num_iter):
        adv_images.requires_grad = True

        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)

        model.zero_grad()
        loss.backward()

        # Étape gradient
        grad_sign = adv_images.grad.sign()
        adv_images = adv_images + alpha * grad_sign

        # Projection dans la boule L∞
        eta = torch.clamp(adv_images - ori_images, min=-epsilon, max=epsilon)
        adv_images = torch.clamp(ori_images + eta, 0, 1).detach()

    return adv_images

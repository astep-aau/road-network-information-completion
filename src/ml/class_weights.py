import torch


def compute_class_weights(train_labels, num_classes, power=1.0):
    """Returns one weight per road type for the loss, so mistakes on rare road types can cost more than mistakes on
    common ones. Shared by all models, so they are trained with the same weights and can be compared fairly.

    The weight of a road type is: number of training segments / (number of road types that occur * its segments),
    raised to `power`. A road type with an average number of segments gets weight 1. A road type with no training
    segments gets weight 0, since there is nothing to learn from it (and dividing by 0 would give infinity).

    train_labels: The labels of the TRAINING segments only. Validation and test labels must never be passed in,
                  or the model would learn from them.
    num_classes:  The number of road types, so every road type gets a weight, also those with no training segments.
    power:        How strongly rare road types are favoured. 1 gives the full weights, 0.5 their square root (softer),
                  0 gives every road type weight 1 (no weighting). Models pass config.CLASS_WEIGHT_POWER.
    """
    # bincount counts the segments per label, e.g. [0, 0, 2] gives [2, 0, 1].
    # minlength makes sure road types with no training segments are counted too (as 0).
    counts = torch.bincount(train_labels, minlength=num_classes).float()

    # Only the road types that occur get a weight, the rest stay 0 (and we never divide by their count of 0)
    class_weights = torch.zeros(num_classes, device=train_labels.device)
    present = counts > 0
    class_weights[present] = len(train_labels) / (present.sum() * counts[present])
    class_weights[present] = class_weights[present] ** power

    return class_weights

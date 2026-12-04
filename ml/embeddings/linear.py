"""Fit and score a regularized binary classifier with JSON-compatible weights."""


def fit_binary(features, targets, torch):
    if len(set(targets)) < 2:
        raise ValueError("Both positive and negative training examples are required")
    x = torch.tensor(features, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    means = x.mean(dim=0)
    scales = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    x = (x - means) / scales
    weights = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        errors = torch.nn.functional.binary_cross_entropy_with_logits(x @ weights + bias, y)
        penalized = errors + 0.02 * weights.square().sum()
        penalized.backward()
        return penalized

    optimizer.step(loss)
    return {"means": means.tolist(), "scales": scales.tolist(), "weights": weights.tolist(), "bias": bias.item()}


def decision_score(values, model):
    return model["bias"] + sum(weight * (value - mean) / scale for weight, value, mean, scale in
                               zip(model["weights"], values, model["means"], model["scales"], strict=True))

import numpy as np

#######################################################
# DO NOT MODIFY ANY CODE OTHER THAN THOSE TODO BLOCKS #
#######################################################

def binary_train(X, y, loss="perceptron", w0=None, b0=None, step_size=0.5, max_iterations=1000):

    N, D = X.shape
    assert len(np.unique(y)) == 2

    w = np.zeros(D)
    if w0 is not None:
        w = w0.copy()

    b = 0
    if b0 is not None:
        b = b0

    if loss == "perceptron":
        ################################################
        # TODO 1
        ################################################
        y_signed = np.where(y == 0, -1, 1)

        for _ in range(max_iterations):
            scores = X @ w + b
            margins = y_signed * scores

            indicator = (margins <= 0).astype(float)

            grad_w = -np.mean((indicator * y_signed)[:, None] * X, axis=0)
            grad_b = -np.mean(indicator * y_signed)

            w -= step_size * grad_w
            b -= step_size * grad_b

    elif loss == "logistic":
        ################################################
        # TODO 2
        ################################################
        y_signed = np.where(y == 0, -1, 1)

        for _ in range(max_iterations):
            scores = X @ w + b
            probs = sigmoid(-y_signed * scores)

            grad_w = np.mean((-y_signed * probs)[:, None] * X, axis=0)
            grad_b = np.mean(-y_signed * probs)

            w -= step_size * grad_w
            b -= step_size * grad_b

    else:
        raise "Undefined loss function."

    assert w.shape == (D,)
    return w, b


def sigmoid(z):
    ############################################
    # TODO 3
    ############################################
    return 1 / (1 + np.exp(-z))


def binary_predict(X, w, b):
    N, D = X.shape

    #############################################################
    # TODO 4
    #############################################################
    scores = X @ w + b
    preds = (scores >= 0).astype(int)

    assert preds.shape == (N,)
    return preds


def multiclass_train(X, y, C,
                     w0=None,
                     b0=None,
                     gd_type="sgd",
                     step_size=0.5,
                     max_iterations=1000):

    N, D = X.shape

    w = np.zeros((C, D))
    if w0 is not None:
        w = w0.copy()

    b = np.zeros(C)
    if b0 is not None:
        b = b0.copy()

    np.random.seed(42)  # DO NOT CHANGE

    if gd_type == "sgd":
        ####################################################
        # TODO 5
        ####################################################
        for _ in range(max_iterations):
            n = np.random.choice(N)

            x_n = X[n]
            y_n = y[n]

            scores = w @ x_n + b
            scores -= np.max(scores)  # numerical stability

            exp_scores = np.exp(scores)
            probs = exp_scores / np.sum(exp_scores)

            probs[y_n] -= 1  # gradient of softmax loss

            w -= step_size * probs[:, None] * x_n[None, :]
            b -= step_size * probs

    elif gd_type == "gd":
        ####################################################
        # TODO 6
        ####################################################
        for _ in range(max_iterations):
            scores = X @ w.T + b
            scores -= np.max(scores, axis=1, keepdims=True)

            exp_scores = np.exp(scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

            Y = np.zeros_like(probs)
            Y[np.arange(N), y] = 1

            grad_w = (probs - Y).T @ X / N
            grad_b = np.mean(probs - Y, axis=0)

            w -= step_size * grad_w
            b -= step_size * grad_b

    else:
        raise "Undefined algorithm."

    assert w.shape == (C, D)
    assert b.shape == (C,)
    return w, b


def multiclass_predict(X, w, b):
    N, D = X.shape

    #############################################################
    # TODO 7
    #############################################################
    scores = X @ w.T + b
    preds = np.argmax(scores, axis=1)

    assert preds.shape == (N,)
    return preds

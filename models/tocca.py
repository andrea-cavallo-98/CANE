"""
TOCCA: Task-Optimal CCA (Couture, Kwitt, Marron, Troester, Perou, Niethammer, 2019, arXiv:1907.07739).

PyTorch port of the official implementation https://github.com/hdcouture/TOCCA, file tocca.py
(commit 1bfbfc28556c014252e5d95e103a9ae04a390f34; Keras 2.2.4 / TensorFlow 1.13; MIT License, Copyright (c) 2019
Heather Couture). Layers, losses and their order follow the original line by line; the corresponding Keras code is
quoted in the comments ("orig:"). Changes are marked "# CHANGE:" and summarized here:

  1. Framework: Keras / TensorFlow 1.x -> PyTorch. The original relies on Keras 2.2.4 / TF 1.x internals
     (keras.engine, K.in_train_phase, add_update, K.tensorflow_backend sessions) that no longer exist. Mapping:
     Dense -> nn.Linear with the Keras initialization (glorot_uniform kernel, zero bias); BatchNormalization(momentum)
     -> nn.BatchNorm1d(momentum=1-momentum, eps=1e-3) (Keras: moving = momentum*moving + (1-momentum)*batch,
     eps 1e-3, center and scale); Dropout -> nn.Dropout; the custom layers BatchNorm, ZCA and StochasticDecorrelation
     are ported with the same train / test behaviour (statistics updated in training and used at test time).
  2. Keras kernel_regularizer=l2(w) adds w * sum(W**2) of every Dense kernel to the loss (biases and batch-norm
     parameters are not regularized); computed explicitly in l2_penalty() (torch weight_decay would use w/2 and also
     decay biases and batch-norm parameters).
  3. Regression (new; the paper states that the task loss can be any task loss, e.g. regression): the shared task
     layer is a linear Dense(1) instead of Dense(nclasses, softmax), the task loss is the mean squared error.
  4. The model returns the shared representations and the per-view task outputs instead of a Keras multi-output
     model; TOCCA.loss() reproduces the loss of the compiled Keras model: sum of the per-view task losses
     + l2dist_weight * l2dist + L2 kernel penalties + soft-decorrelation activity regularizers (SD).
  5. create_model's alternative list form of layer_size (per-modality sizes) is not ported: its second branch builds
     the sizes [0, 1, ..., layers-1]; only an int is accepted.
  6. Optional joint readout (readout="mlp"), reconstructed from the paper, not in the released code: for multi-view
     prediction on XRMB (Sec. 4.3) the paper "concatenated the original input features from both views with the
     projections from both views" and trained an LDA classifier on them, after TOCCA. Here the readout is an MLP like
     the readout of our CANE models (one hidden layer of 128 units, LeakyReLU(0.1), dropout, xavier-uniform weights,
     bias 0.01) on the shared representations [B_1, B_2] (readout_input="shared", default: the joint form of the
     paper's task function f_task(B_1, B_2), as the MLP readouts of our CCA baselines on their projections);
     readout_input="raw+shared" also feeds the raw inputs [X_1, X_2] (the paper's XRMB evaluation protocol), trained
     end to end; the prediction is the readout output. readout_loss="replace" (default): the joint readout takes the role of
     the shared task layer f_task, i.e. its task loss replaces the per-view task losses (loss = readout task loss +
     l2dist_weight * l2dist + regularizers; the per-view softmax layer is not built). readout_loss="add": the readout
     task loss is added to the per-view task losses (end-to-end analogue of the paper's two-stage XRMB pipeline).
"""
import torch
import torch.nn as nn
import torch.nn.init as init

eps = 1e-12


def keras_dense(d_in, d_out, bias=True):
    """CHANGE (1): nn.Linear with the Keras Dense initialization (glorot_uniform kernel, zero bias)."""
    layer = nn.Linear(d_in, d_out, bias=bias)
    init.xavier_uniform_(layer.weight)
    if bias:
        init.zeros_(layer.bias)
    return layer


class ZCA(nn.Module):
    """ZCA whitening layer."""

    def __init__(self, dim, momentum, r=1e-3):
        super(ZCA, self).__init__()
        self.momentum = momentum
        if r is True:
            r = 1e-3
        self.r = r
        self.register_buffer("U", torch.eye(dim))     # orig: add_weight(..., initializer=Identity(), trainable=False)

    def forward(self, X):
        X0 = X @ self.U                                # orig: X0 = K.dot(X, self.U)
        if not self.training:                          # orig: if training in {0, False}: return X0
            return X0

        n = X.shape[0]
        C = X.T @ X / (n - 1)                          # orig: C = K.dot(K.transpose(X), X) / K.cast(n-1, 'float32')
        # orig: self.C = self.momentum * self.C + (1-self.momentum) * C   (never used, see the module docstring)

        C = C + self.r * torch.eye(C.shape[0], device=X.device, dtype=X.dtype)

        D, V = torch.linalg.eigh(C)                    # orig: [D, V] = eigh(C)

        # Added to increase stability
        posBool = D > eps
        D = D[posBool]
        V = V[:, posBool]

        U = V @ torch.diag(torch.reciprocal(torch.sqrt(D))) @ V.T
        U = U.T

        self.U = U.detach()                            # orig: self.add_update([(self.U, U)], X)

        X_updated = X @ U
        return X_updated                               # orig: K.in_train_phase(X_updated, X0, training=training)


def SDL(X, l1=0., l2=0.):
    """Stochastic decorrelation loss.  From Chang, 2018 paper (orig: Regularizer class SDL, batch covariance)."""
    Ci = X.T @ X / (X.shape[0] - 1 + 1e-6)
    C = Ci                                             # orig: C = 0.0 * self.C + Ci  (first-call branch, see docstring)
    reg = l1 * (C.abs().sum() - torch.diagonal(C).abs().sum()) + l2 * ((C ** 2).sum() - (torch.diagonal(C) ** 2).sum())
    return reg


class StochasticDecorrelation(nn.Module):
    """Layer for Stochastic decorrelation loss.  From Chang, 2018 paper (identity layer + activity regularizer)."""

    def __init__(self, d, momentum, l1=0., l2=0.):
        super(StochasticDecorrelation, self).__init__()
        self.d = d
        self.momentum = momentum
        self.l1 = l1
        self.l2 = l2
        self.activity_loss = None

    def forward(self, X):
        # orig: self.activity_regularizer = SDL(...), added by Keras to the training loss
        self.activity_loss = SDL(X, self.l1, self.l2) if self.training else None
        return X


class BatchNorm(nn.Module):
    """Batch normalization without extra translation and scaling weights."""

    def __init__(self, dim, momentum=0.99, epsilon=1e-6):
        super(BatchNorm, self).__init__()
        self.momentum = momentum
        self.epsilon = epsilon
        self.register_buffer("moving_mean", torch.zeros(dim))         # orig: moving_mean_initializer='zeros'
        self.register_buffer("moving_variance", torch.ones(dim))      # orig: moving_variance_initializer='ones'

    def forward(self, inputs):
        X0 = None
        if not self.training:
            X0 = (inputs - self.moving_mean) / torch.sqrt(self.moving_variance + self.epsilon)
            return X0

        mean = inputs.mean(dim=0)                                    # orig: K.mean(inputs, axis=0)
        variance = inputs.var(dim=0, unbiased=False)                 # orig: K.var(inputs, axis=0)  (biased)

        mean = self.momentum * self.moving_mean + (1 - self.momentum) * mean
        variance = self.momentum * self.moving_variance + (1 - self.momentum) * variance

        self.moving_mean = mean.detach()                             # orig: self.add_update([(self.moving_mean, mean),
        self.moving_variance = variance.detach()                     #        (self.moving_variance, variance)], inputs)

        X_updated = (inputs - mean) / torch.sqrt(variance + self.epsilon)
        return X_updated


_EPSILON = 10e-8


def categorical_crossentropy_missing(target, output):
    """Categorical crossentropy loss, but ignore any samples with no label (output = softmax probabilities)"""
    # scale preds so that the class probas of each sample sum to 1
    output = output / (output.sum(dim=1, keepdim=True) + _EPSILON)
    # avoid numerical instability with _EPSILON clipping
    output = output.clamp(_EPSILON, 1.0 - _EPSILON)
    # identify samples with label (should have 1 for one of the classes)
    select = (target.max(dim=1).values > 0.5).float()
    ce = -(target * torch.log(output)).sum(dim=1)
    # only sum across samples with label
    return (ce * select).sum() / (select.sum() + _EPSILON)


def l2dist(H1, H2):
    """Squared Frobenius matrix norm of distance between two modalities.
    orig: l2dist(X, ncomp) on the concatenation X = [H1, H2], H1 = X[:, :ncomp], H2 = X[:, d:d+ncomp], ncomp =
    shared_size = d; here H1 and H2 are passed directly (same value)."""
    H1bar = H1
    H2bar = H2
    diff = H1bar - H2bar
    return (diff ** 2).sum() / diff.shape[0]


class TOCCA(nn.Module):
    """Create deep TOCCA model (orig: create_model)."""

    def __init__(self, model_type, nclasses, input_dims, layers, layer_size, shared_size, l2dist_weight=1.0,
                 momentum=0.99, l2_weight=0, sd_weight=0, zca_r=1e-4, dropout=None, task="classification",
                 readout=None, readout_input="shared", readout_hidden=128, readout_loss="replace"):
        super(TOCCA, self).__init__()
        assert model_type in ("w", "sd", "nd"), model_type
        assert isinstance(layer_size, int), "CHANGE (5): only an int layer_size is supported"
        layer_size = [[layer_size for l in range(layers)] for m in range(len(input_dims))]
        self.model_type, self.task = model_type, task
        self.l2dist_weight, self.l2_weight = l2dist_weight, l2_weight

        # create individual layers
        self.views = nn.ModuleList()
        for m, (dim, cur_layer_size) in enumerate(zip(input_dims, layer_size)):
            x = []
            d = dim

            # dense layers
            for layer, ls in enumerate(cur_layer_size):
                x += [keras_dense(d, ls), nn.ReLU()]                      # orig: Dense(ls, activation='relu', l2)
                x += [nn.BatchNorm1d(ls, eps=1e-3, momentum=1 - momentum)]  # orig: BatchNormalization(momentum)
                if dropout is not None and dropout > 0:
                    x += [nn.Dropout(dropout)]                          # orig: Dropout(dropout)
                d = ls

            # shared layer
            x += [keras_dense(d, shared_size, bias=False)]              # orig: Dense(shared_size, use_bias=False, l2)
            x += [BatchNorm(shared_size, momentum=momentum)]

            # apply whitening or soft decorrelation
            if model_type == 'w':
                x += [ZCA(shared_size, momentum=momentum, r=zca_r)]
            elif model_type == 'sd':
                x += [StochasticDecorrelation(shared_size, momentum, l1=sd_weight)]

            self.views.append(nn.Sequential(*x))

        # softmax output, shared across modalities (orig: Dense(nclasses, activation='softmax', l2))
        # CHANGE (3): regression -> linear Dense(1)
        # CHANGE (6): not built when the joint readout replaces the per-view task losses
        assert readout in (None, "none", "mlp") and readout_input in ("raw+shared", "shared")
        assert readout_loss in ("replace", "add"), readout_loss
        self.readout, self.readout_input = (None if readout == "none" else readout), readout_input
        per_view_head = self.readout is None or readout_loss == "add"
        self.dense = keras_dense(shared_size, nclasses if task == "classification" else 1) if per_view_head else None
        self.softmax = nn.Softmax(dim=1)

        # CHANGE (6): joint MLP readout on the raw inputs and the shared representations of both views
        if self.readout == "mlp":
            d_in = len(input_dims) * shared_size + (sum(input_dims) if readout_input == "raw+shared" else 0)
            self.readout_mlp = nn.ModuleList([nn.Linear(d_in, readout_hidden),
                                              nn.Linear(readout_hidden, nclasses if task == "classification" else 1)])
            for layer in self.readout_mlp:                 # as CCANN.init_weights
                init.xavier_uniform_(layer.weight)
                layer.bias.data.fill_(0.01)
            self.readout_act = nn.LeakyReLU(0.1)
            self.readout_dropout = nn.Dropout(dropout if dropout else 0.0)

    def forward(self, *xs):
        """Returns the shared representations [x_1, x_2, ...] (orig: xindiv / xmerge), the per-view task outputs
        (softmax probabilities for classification, orig: outputs[:-1]; predictions for regression) and the output of
        the joint readout (CHANGE (6); None without readout)."""
        shared = [view(x) for view, x in zip(self.views, xs)]
        outputs = [self.dense(x) for x in shared] if self.dense is not None else []   # CHANGE (6): [] if replaced
        if self.task == "classification":
            outputs = [self.softmax(o) for o in outputs]
        y_readout = None
        if self.readout == "mlp":
            z = torch.cat((list(xs) if self.readout_input == "raw+shared" else []) + shared, dim=1)
            z = self.readout_dropout(self.readout_act(self.readout_mlp[0](z)))
            y_readout = self.readout_mlp[1](z)
            if self.task == "classification":
                y_readout = self.softmax(y_readout)
        return shared, outputs, y_readout

    def l2_penalty(self):
        """CHANGE (2): Keras l2(w) kernel regularizers of all Dense layers, w * sum(W**2)."""
        if not self.l2_weight:
            return 0.0
        return self.l2_weight * sum((m.weight ** 2).sum() for m in self.modules() if isinstance(m, nn.Linear))

    def activity_losses(self):
        """Soft-decorrelation activity regularizers (SD only) of the last training forward pass."""
        losses = [m.activity_loss for m in self.modules()
                  if isinstance(m, StochasticDecorrelation) and m.activity_loss is not None]
        return sum(losses) if losses else 0.0

    def task_loss(self, output, target):
        """orig: categorical_crossentropy_missing on the softmax output; CHANGE (3): MSE for regression."""
        if self.task == "classification":
            return categorical_crossentropy_missing(target, output)
        return ((output - target) ** 2).mean()

    def loss(self, shared, outputs, target, y_readout=None):
        """CHANGE (4): loss of the compiled Keras model (losses = [categorical_crossentropy_missing] * n_views +
        [l2dist_loss], loss weights 1, plus the regularization losses); CHANGE (6): task loss of the joint readout,
        replacing the per-view task losses (readout_loss="replace": outputs is empty) or added to them ("add"); its
        kernels are included in the L2 penalty."""
        task = sum(self.task_loss(o, target) for o in outputs)
        if y_readout is not None:
            task = task + self.task_loss(y_readout, target)
        return task + l2dist(shared[0], shared[1]) * self.l2dist_weight + self.l2_penalty() + self.activity_losses()

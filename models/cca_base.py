"""
Base classes and utilities of mvlearn (https://github.com/mvlearn/mvlearn, release 0.5.0; MIT License, Copyright (c)
2020 The mvlearn developers), collected in one file: BaseEmbed, BaseCCA, _check_regs, _initial_svds,
_deterministic_decomp (mvlearn/embed/base.py), check_Xs, param_as_list (mvlearn/utils/utils.py), SimpleSplitter
(mvlearn/compose/split.py; author: Pierre Ablin), eigh_wrapper, svd_wrapper, sort_svds (mvlearn/utils/linalg.py).
Changes w.r.t. mvlearn, marked "# CHANGE (n)" below; both are required by scikit-learn >= 1.6 and do not change any
computation:
  1. BaseCCA derives from (TransformerMixin, BaseEstimator) instead of (BaseEstimator, TransformerMixin).
  2. SimpleSplitter derives from (TransformerMixin, BaseEstimator) instead of TransformerMixin.
"""
# License: MIT

from abc import abstractmethod
from numbers import Number
import numpy as np
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.utils.validation import check_is_fitted
from sklearn.utils import check_array
from scipy.linalg import eigh
from sklearn.utils.extmath import svd_flip
from scipy.linalg import svd as full_svd
from scipy.sparse import issparse
from scipy.sparse.linalg import svds
from sklearn.utils import check_random_state



class BaseEmbed(BaseEstimator):
    """
    A base class for embedding multiview data.
    Parameters
    """

    def __init__(self):
        pass

    @abstractmethod
    def fit(self, Xs, y=None):
        """
        A method to fit model to multiview data.

        Parameters
        ----------
        Xs : list of array-likes
            - Xs shape: (n_views,)
            - Xs[i] shape: (n_samples, n_features_i)

        y : array, shape (n_samples,), optional

        Returns
        -------
        self: returns an instance of self.
        """

        return self

    @abstractmethod
    def transform(self, Xs):
        """
        Transform data

        Parameters
        ----------
        Xs : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)

        Returns
        -------
        Xs_transformed : list of numpy.ndarray
            - length: n_views
            - Xs_transformed[i] shape: (n_samples, n_components_i)
        """

        pass

    def fit_transform(self, Xs, y=None):
        """
        Fit an embedder to the data and transform the data

        Parameters
        ----------
        Xs : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)

        y : array, shape (n_samples,), optional
            Targets to be used if fitting the algorithm is supervised.

        Returns
        -------
        X_transformed : list of numpy.ndarray
            - X_transformed length: n_views
            - X_transformed[i] shape: (n_samples, n_components_i)
        """
        return self.fit(Xs=Xs, y=y).transform(Xs=Xs)


class BaseCCA(TransformerMixin, BaseEstimator):   # CHANGE (1): mixin first
    """
    A base class for multiview CCA methods.
    """

    def fit(self, Xs, y=None):
        r"""
        Learns decompositions of the views.

        Parameters
        ----------
        Xs : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)
            The data to fit to.

        y : None
            Ignored variable.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        _, _ = self._fit(Xs)
        return self

    def transform(self, Xs):
        """
        Transform the views, projecting them using fitted loadings.

        Parameters
        ----------
        Xs : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)
            The views to transform

        Returns
        -------
        Xs_scores : numpy.ndarray, shape (n_views, n_samples, n_components)
            If `multiview_output`, returns the normed sum of transformed views
        """
        check_is_fitted(self)
        Xs = check_Xs(Xs)
        if len(Xs) != self.n_views_:
            msg = f"Supplied data must have {self.n_views_} views"
            raise ValueError(msg)
        scores = np.asarray([self.transform_view(X, i)
                             for i, X in enumerate(Xs)])
        if self.multiview_output:
            return scores
        else:
            common_scores = sum(scores)
            return common_scores / self.common_score_norms_

    def transform_view(self, X, view):
        """
        Transform a view, projecting it using fitted loadings.

        Parameters
        ----------
        X : numpy.ndarray, shape (n_samples, n_features)
            The view to transform

        view : int
            The numeric index of the single view X with respect to the fitted
            views.

        Returns
        -------
        X_scores : numpy.ndarray, shape (n_samples, n_components)
            Transformed view
        """
        check_is_fitted(self)
        X = check_array(X)
        if self.means_[view] is not None:
            X = X - self.means_[view]
        return X @ self.loadings_[view]

    def fit_transform(self, Xs, y=None):
        """
        Fit CCA to the data and transforms the data.

        Parameters
        ----------
        Xs : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)
            The views to fit and transform

        y : None
            Ignored variable.

        Returns
        -------
        Xs_scores : numpy.ndarray, shape (n_views, n_samples, n_components)
            If `multiview_output`, returns the normed sum of transformed views
        """
        scores, common_scores_normed = self._fit(Xs)
        if self.multiview_output:
            return scores
        else:
            return common_scores_normed

    def canon_corrs(self, scores):
        r"""
        Computes the canonical correlations between scores from all views.

        Parameters
        ----------
        scores: array-like, shape (n_views, n_samples, n_components)
            The CCA scores.

        Returns
        -------
        r : numpy.ndarray, shape (n_components,)
            The canonical correlations between each component. If more than
            two views, returns the correlation matrices.
        """
        check_is_fitted(self)
        scores = check_Xs(scores, multiview=True)
        scores = np.asarray(scores)

        # pearson correlation matrices
        r = np.asarray([
            np.corrcoef(scores[:, :, i].squeeze())
            for i in range(scores.shape[2])
            ])
        if r.shape[1] == 2:
            r = np.asarray([corr[0, 1] for corr in r])
        return r


def _check_regs(regs, n_views):
    """
    Checks the regularization paramters for each view.
    If the regulaization is not None, it must be a float between 0 and 1

    Parameters
    ----------
    regs : float | 'lw' | 'oas' | None, or list, optional (default None)
        MCCA regularization for each data view, which can be important
        for high dimensional data. A list will specify for each view
        separately. If float, must be between 0 and 1 (inclusive).

        - 0 or None : corresponds to SUMCORR-AVGVAR MCCA.

        - 1 : partial least squares SVD (generalizes to more than 2 views)

        - 'lw' : Default ``sklearn.covariance.ledoit_wolf`` regularization

        - 'oas' : Default ``sklearn.covariance.oas`` regularization

    n_views : int
        Number of views

    Returns
    -------
    regs : list of parameters
    """
    regs = param_as_list(regs, n_views)
    for reg in regs:
        if reg is not None and isinstance(reg, Number):
            reg = float(reg)
            assert (reg >= 0) and (reg <= 1), \
                f"regs should be between 0 and 1, not {reg}"
        elif reg is not None and isinstance(reg, str):
            assert reg in ["oas", "lw"], \
                f'{reg} must be in ["oas", "lw"]'
    return regs


def _initial_svds(
    Xs,
    signal_ranks=None,
    normalized_scores=False,
    sval_thresh=None,
):
    """
    Computes a low rank SVD of each view in a list of data views.

    Parameters
    ----------
    Xs : list of array-likes or numpy.ndarray
        - Xs length: n_views
        - Xs[i] shape: (n_samples, n_features_i)
        The data to fit to.

    signal_ranks : None, int, list
        The initial signal rank to compute i.e. rank of the SVD.
        If None, will compute the full SVD.
        Different values can be provided for each view by inputting a list.

    normalized_scores : bool
        Whether or not to return the normalized scores matrix U as the
        primary output (left singular vectors) or the unnormalized scores
        i.e. UD.

    sval_thresh : None, float, or list
        Whether or not to theshold singular values i.e. delete SVD
        components whose singular value is below this threshold. A list
        will specify for each view separately.

    Returns
    -------
    reduced : list of array-like
        The left singular vectors of each view. If `normalized_scores` is
        True, then they are multiplied by the singular values.

    svds : list of tuples
        The low rank SVDs for each data view, (U, D, V) for X = UDV^T
    """

    Xs, n_views, _, _ = check_Xs(Xs, return_dimensions=True)
    signal_ranks = param_as_list(signal_ranks, n_views)
    sval_thresh = param_as_list(sval_thresh, n_views)

    # possibly perform SVDs on some views
    svds = [None] * n_views
    reduced = [None] * n_views
    for b in range(n_views):
        U, D, V = svd_wrapper(Xs[b], rank=signal_ranks[b])

        # possibly threshold SVD components
        if sval_thresh[b] is not None:
            to_keep = D >= sval_thresh[b]
            if sum(to_keep) == 0:
                raise ValueError(
                    f"all singular values of view {b} where thresholded at" +
                    f"{sval_thresh[b]}. Either this view is zero or you" +
                    "should try a smaller threshold value"
                )
            U = U[:, to_keep]
            D = D[to_keep]
            V = V[:, to_keep]
        svds[b] = U, D, V

        if normalized_scores:
            reduced[b] = U
        else:
            reduced[b] = U * D

    return reduced, svds


def _deterministic_decomp(common_scores, scores=None, loadings=None):
    """
    Enforces determinsitic decomposition output. Makes largest absolute value
    entry of common scores positive.
    """
    max_abs_cols = np.argmax(np.abs(common_scores), axis=0)
    signs = np.sign(common_scores[max_abs_cols, range(common_scores.shape[1])])
    common_scores = common_scores * signs
    for b in range(len(scores)):
        if scores is not None:
            scores[b] = scores[b] * signs
        if loadings is not None:
            loadings[b] = loadings[b] * signs

    return common_scores, scores, loadings



def check_Xs(
    Xs,
    multiview=False,
    enforce_views=None,
    copy=False,
    return_dimensions=False,
):
    r"""
    Checks Xs and ensures it to be a list of 2D matrices.

    Parameters
    ----------
    Xs : nd-array, list
        Input data.

    multiview : boolean, (default=False)
        If True, throws error if just 1 data matrix given.

    enforce_views : int, (default=not checked)
        If provided, ensures this number of views in Xs. Otherwise not
        checked.

    copy : boolean, (default=False)
        If True, the returned Xs is a copy of the input Xs,
        and operations on the output will not affect
        the input.
        If False, the returned Xs is a view of the input Xs,
        and operations on the output will change the input.

    return_dimensions : boolean, (default=False)
        If True, the function also returns the dimensions of the multiview
        dataset. The dimensions are n_views, n_samples, n_features where
        n_samples and n_views are respectively the number of views and the
        number of samples, and n_features is a list of length n_views
        containing the number of features of each view.

    Returns
    -------
    Xs_converted : object
        The converted and validated Xs (list of data arrays).

    n_views : int
        The number of views in the dataset. Returned only if
        ``return_dimensions`` is ``True``.

    n_samples : int
        The number of samples in the dataset. Returned only if
        ``return_dimensions`` is ``True``.

    n_features : list
        List of length ``n_views`` containing the number of features in
        each view. Returned only if ``return_dimensions`` is ``True``.
    """
    if not isinstance(Xs, list):
        if not isinstance(Xs, np.ndarray):
            msg = f"If not list, input must be of type np.ndarray,\
                not {type(Xs)}"
            raise ValueError(msg)
        if Xs.ndim == 2:
            Xs = [Xs]
        else:
            Xs = list(Xs)

    n_views = len(Xs)
    if n_views == 0:
        msg = "Length of input list must be greater than 0"
        raise ValueError(msg)

    if multiview:
        if n_views == 1:
            msg = "Must provide at least two data matrices"
            raise ValueError(msg)
        if enforce_views is not None and n_views != enforce_views:
            msg = "Wrong number of views. Expected {} but found {}".format(
                enforce_views, n_views
            )
            raise ValueError(msg)

    Xs = [check_array(X, allow_nd=False, copy=copy) for X in Xs]

    if not len(set([X.shape[0] for X in Xs])) == 1:
        msg = "All views must have the same number of samples"
        raise ValueError(msg)

    if return_dimensions:
        n_samples = Xs[0].shape[0]
        n_features = [X.shape[1] for X in Xs]
        return Xs, n_views, n_samples, n_features
    else:
        return Xs

def param_as_list(param, n_views, single_None=False):
    """
    Returns a parameter as a list

    Parameters
    ----------

    Returns
    -------
    """
    if isinstance(param, list):
        assert len(param) == n_views, \
            f"params {param} must be of length n_views={n_views}"
    elif not (param is None and single_None):
        param = [param] * n_views
    return param



class SimpleSplitter(TransformerMixin, BaseEstimator):   # CHANGE (2): BaseEstimator added
    r"""A transformer that splits the features of a single dataset.

    Take a singleview dataset and transform it in a multiview dataset
    by splitting features to different views

    Parameters
    ----------
    n_features : list of ints
        The number of feature to keep in each split: Xs[i] will have shape
        (n_samples, n_features[i])

    Attributes
    ----------
    n_total_features_ : int
        The number of features in the dataset, equal to the sum of n_features_

    n_views_ : int
        The number of views in the output dataset

    See Also
    --------
    ConcatMerger
    """
    def __init__(self, n_features):
        self.n_features = n_features

    def fit(self, X, y=None):
        r"""Fit to the data.

        Checks that X has a compatible shape.

        Parameters
        ----------
        X : array of shape (n_samples, n_total_features)
            Input dataset

        y
            Ignored

        Returns
        -------
        self : object
            Transformer instance.
        """
        X = check_array(X)
        _, n_total_features = X.shape
        self.n_total_features_ = sum(self.n_features)
        if self.n_total_features_ != n_total_features:
            raise ValueError("The number of features of X should equal the sum"
                             " of n_features")
        self.n_views_ = len(self.n_features)
        return self

    def transform(self, X, y=None):
        r"""Split data

        The singleview dataset and transform it in a multiview dataset
        by splitting features to different views

        Parameters
        ----------
        X : array of shape (n_samples, n_total_features)
            Input dataset

        y
            Ignored

        Returns
        -------
        Xs_transformed : list of array-likes or numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)
        """
        check_is_fitted(self)
        X = check_array(X)
        return np.split(X, np.cumsum(self.n_features)[:-1], axis=1)

    def fit_transform(self, X, y=None):
        r"""Fit to the data and split

        Parameters
        ----------
        X: array of shape (n_samples, n_features)
            Input data

        y : array, shape (n_samples,), optional

        Returns
        -------
        Xs_transformed : list of array-likes
            - Xs shape: (n_views,)
            - Xs[i] shape: (n_samples, n_features_i)
        """
        return self.fit(X, y).transform(X)

    def inverse_transform(self, Xs):
        r"""Take a multiview dataset and merge it in a single view

        The input dimension must match the fitted dimension of the multiview
        dataset.

        Parameters
        ----------
        Xs : list of numpy.ndarray
            - Xs length: n_views
            - Xs[i] shape: (n_samples, n_features_i)
            The input multiview dataset

        Returns
        -------
        X : numpy.ndarray, shape (n_total_features, n_samples)
            The output singleview dataset
        """
        check_is_fitted(self)
        Xs = check_Xs(Xs)
        for X, n_feature in zip(Xs, self.n_features):
            if X.shape[1] != n_feature:
                raise ValueError("The number of features in Xs does not match"
                                 " n_features")

        return np.hstack(Xs)
    

def eigh_wrapper(A, B=None, rank=None, eval_descending=True):
    r"""
    Solves a symmetric eigenvector or genealized eigenvector problem.

        .. math:
            A v = \lambda v

    or

        .. math:
            A v = \labmda B v

    where A (and B) are symmetric (hermetian).

    Parameters
    ----------
    A: array-like, shape (n x n)
        The LHS matrix.

    B: None, array-like, shape (n x n)
        The (optional) RHS matrix.

    rank: None, int
        Number of components to compute.

    eval_descending: bool
        Whether or not to compute largest or smallest eigenvalues.
        If True, will compute largest rank eigenvalues and
        eigenvalues are returned in descending order. Otherwise,
        computes smallest eigenvalues and returns them in ascending order.

    Output
    ------
    evals : numpy.ndarray, shape (rank,)
        Solution eigenvalues

    evecs : numpy.ndarray, shape (n, rank)
        Solution eigenvectors
    """

    if rank is not None:
        n_max_evals = A.shape[0]

        if eval_descending:
            eigvals_idxs = (n_max_evals - rank, n_max_evals - 1)
        else:
            eigvals_idxs = (0, rank - 1)
    else:
        eigvals_idxs = None

    evals, evecs = eigh(a=A, b=B, subset_by_index=eigvals_idxs)

    if eval_descending:
        ev_reordering = np.argsort(-evals)
        evals = evals[ev_reordering]
        evecs = evecs[:, ev_reordering]

    evecs = svd_flip(evecs, evecs.T)[0]

    return evals, evecs


def svd_wrapper(X, rank=None):
    """
    Computes the (possibly partial) SVD of a matrix. Handles the case where
    X is either dense or sparse.

    Parameters
    ----------
    X: array-like,  shape (n, d)

    rank: int, None
        rank of the desired SVD. If None, is set to min(X.shape)

    Output
    ------
    U, D, V

    U: array-like, shape (n, rank)
        Orthonormal matrix of left singular vectors.

    D: list, shape (rank, )
        Singular values in non-increasing order (e.g. D[0] is the largest).

    V: array-like, shape (d, rank)
        Orthonormal matrix of right singular vectors

    """
    if rank is None:
        rank = min(X.shape)

    rank = int(rank)
    assert 1 <= rank and rank <= min(X.shape)

    if rank <= min(X.shape) - 1:
        U, D, V = svds(X, rank)
        U, D, V = sort_svds(U, D, V)

    else:
        assert not issparse(X)

        U, D, V = full_svd(X, full_matrices=False)
        V = V.T

        if rank:
            U = U[:, :rank]
            D = D[:rank]
            V = V[:, :rank]

    # enforce deterministic output
    U, V = svd_flip(U, V.T)
    V = V.T

    return U, D, V


def sort_svds(U, D, V):
    """
    scipy.sparse.linalg.svds orders the singular values backwards,
    this function returns the singular values in decreasing order.

    Parameters
    ----------
    U, D, V : the outputs from scipy.sparse.linalg.svds

    Output
    ------
    U, D, V
        Input ordered by decreasing singular values
    """
    sv_reordering = np.argsort(-D)

    U = U[:, sv_reordering]
    D = D[sv_reordering]
    V = V.T[:, sv_reordering]

    return U, D, V

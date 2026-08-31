# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
"""Cython kernel for the candidate-threshold scan of a single feature.

This is a faithful port of the inner ``for sa`` loop in ``tree.fit_sv``. Every
arithmetic expression is written in the same order as the Python version so
that the two produce bit-identical trees; ``tests/test_cython_kernel.py``
asserts that on random problems.

cdivision is safe here: every denominator is guaranteed non-zero by the
caller's guards (``wleft >= min_leaf_weight >= 1``, ``node_wn - wleft >=
min_leaf_weight``) or by an explicit ``<= 0`` test before the division.
"""

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef inline double _svr(double surface, double volume) noexcept nogil:
    return surface / volume


def scan_feature(
    double[::1] feat_sorted,
    double[::1] lab_sorted,
    double[::1] sw_sorted,
    unsigned char[::1] eval_mask,
    double weight,
    double min_leaf_weight,
    Py_ssize_t min_samples_leaf,
    double tol,
    double node_wn,
    double node_wy,
    double wn_all,
    double[::1] checkpoints,
    double[::1] slope10,
    double[::1] intercept10,
    double S_face_j,
    double surface0,
    double volume0,
    double rec_volume,
    double s_0,
    double s_1,
    double s_origin,
    double rec_j0,
    double rec_j1,
    double tree_impu0,
    double tree_sign_impu0,
    double pen,
    double sv_reg_min,
    double risk,
    double surface,
    double volume,
    double tree_impu,
    double tree_sign_impu,
):
    """Scan one feature; return the best improving split found, if any.

    Returns
    -------
    (found, argmin, thre, risk, surface, volume, tree_impu, tree_sign_impu,
     err, neg_sign_impu)

    ``err`` is 1 for a negative surface and 2 for a negative risk; the caller
    raises, so that the kernel stays nogil-friendly and no debugger hook is
    reachable from library code. ``neg_sign_impu`` mirrors the warning the
    Python path prints.
    """
    cdef Py_ssize_t n = feat_sorted.shape[0]
    cdef Py_ssize_t n_ck = checkpoints.shape[0]
    cdef Py_ssize_t sa, loc = 0
    cdef int found = 0, argmin = 0, best_argmin = 0, err = 0, neg_sign = 0
    cdef int k
    cdef double wleft = 0.0, wyleft = 0.0
    cdef double thre_new, best_thre = 0.0
    cdef double node_impu_new, tree_impu_new, svr, shift
    cdef double impu_left, impu_right, left_1, left_0, right_1, right_0
    cdef int maj_left, maj_right
    cdef double sgn[4]
    cdef double tsi[4]
    cdef double srf[4]
    cdef double vol[4]
    cdef double rsk[4]
    cdef double smin, tmin

    with nogil:
        for sa in range(n - 1):
            wyleft = wyleft + sw_sorted[sa] * weight * lab_sorted[sa]
            wleft = wleft + sw_sorted[sa] * (1 + (weight - 1) * lab_sorted[sa])
            # Sample-count guards mirror the weight guards: the left side
            # grows with sa so it continues, the right side shrinks so it
            # breaks. Both are no-ops at the default min_samples_leaf=1.
            if sa + 1 < min_samples_leaf:
                continue
            if n - sa - 1 < min_samples_leaf:
                break
            if wleft < min_leaf_weight or feat_sorted[sa] - rec_j0 < tol:
                continue
            elif node_wn - wleft < min_leaf_weight or rec_j1 - feat_sorted[sa + 1] < tol:
                break
            # Candidate-set restriction: 'exact' passes an all-ones mask and
            # 'histogram' marks only bin boundaries. The prefix sums above
            # still run over every sample, and
            # loc catches up on the next evaluated candidate, so skipping here
            # changes only which thresholds are considered.
            if eval_mask[sa] == 0:
                continue
            if feat_sorted[sa + 1] != feat_sorted[sa]:
                thre_new = (feat_sorted[sa + 1] + feat_sorted[sa]) / 2

                node_impu_new = (
                    1
                    - ((wyleft / wleft) ** 2 + ((wleft - wyleft) / wleft) ** 2) * wleft / node_wn
                    - (((node_wy - wyleft) / (node_wn - wleft)) ** 2
                       + ((node_wn - wleft - node_wy + wyleft) / (node_wn - wleft)) ** 2)
                    * (node_wn - wleft) / node_wn
                )

                while loc < n_ck - 1 and checkpoints[loc + 1] <= thre_new:
                    loc = loc + 1
                tree_impu_new = node_impu_new * node_wn / wn_all + tree_impu0

                # --- signed impurity for all four child-label assignments ---
                impu_left = 1 - (wyleft / wleft) ** 2 - ((wleft - wyleft) / wleft) ** 2
                impu_right = (
                    1
                    - ((node_wy - wyleft) / (node_wn - wleft)) ** 2
                    - ((node_wn - wleft - node_wy + wyleft) / (node_wn - wleft)) ** 2
                )
                maj_left = 1 if wyleft / wleft >= 0.5 else 0
                maj_right = 1 if (node_wy - wyleft) / (node_wn - wleft) >= 0.5 else 0
                left_1 = impu_left if maj_left == 1 else 1 - impu_left
                left_0 = impu_left if maj_left == 0 else 1 - impu_left
                right_1 = impu_right if maj_right == 1 else 1 - impu_right
                right_0 = impu_right if maj_right == 0 else 1 - impu_right
                sgn[0] = left_1 * wleft / node_wn + right_1 * (node_wn - wleft) / node_wn
                sgn[1] = left_0 * wleft / node_wn + right_0 * (node_wn - wleft) / node_wn
                sgn[2] = left_0 * wleft / node_wn + right_1 * (node_wn - wleft) / node_wn
                sgn[3] = left_1 * wleft / node_wn + right_0 * (node_wn - wleft) / node_wn

                shift = intercept10[loc] + slope10[loc] * (thre_new - checkpoints[loc])

                # both children labelled 1
                srf[0] = surface0 + s_1 - s_origin
                vol[0] = rec_volume + volume0
                # both children labelled 0
                srf[1] = surface0 + s_0 - s_origin
                vol[1] = volume0
                # left 0, right 1
                srf[2] = surface0 + s_0 + s_1 + 2 * S_face_j - shift - s_origin
                vol[2] = volume0 + S_face_j * (rec_j1 - thre_new)
                # left 1, right 0
                srf[3] = surface0 + shift - s_origin
                vol[3] = volume0 + S_face_j * (thre_new - rec_j0)

                for k in range(4):
                    tsi[k] = tree_sign_impu0 + node_wn / wn_all * sgn[k]
                    if vol[k] <= 0 or srf[k] <= 0:
                        svr = sv_reg_min
                    else:
                        svr = _svr(srf[k], vol[k])
                    rsk[k] = tsi[k] + pen * svr

                argmin = 0
                for k in range(1, 4):
                    if rsk[k] < rsk[argmin]:
                        argmin = k

                smin = srf[0]
                tmin = tsi[0]
                for k in range(1, 4):
                    if srf[k] < smin:
                        smin = srf[k]
                    if tsi[k] < tmin:
                        tmin = tsi[k]
                if smin < -tol:
                    err = 1
                    break
                if tmin < -tol:
                    neg_sign = 1

                if rsk[argmin] < risk:
                    best_thre = thre_new
                    best_argmin = argmin
                    surface = srf[argmin]
                    volume = vol[argmin]
                    tree_impu = tree_impu_new
                    tree_sign_impu = tsi[argmin]
                    risk = rsk[argmin]
                    found = 1
                    if risk < -tol:
                        err = 2
                        break

    return (found, best_argmin, best_thre, risk, surface, volume,
            tree_impu, tree_sign_impu, err, neg_sign)

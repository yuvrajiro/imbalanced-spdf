import collections
import math
import warnings

import numpy as np

try:                        ## optional compiled kernel; see setup.py
    from ._scan import scan_feature as _scan_feature
except ImportError:         # pragma: no cover - exercised only in pure-Python installs
    _scan_feature = None

HAVE_CYTHON_KERNEL = _scan_feature is not None
_CHILD_LABELS = [[1,1], [0,0], [0,1], [1,0]]

## Everything the split scan needs that does not change between nodes.
_GrowthCfg = collections.namedtuple(
    '_GrowthCfg',
    'd weight min_leaf_weight min_samples_leaf tol wn_all pen sv_reg_min '
    'use_kernel n_sub_features rng split_search max_bins '
    'candidate_log')

_ONES_CACHE = np.ones(0, dtype=np.uint8)


def _all_ones(n):
    ''' Reusable all-ones mask for split_search='exact'.

    Allocating one per (node, feature) would undo part of what the kernel
    bought, so the buffer is grown once and sliced. The slice of a contiguous
    array stays contiguous, which the memoryview requires.
    '''
    global _ONES_CACHE
    if _ONES_CACHE.shape[0] < n:
        _ONES_CACHE = np.ones(max(n, 2 * _ONES_CACHE.shape[0]), dtype=np.uint8)
    return _ONES_CACHE[:n]


def _candidate_mask(feat_sorted, split_search, max_bins, rng):
    ''' Which scan positions are allowed to become split candidates.

    'exact'      every position, i.e. every midpoint between distinct values
    'histogram'  only positions where the bin index changes, capping the
                 candidate count at roughly max_bins per feature regardless
                 of n. This restricts *which* thresholds are tried; the risk
                 at each one is still evaluated exactly.
    '''
    n = feat_sorted.shape[0]
    if split_search == 'exact':
        return _all_ones(n)

    lo = feat_sorted[0]
    hi = feat_sorted[-1]
    mask = np.zeros(n, dtype=np.uint8)
    if hi <= lo:            ## constant within this node; no split is possible
        return mask

    bins = ((feat_sorted - lo) / (hi - lo) * max_bins).astype(np.int64)
    np.clip(bins, 0, max_bins - 1, out=bins)
    mask[np.flatnonzero(bins[1:] != bins[:-1])] = 1
    return mask

class node():
    def __init__(self):
        pass

class tree(node):
    def __init__(self):
        super().__init__()
        self.leaf = True
        self.class_label = None
        ## Unlike CART, this tree never labels a leaf by frequency. Every
        ## non-root leaf takes its class_label from _CHILD_LABELS[argmin],
        ## i.e. from the global risk minimisation over the four child-label
        ## assignments, so a leaf can be labelled 0 while most of the samples
        ## in it are 1 whenever that reduces the shape penalty. (The single
        ## exception is the root, which is seeded with a majority label and
        ## only keeps it if it never splits.)
        ##
        ## The attributes below record what a frequency rule *would* have
        ## said, so predict() can offer it without changing the default.
        ## Both readings are kept because they disagree under `weight`:
        ##   majority_label  - weighted, wy/wn >= 0.5, consistent with the
        ##                     `weight` hyperparameter and with the algorithm's
        ##                     internal notion of a majority (Compute_SignImpu)
        ##   frequency_label - raw unweighted sample counts, ignoring `weight`
        self.majority_label = None
        self.frequency_label = None
        self.leaf_proportion = None
        self.n_node_samples = None
        self.n_ones = None
        self.standardize_para = None

    def _record_empirical_label(self):
        self.leaf_proportion = self.wy / self.wn
        self.majority_label = int(self.leaf_proportion >= 0.5)
        self.n_node_samples = len(self.Y)
        self.n_ones = int(np.sum(self.Y))
        self.frequency_label = int(2 * self.n_ones >= self.n_node_samples)

    @staticmethod
    def Overlap_Rec(rec1, rec2):
        upmat = rec1.copy()
        upmat[:,0] = rec2[:,1]
        lowmat = rec1.copy()
        lowmat[:,1] = rec2[:,0]
        rec = rec1.copy()
        rec[:,0] = np.amax(lowmat, axis=1)
        rec[:,1] = np.amin(upmat, axis=1)
        return rec

    def surface_funs(self, rec, label, reclst0, labellst0, epsilon=10**(-12)):
        ''' Returns all the necessary parameters to compute the change of surface of the whole
        tree once a new partition at rec is made. Currently only working for d>=3.
        This function concerns all surfaces bordering and inside rec.
        '''
        ## Processing all overlapping cells
        d = np.shape(rec)[0]
        V = np.prod(rec[:,1] - rec[:,0])
        S_faces = np.zeros(d)
        overlap = np.zeros((d, 2))   ## the overlapping surface between rec and other rectangles that are labeled 1, at two faces of feature j
        sub_overlap = [None]*d      ## sub_overlap is a list, with each element as [start, end, sub overlapping surface]
        for j in range(d):
            sub_overlap[j] = []
            S_faces[j] = V / (rec[j,1] - rec[j,0])
        S = np.sum(S_faces) * 2
        ans = [None]*(d+1)
        ## If reclst is empty:
        if len(labellst0) == 0:
            for j in range(d):
                intercepts10 = [2*S_faces[j]]
                slopes10 = [(S - S_faces[j]*2) / (rec[j,1] - rec[j,0])]
                ans[j] = ([rec[j,0]], slopes10, intercepts10, S_faces[j])
            ans[d] = (0, S)
            return ans

        for i in range(len(labellst0)):
            if labellst0[i] == 0:
                continue
            recnow = reclst0[i]
            contact_feat = -1
            for j in range(d):
                if rec[j,0] == recnow[j,1]:
                    contact_feat = j
                    contact_direct = 0
                    break
                elif rec[j,1] == recnow[j,0]:
                    contact_feat = j
                    contact_direct = 1
                    break
            if contact_feat == -1:
                continue
            overlap_rec = self.Overlap_Rec(rec, recnow)
            overlap_rec_del = np.delete(overlap_rec, contact_feat, axis=0)
            if np.min(overlap_rec_del[:,1]-overlap_rec_del[:,0]) <= 0:
                continue
            overlap_V = np.prod(overlap_rec_del[:,1] - overlap_rec_del[:,0])
            overlap[contact_feat, contact_direct] += overlap_V
            feats = np.delete(np.arange(d), contact_feat)
            for j in feats:
                sub_overlap[j].append([overlap_rec[j,0], overlap_rec[j,1], overlap_V/(overlap_rec[j,1]-overlap_rec[j,0])])

        ## Compute piecewise linear functions with overlapping information
        s_0 = np.sum(overlap)
        s_1 = S - s_0
        ans[d] = (s_0, s_1)
        for j in range(d):
            sub_overlap_j = sub_overlap[j]
            if len(sub_overlap_j) == 0:
                intercepts10 = [s_0 - overlap[j,0] + S_faces[j] - overlap[j,0] + S_faces[j]]
                slopes10 = [(S - S_faces[j]*2) / (rec[j,1] - rec[j,0])]
                ans[j] = ([rec[j,0]], slopes10, intercepts10, S_faces[j])
                continue
            slopes_changes = np.zeros((2*len(sub_overlap_j),2))  ## both slopes_changes and slopes depicts slopes overlapping with elements of reclst with label 1
            sidelen_j = rec[j,1] - rec[j,0]
            for i in range(len(sub_overlap_j)):
                slopes_changes[i+i,:] = [sub_overlap_j[i][0], sub_overlap_j[i][2]]
                slopes_changes[i+i+1,:] = [sub_overlap_j[i][1], -sub_overlap_j[i][2]]
            slopes_changes = slopes_changes[np.argsort(slopes_changes[:,0]),:]
            checkpoints = []
            slopes = []
            value = rec[j,0]
            slope_all = (S - S_faces[j]*2) / sidelen_j
            sl = 0
            for k in range(len(slopes_changes)):
                if np.abs(slopes_changes[k,0]-value) < epsilon:
                    sl += slopes_changes[k,1]
                else:
                    checkpoints.append(value)
                    value = slopes_changes[k,0]
                    slopes.append(sl)
                    sl += slopes_changes[k,1]
                    if np.abs(slopes_changes[k,0]-rec[j,1]) < epsilon:
                        break
            try:
                if len(checkpoints) == 0:
                    intercepts10 = [s_0 - overlap[j,0] + S_faces[j] - overlap[j,0] + S_faces[j]]
                    slopes10 = [(S - S_faces[j]*2) / (rec[j,1] - rec[j,0])]
                    ans[j] = ([rec[j,0]], slopes10, intercepts10, S_faces[j])
                    continue
                if np.abs(checkpoints[-1]-value) >= epsilon:
                    checkpoints.append(value)
                    slopes.append(sl)
            except IndexError as exc:
                ## checkpoints ended up empty or shorter than the slope list.
                ## This used to swallow the error and open a debugger, which
                ## in a library means hanging any caller without a terminal.
                raise RuntimeError(
                    'surface_funs: inconsistent checkpoints for feature %d '
                    '(checkpoints=%r)' % (j, checkpoints)) from exc
            slopes10 = slope_all - 2*np.array(slopes)
            intercepts10 = np.zeros(len(checkpoints))
            intercepts10[0] = s_0 - overlap[j,0] + S_faces[j] - overlap[j,0] + S_faces[j]
            for k in range(1,len(checkpoints)):
                if checkpoints[k] < checkpoints[k-1]:
                    print('Error: invalid checkpoints: '+str(checkpoints))
                intercepts10[k] = intercepts10[k-1] + slopes10[k-1]*(checkpoints[k]-checkpoints[k-1])
            ans[j] = (checkpoints, slopes10, intercepts10, S_faces[j])
        return ans

    def fit_sv(self, X, Y, pen, c0=1, weight=1, border=None, standardize=False,
               criterion='gini', min_split_weight=None, min_leaf_weight=None, tol=10**(-10), maximal_leaves=None,
               use_cython=None, sample_weight=None, on_constant='error',
               growth_policy='breadth-first', max_depth=None, min_samples_split=2,
               min_samples_leaf=1, max_features=None, random_state=None,
               split_search='exact', max_bins=64,
               split_log=None, candidate_log=None):
        ''' Grow a shape-penalized tree.

        split_search : {'exact', 'histogram'}, default 'exact'
            Which thresholds are considered. All three evaluate the risk at a
            candidate exactly; they differ only in how many candidates there
            are.

            'exact' tries every midpoint between distinct values, and is the
            historical behaviour. 'histogram' tries only bin boundaries,
            capping the count at about max_bins per feature regardless of n.

        max_bins : int, default 64
            Bin count for split_search='histogram'.


        growth_policy : {'breadth-first', 'depth-first'}, default 'breadth-first'
            Order in which frontier nodes are expanded. Only matters once a
            budget binds (maximal_leaves or max_depth): with no budget every
            policy eventually expands every node and the tree is the same.
            'breadth-first' reproduces the historical behaviour.

        max_depth : int or None, default None
            Maximum depth. None means unlimited (the leaf budget still binds).

        min_samples_split : int, default 2
            A node with fewer samples than this is not expanded.

        min_samples_leaf : int, default 1
            A split is only considered if it leaves at least this many samples
            on each side. Counted in samples, unlike min_leaf_weight which is
            in weight units; both apply.

        max_features : int, float, 'sqrt', 'log2' or None, default None
            Number of features considered at each split. None means all, which
            reproduces the historical behaviour. Drawn without replacement per
            node using random_state.

        random_state : int, Generator or None, default None
            Only consulted when max_features restricts the feature set.

        sample_weight : array of shape (n_samples,) or None, default None
            Per-sample weights, multiplied into the class weight ``weight`` so
            a sample contributes ``sample_weight[i] * (1 + (weight-1)*y[i])``.
            None means uniform, which reproduces the historical arithmetic
            exactly. Required by sklearn's AdaBoostClassifier, which reweights
            rather than resamples.

        on_constant : {'error', 'unit'}, default 'error'
            Passed to data_standardize; see there.

        use_cython : bool or None, default None
            None uses the compiled kernel when it is available, otherwise the
            pure-Python scan. Pass False to force the Python path. The kernel
            is a faithful port, so both must produce identical trees; the test
            suite asserts that on random problems.
        '''
        if split_search not in ('exact', 'histogram'):
            raise ValueError("split_search must be 'exact' or 'histogram', "
                             "got %r" % (split_search,))
        if split_search == 'histogram' and (not isinstance(max_bins, (int, np.integer)) or max_bins < 2):
            raise ValueError("max_bins must be an integer >= 2, got %r" % (max_bins,))
        if growth_policy not in ('breadth-first', 'depth-first', 'best-first'):
            raise ValueError("growth_policy must be 'breadth-first', 'depth-first' "
                             "or 'best-first', got %r" % (growth_policy,))
        use_kernel = HAVE_CYTHON_KERNEL if use_cython is None else bool(use_cython)
        if candidate_log is not None:
            ## the compiled kernel returns only the winning split, so the
            ## per-candidate objective is only observable on the Python path
            use_kernel = False
        if use_kernel and not HAVE_CYTHON_KERNEL:
            raise ImportError("imbalanced_spdf._scan is not built; "
                              "run `python setup.py build_ext --inplace` or use use_cython=False")
        X = np.array(X)
        Y = np.array(Y)
        n, d = np.shape(X)           ## n: number of samples; d: number of features
        self.d = d
        if border == None:
            border = np.zeros((d,2))
            border[:,1] = 1
        if sample_weight is None:
            sw = np.ones(len(Y), dtype=np.float64)
        else:
            sw = np.ascontiguousarray(sample_weight, dtype=np.float64)
            if sw.shape != (len(Y),):
                raise ValueError("sample_weight must have shape (n_samples,)")
            if np.any(sw < 0):
                raise ValueError("sample_weight must be non-negative")
            total = sw.sum()
            if total <= 0:
                raise ValueError("sample_weight must not sum to zero")
            ## Rescale to mean 1. min_leaf_weight and min_split_weight are
            ## absolute thresholds that assume unit weights, so weights on a
            ## different scale silently disable every split: AdaBoost hands us
            ## weights summing to 1, which made wleft < min_leaf_weight always
            ## true and collapsed the tree to a single leaf. The risk itself is
            ## invariant to a uniform rescaling -- it is built from ratios and
            ## weighted averages -- so this only fixes the guards.
            sw = sw * (len(Y) / total)
        if not standardize:
            X = self.data_standardize(X, on_constant=on_constant)
        if min_split_weight == None:
            min_split_weight = weight+1
        if min_leaf_weight == None:
            min_leaf_weight = 1
        if maximal_leaves == None:
            maximal_leaves = np.floor(np.sqrt(n))
        rng = random_state if hasattr(random_state, 'choice') else np.random.RandomState(random_state)
        n_sub_features = self._resolve_max_features(max_features, d)
        ## Per-sample total weight and class-1 weight. With uniform
        ## sample_weight these reduce exactly to the historical
        ## len(Y) + (weight-1)*sum(Y) and weight*sum(Y).
        wn_all = np.sum(sw * (1 + (weight-1)*Y))
        self.wn = wn_all
        self.wy = np.sum(sw * weight * Y)
        self.impu = self.Compute_Impu(self.wy, self.wn)
        self.class_label = 1
        self.sign_impu = self.Compute_SignImpu(self.wy, self.wn, self.class_label)
        tree_impu = self.impu
        tree_sign_impu = self.sign_impu

        volume = np.prod(border[:,1] - border[:,0])
        surface = 0
        for j in range(d):
            surface += 2 * volume / (border[j,1]-border[j,0])
        sv_reg_min = self.sv_regular(surface, volume, d)
        risk = tree_impu + pen * sv_reg_min
        self.class_label = int(self.wy/self.wn>=0.5)
        self.rec = border
        self.X = X
        self.Y = Y
        self.SW = sw
        self._record_empirical_label()   ## needs self.Y, so it follows the assignment
        node_que = collections.deque([self])   ## node_que is the queue that stores the nodes to operate, right side in and left side out
        rec_que = collections.deque([border])
        label_que = collections.deque([1])
        depth_que = collections.deque([0])
        reclst_leg = []
        labellst_leg = []
        feats_usage = np.zeros(d, dtype=bool)
        n_operate_nodes = 1
        ## The frontier order is the only thing separating the growth
        ## policies. reclst below is the set of *other* live rectangles, which
        ## is order-independent, so changing the pop end cannot affect the
        ## surface computation.
        take_from_back = (growth_policy == 'depth-first')
        _cfg = _GrowthCfg(d, weight, min_leaf_weight, min_samples_leaf, tol, wn_all,
                          pen, sv_reg_min, use_kernel, n_sub_features, rng,
                          split_search, max_bins, candidate_log)

        while len(node_que) > 0 and n_operate_nodes < maximal_leaves:    ## Note surface, volume, tree_impu are attributes of a certain subtree (which contains root) rather than a node
            n_operate_nodes += 1

            if growth_policy == 'best-first':
                ## Dry-run every frontier node against the *current* global
                ## state and commit only the best. Evaluating at insertion time
                ## and caching, the way sklearn's BestFirstTreeBuilder does,
                ## would be wrong here: the risk is global, so a candidate goes
                ## stale as soon as any other node is committed.
                pick = None
                for i in range(len(node_que)):
                    cand_node = node_que[i]
                    if ((max_depth is not None and depth_que[i] >= max_depth)
                            or len(cand_node.Y) < min_samples_split):
                        continue
                    others_rec = [rec_que[k] for k in range(len(rec_que)) if k != i]
                    others_rec.extend(reclst_leg)
                    others_lab = [label_que[k] for k in range(len(label_que)) if k != i]
                    others_lab.extend(labellst_leg)
                    cand = self._scan_node(
                        cand_node, rec_que[i], label_que[i], others_rec, others_lab,
                        (risk, surface, volume, tree_impu, tree_sign_impu), _cfg, feats_usage)
                    if cand[0] >= 0 and (pick is None or cand[3][0] < pick[1][3][0]):
                        pick = (i, cand)
                if pick is None:
                    break    ## nothing on the frontier improves; the rest stay leaves
                i, (featureid, thre, child_labels, _new_state) = pick
                _risk_before, _impu_before = risk, tree_sign_impu
                _surf_before, _vol_before = surface, volume
                node, rec, label, depth = node_que[i], rec_que[i], label_que[i], depth_que[i]
                del node_que[i], rec_que[i], label_que[i], depth_que[i]
                risk, surface, volume, tree_impu, tree_sign_impu = _new_state
            else:
                if take_from_back:
                    node = node_que.pop()
                    rec = rec_que.pop()
                    label = label_que.pop()
                    depth = depth_que.pop()
                else:
                    node = node_que.popleft()
                    rec = rec_que.popleft()
                    label = label_que.popleft()
                    depth = depth_que.popleft()
                reclst = list(rec_que)
                reclst.extend(reclst_leg)
                labellst = list(label_que)
                labellst.extend(labellst_leg)

                ## Depth and node-size stopping rules. A node that is not allowed
                ## to split still has to be registered as a label-1 leaf, exactly
                ## as the no-better-partition branch does at the end of the loop.
                if ((max_depth is not None and depth >= max_depth)
                        or len(node.Y) < min_samples_split):
                    if node.class_label == 1:
                        reclst_leg.append(rec)
                        labellst_leg.append(1)
                    continue
                _risk_before, _impu_before = risk, tree_sign_impu
                _surf_before, _vol_before = surface, volume
                featureid, thre, child_labels, _new_state = self._scan_node(
                    node, rec, label, reclst, labellst,
                    (risk, surface, volume, tree_impu, tree_sign_impu), _cfg, feats_usage)
                ## _new_state is `state` unchanged when nothing improved, so this
                ## unconditional assignment is equivalent to committing on success.
                risk, surface, volume, tree_impu, tree_sign_impu = _new_state

            if featureid >= 0:                     ## i.e., a better partition is found
                if split_log is not None:
                    ## One record per *committed* split, in commit order. This is
                    ## what makes budget allocation observable: which leaf each
                    ## growth policy chose to spend its next split on, and what
                    ## that split bought in risk, impurity and geometry.
                    split_log.append(dict(
                        order=len(split_log), depth=int(depth),
                        feature=int(featureid), threshold=float(thre),
                        risk_before=float(_risk_before), risk_after=float(risk),
                        delta_risk=float(_risk_before - risk),
                        impurity_before=float(_impu_before),
                        impurity_after=float(tree_sign_impu),
                        delta_impurity=float(_impu_before - tree_sign_impu),
                        sv_before=float(_surf_before / _vol_before)
                                  if _vol_before > 0 else float('nan'),
                        sv_after=float(surface / volume) if volume > 0 else float('nan'),
                        node_volume=float(np.prod(rec[:,1] - rec[:,0])),
                        n_node_samples=int(len(node.Y)),
                        n_minority=int(np.sum(node.Y)),
                        minority_fraction=float(np.mean(node.Y)) if len(node.Y) else 0.0,
                        node_label=int(node.class_label),
                        frontier_size=int(len(node_que) + 1),
                    ))
                node.leaf = False
                feats_usage[featureid] = True
                node.split = [featureid, thre]
                node.left = tree()
                node.left.standardize_para = node.standardize_para
                leftind = np.flatnonzero(node.X[:,featureid]<=thre)
                node.left.X = node.X[leftind,]
                node.left.Y = node.Y[leftind]
                node.left.SW = node.SW[leftind]
                node.left.wn = np.sum(node.left.SW * (1 + (weight-1)*node.left.Y))
                node.left.wy = np.sum(node.left.SW * weight * node.left.Y)
                node.left.impu = self.Compute_Impu(node.left.wy, node.left.wn)
                node.left.class_label = child_labels[0]
                node.left._record_empirical_label()
                node.left.sign_impu = self.Compute_SignImpu(node.left.wy, node.left.wn, node.left.class_label)
                node.left.rec = rec.copy()
                node.left.rec[featureid,1] = thre
                if node.left.wy == 0 or node.left.wy == node.left.wn or node.left.wn < min_split_weight:
                    node.left.leaf = True
                    if node.left.class_label == 1:
                        reclst_leg.append(node.left.rec)
                        labellst_leg.append(1)
                else:
                    node_que.append(node.left)
                    rec_que.append(node.left.rec)
                    label_que.append(node.left.class_label)
                    depth_que.append(depth + 1)
                node.right = tree()
                node.right.standardize_para = node.standardize_para
                rightind = np.flatnonzero(node.X[:,featureid]>thre)
                node.right.X = node.X[rightind,]
                node.right.Y = node.Y[rightind]
                node.right.SW = node.SW[rightind]
                node.right.wn = np.sum(node.right.SW * (1 + (weight-1)*node.right.Y))
                node.right.wy = np.sum(node.right.SW * weight * node.right.Y)
                node.right.impu = self.Compute_Impu(node.right.wy, node.right.wn)
                node.right.class_label = child_labels[1]
                node.right._record_empirical_label()
                node.right.sign_impu = self.Compute_SignImpu(node.right.wy, node.right.wn, node.right.class_label)
                node.right.rec = rec.copy()
                node.right.rec[featureid,0] = thre
                node.right.rec[featureid,0] = thre
                if node.right.wy == 0 or node.right.wy == node.right.wn or node.right.wn < min_split_weight:
                    node.right.leaf = True
                    if node.right.class_label == 1:
                        reclst_leg.append(node.right.rec)
                        labellst_leg.append(1)
                else:
                    node_que.append(node.right)
                    rec_que.append(node.right.rec)
                    label_que.append(node.right.class_label)
                    depth_que.append(depth + 1)
            else:
                if node.class_label == 1:
                    reclst_leg.append(node.rec)
                    labellst_leg.append(1)

        self.feats_usage = feats_usage
        ## The tree's own surface-to-volume geometry, kept for analysis: these
        ## are the global S(T) and V(T) of the class-1 region that the risk was
        ## minimising, not a per-node quantity.
        self.surface_ = float(surface)
        self.volume_ = float(volume)
        self.sv_ratio_ = float(surface / volume) if volume > 0 else float('nan')
        self._release_training_data()
        return


    def _scan_node(self, node, rec, label, reclst, labellst, state, cfg, feats_usage):
        ''' Find the best improving split for one node without committing it.

        The growth loop used to scan and commit in one pass, which is fine for
        breadth- and depth-first because those pick the next node before
        looking at it. Best-first cannot: it has to compare candidates across
        the whole frontier first, and because the risk here is *global* a
        candidate computed earlier goes stale as other nodes are committed.
        Separating the two lets the driver dry-run every frontier node against
        the current state and only then commit the winner.

        state : (risk, surface, volume, tree_impu, tree_sign_impu)
            The global running quantities. Returned updated on success and
            unchanged otherwise, so the caller decides whether to adopt them.

        Returns (featureid, thre, child_labels, new_state); featureid is -1
        when nothing beats the incumbent risk.
        '''
        risk, surface, volume, tree_impu, tree_sign_impu = state
        (d, weight, min_leaf_weight, min_samples_leaf, tol, wn_all, pen,
         sv_reg_min, use_kernel, n_sub_features, rng, split_search,
         max_bins, candidate_log) = cfg
        thre = None
        child_labels = None
        ans = self.surface_funs(rec, label, reclst, labellst)    ## ans contains information about changes of surface after partitions
        s_0, s_1 = ans[d]
        if label == 1:
            s_origin = s_1
        else:
            s_origin = s_0
        rec_volume = np.prod(rec[:,1] - rec[:,0])   ## constant for this node; reused in the split loop below
        volume0 = volume - label * rec_volume  ## The quantities subtitled by 0 remain unchanged through the next for loop
        # print(volume0, rec)
        if volume0 < -tol:          ## a bug-checking procedure
            raise RuntimeError('Negative volume0: %r (rec=%r)' % (volume0, rec))
        surface0 = surface
        tree_impu0 = tree_impu - node.impu * node.wn
        tree_sign_impu0 = tree_sign_impu - node.sign_impu * node.wn/wn_all

        featureid = -1         ## featureid=-1 means no better partition is found
        ## Already-used features are tried first: they tend to be the
        ## informative ones, so a better incumbent risk is found earlier
        ## and more candidates fail the improvement test cheaply.
        feats_reorder = np.append(np.flatnonzero(feats_usage), np.flatnonzero(1-feats_usage))
        if n_sub_features is not None and n_sub_features < d:
            feats_reorder = feats_reorder[
                np.sort(rng.choice(d, size=n_sub_features, replace=False))]
        node_impu_selected = node.impu
        S_faces = np.zeros(d)
        for j in feats_reorder:
            checkpoints, slope10, intercept10, S_faces[j] = ans[j]
            loc = 0          ## loc is the largest index of checkpoints that are no greater than thre
            wleft = 0
            wyleft = 0
            ## A stable argsort replaces the structured-array sort: it avoids
            ## per-element record access in the inner loop, and np.core.records
            ## no longer exists in NumPy 2.
            order = np.argsort(node.X[:,j], kind='mergesort')
            feat_sorted = node.X[:,j][order]
            lab_sorted = node.Y[order]
            sw_sorted = node.SW[order]
            rec_j0 = rec[j,0]
            rec_j1 = rec[j,1]
            eval_mask = _candidate_mask(feat_sorted, split_search, max_bins, rng)
            if use_kernel:
                found, argmin_k, thre_k, risk_k, surf_k, vol_k, ti_k, tsi_k, err, neg_sign = _scan_feature(
                    np.ascontiguousarray(feat_sorted, dtype=np.float64),
                    np.ascontiguousarray(lab_sorted, dtype=np.float64),
                    np.ascontiguousarray(sw_sorted, dtype=np.float64),
                    eval_mask,
                    weight, min_leaf_weight, min_samples_leaf, tol,
                    node.wn, node.wy, wn_all,
                    np.ascontiguousarray(checkpoints, dtype=np.float64),
                    np.ascontiguousarray(slope10, dtype=np.float64),
                    np.ascontiguousarray(intercept10, dtype=np.float64),
                    S_faces[j], surface0, volume0, rec_volume,
                    s_0, s_1, s_origin, rec_j0, rec_j1,
                    tree_impu0, tree_sign_impu0, pen, sv_reg_min,
                    risk, surface, volume, tree_impu, tree_sign_impu)
                if err == 1:
                    raise Exception('Negative surface:  pen:'+str(pen))
                if err == 2:
                    raise Exception('Negative risk: '+str(risk_k)+'  pen:'+str(pen))
                if neg_sign:
                    print('Negative tree signed impurity')
                if found:
                    thre = thre_k
                    featureid = j
                    child_labels = _CHILD_LABELS[argmin_k]
                    surface = surf_k
                    volume = vol_k
                    tree_impu = ti_k
                    tree_sign_impu = tsi_k
                    risk = risk_k
                continue
            n_node_scan = len(node.Y)
            for sa in range(n_node_scan-1):    ## sa is short for sample
                wyleft = wyleft + sw_sorted[sa]*weight*lab_sorted[sa]
                wleft = wleft + sw_sorted[sa]*(1 + (weight-1)*lab_sorted[sa])
                ## Sample-count guards mirror the weight guards above: the
                ## left side grows with sa so it 'continue's, the right
                ## side shrinks so it 'break's. Both are no-ops at the
                ## default min_samples_leaf=1.
                if sa + 1 < min_samples_leaf:
                    continue
                if n_node_scan - sa - 1 < min_samples_leaf:
                    break
                if wleft < min_leaf_weight or feat_sorted[sa]-rec_j0 < tol:
                    continue
                elif node.wn - wleft < min_leaf_weight or rec_j1-feat_sorted[sa+1]< tol:
                    break
                if eval_mask[sa] == 0:     ## see _candidate_mask
                    continue
                if (feat_sorted[sa+1] != feat_sorted[sa]):
                    thre_new = (feat_sorted[sa+1]+feat_sorted[sa]) / 2
                    node_impu_new = self.Compute_NodeImpu(wyleft, wleft, node.wy, node.wn)
                    while loc < len(checkpoints)-1 and checkpoints[loc+1] <= thre_new:
                        loc += 1
                    tree_impu_new = node_impu_new * node.wn / wn_all + tree_impu0


                    tree_sign_impu_new_lst = [tree_sign_impu0]*4
                    surface_new_lst = [0,0,0,0]
                    volume_new_lst = [0,0,0,0]
                    risk_new_lst = [0,0,0,0]
                    child_labels_lst = [[1,1], [0,0], [0,1], [1,0]]
                    sign_impu = self._sign_node_impu_all(wyleft, wleft, node.wy, node.wn)

                    '''If both child nodes are labeled 1'''
                    surface_new_lst[0] = surface0 + s_1 - s_origin
                    volume_new_lst[0] = rec_volume + volume0
                    tree_sign_impu_new_lst[0] = tree_sign_impu_new_lst[0] + node.wn / wn_all * sign_impu[0]
                    if volume_new_lst[0] <= 0 or surface_new_lst[0] <= 0:
                        svr = sv_reg_min
                    else:
                        svr = self.sv_regular(surface_new_lst[0], volume_new_lst[0], d)
                    risk_new_lst[0] = tree_sign_impu_new_lst[0] + pen*svr

                    '''If both child nodes are labeled 0'''
                    surface_new_lst[1] = surface0 + s_0 - s_origin
                    volume_new_lst[1] = volume0
                    tree_sign_impu_new_lst[1] = tree_sign_impu_new_lst[1] + node.wn / wn_all * sign_impu[1]
                    if volume_new_lst[1] <= 0 or surface_new_lst[1] <= 0:
                        svr = sv_reg_min
                    else:
                        svr = self.sv_regular(surface_new_lst[1], volume_new_lst[1], d)
                    risk_new_lst[1] = tree_sign_impu_new_lst[1] + pen*svr

                    '''If left child is labeled 0 and right child is labeled 1'''
                    surface_new_lst[2] = surface0 + s_0 + s_1 + 2*S_faces[j] - (intercept10[loc] + slope10[loc]*(thre_new-checkpoints[loc])) - s_origin
                    ## prod of all side lengths except j is exactly S_faces[j],
                    ## already returned by surface_funs above.
                    volume_new_lst[2] = volume0 + S_faces[j] * (rec[j,1]-thre_new)
                    tree_sign_impu_new_lst[2] = tree_sign_impu_new_lst[2] + node.wn / wn_all * sign_impu[2]
                    if volume_new_lst[2] <= 0 or surface_new_lst[2] <= 0:
                        svr = sv_reg_min
                    else:
                        svr = self.sv_regular(surface_new_lst[2], volume_new_lst[2], d)
                    risk_new_lst[2] = tree_sign_impu_new_lst[2] + pen*svr

                    '''If left child is labeled 1 and right child is labeled 0'''
                    surface_new_lst[3] = surface0 + intercept10[loc] + slope10[loc]*(thre_new-checkpoints[loc]) - s_origin
                    volume_new_lst[3] = volume0 + S_faces[j] * (thre_new-rec[j,0])
                    tree_sign_impu_new_lst[3] = tree_sign_impu_new_lst[3] + node.wn / wn_all * sign_impu[3]
                    if volume_new_lst[3] <= 0 or surface_new_lst[3] <= 0:
                        svr = sv_reg_min
                    else:
                        svr = self.sv_regular(surface_new_lst[3], volume_new_lst[3], d)
                    risk_new_lst[3] = tree_sign_impu_new_lst[3] + pen*svr

                    ## builtins on a 4-element list; np.argmin/np.min here cost
                    ## more in dispatch than the comparison itself. Both return
                    ## the first minimum, so behaviour is unchanged.
                    argmin = min(range(4), key=risk_new_lst.__getitem__)
                    if candidate_log is not None:
                        ## J(s) for this threshold, minimised over the four
                        ## child-label assignments -- the objective exact
                        ## search is choosing among
                        candidate_log.append(risk_new_lst[argmin])

                    if min(surface_new_lst) < - tol:
                        ## The diagnostics that used to be printed before
                        ## dropping into pdb are carried in the exception
                        ## instead, so they survive in a log or a traceback.
                        raise RuntimeError(
                            'Negative surface %r at pen=%r (assignment %d): '
                            'feature=%r threshold=%r rec=%r n_other_rects=%d '
                            'volume0=%r surface0=%r slope10=%r intercept10=%r'
                            % (min(surface_new_lst), pen,
                               min(range(4), key=surface_new_lst.__getitem__),
                               j, thre_new, rec, len(reclst),
                               volume0, surface0, slope10, intercept10))
                    if min(tree_sign_impu_new_lst) < - tol:
                        warnings.warn(
                            'Negative tree signed impurity: %r'
                            % (min(tree_sign_impu_new_lst),), RuntimeWarning)

                    if risk_new_lst[argmin] < risk:
                        thre = thre_new
                        featureid = j
                        child_labels = child_labels_lst[argmin]
                        surface = surface_new_lst[argmin]
                        volume = volume_new_lst[argmin]
                        tree_impu = tree_impu_new
                        tree_sign_impu = tree_sign_impu_new_lst[argmin]
                        risk = risk_new_lst[argmin]
                        if risk < -tol:
                            raise RuntimeError(
                                'Negative risk %r at pen=%r: signed impurity=%r '
                                'volume=%r surface=%r'
                                % (risk, pen, tree_sign_impu, volume, surface))

        if featureid < 0:
            return -1, None, None, state
        return featureid, thre, child_labels, (risk, surface, volume, tree_impu, tree_sign_impu)

    def _release_training_data(self):
        ''' Drop the per-node training subsets retained during growth.

        Every node keeps its own copy of the samples that reached it, produced
        by the fancy indexing in the split step. Those copies are needed only
        while splitting: predict/localpredict use nothing but split, left,
        right, class_label and standardize_para, and neither copy() nor the
        ensembles touch them.

        Keeping them made a fitted tree roughly 5.5x the size of its own
        training set, so an ensemble of 40 trees carried on the order of 200x
        the training data.
        '''
        stack = [self]
        while stack:
            nd = stack.pop()
            nd.X = None
            nd.Y = None
            nd.SW = None
            if not nd.leaf:
                stack.append(nd.left)
                stack.append(nd.right)

    def data_standardize(self, X, on_constant='error'):
        ''' A function of class tree which linearly transfers feature matrix to [0,1]^d.

        on_constant : {'error', 'unit'}, default 'error'
            What to do with a feature that has a single distinct value.
            'error' keeps the historical behaviour of refusing it. 'unit'
            gives it a unit-width border instead, which maps it to the
            constant 0.5.

            Tolerating such a feature is safe because it can never produce a
            split: consecutive sorted values are always equal, so the scan
            never forms a candidate threshold. It is needed because a
            bootstrap sample can easily make a feature constant -- which is
            exactly why SPBaDF had to filter columns itself, and why sklearn's
            BaggingClassifier cannot drive a tree that raises here.
        '''
        n, d = np.shape(X)
        border = np.zeros((d,2))
        for j in range(d):
            feat_min = min(X[:,j])
            feat_max = max(X[:,j])
            if feat_max == feat_min:
                if on_constant == 'error':
                    raise Exception('feature '+str(j)+' has only one value')
                border[j,:] = [feat_min-0.5, feat_max+0.5]
                continue
            border_dist = (feat_max-feat_min)/(n-1)
            border[j,:] = [feat_min-border_dist, feat_max+border_dist]
        shifts = - border[:,0]
        multipliers = np.diag(1/(border[:,1]-border[:,0]))
        self.standardize_para = (shifts, multipliers)
        return np.matmul(X + np.reshape(shifts, (1,d)), multipliers)

    @staticmethod
    def _resolve_max_features(max_features, d):
        ''' Turn a sklearn-style max_features into a feature count, or None
        for "use every feature". '''
        if max_features is None:
            return None
        if isinstance(max_features, str):
            if max_features == 'sqrt':
                return max(1, int(np.sqrt(d)))
            if max_features == 'log2':
                return max(1, int(np.log2(d)))
            raise ValueError("max_features must be 'sqrt', 'log2', an int, a "
                             "float or None, got %r" % (max_features,))
        if isinstance(max_features, (int, np.integer)):
            if not 0 < max_features <= d:
                raise ValueError("max_features must be in (0, n_features]")
            return int(max_features)
        if isinstance(max_features, (float, np.floating)):
            if not 0.0 < max_features <= 1.0:
                raise ValueError("float max_features must be in (0, 1]")
            return max(1, int(max_features * d))
        raise ValueError("unsupported max_features: %r" % (max_features,))

    @staticmethod
    def sv_regular(surface, volume, d):
        ''' Compute surface-to-volume regularization. '''
        return surface/volume

    @staticmethod
    def Compute_Impu(wy, w, criterion='gini'):
        ''' Compute impurity of a node. '''
        return 1 - (wy/w)**2 - ((w-wy)/w)**2

    @staticmethod
    def Compute_SignImpu(wy, w, label, criterion='gini'):
        ''' Compute signed impurity of a node. '''
        if int(wy/w>=0.5) == label:
            return 1 - (wy/w)**2 - ((w-wy)/w)**2
        else:
            return (wy/w)**2 + ((w-wy)/w)**2

    @staticmethod
    def Compute_NodeImpu(wyleft, wleft, wy, w, criterion='gini'):
        ''' Compute impurity of a node after a partition. '''
        return 1 - ((wyleft/wleft)**2 + ((wleft-wyleft)/wleft)**2)*wleft/w \
                - (((wy-wyleft)/(w-wleft))**2 + ((w-wleft-wy+wyleft)/(w-wleft))**2)*(w-wleft)/w

    @staticmethod
    def Compute_SignNodeImpu(wyleft, wleft, wy, w, child_labels, criterion='gini'):
        ''' Compute signed impurity of a node after a partition. '''
        impu_left = 1 - (wyleft/wleft)**2 - ((wleft-wyleft)/wleft)**2
        impu_right = 1 - ((wy-wyleft)/(w-wleft))**2 - ((w-wleft-wy+wyleft)/(w-wleft))**2
        if int(wyleft/wleft>=0.5) == child_labels[0]:
            impu_left_sign = impu_left
        else:
            impu_left_sign = 1 - impu_left
        if int((wy-wyleft)/(w-wleft)>=0.5) == child_labels[1]:
            impu_right_sign = impu_right
        else:
            impu_right_sign = 1 - impu_right
        return impu_left_sign*wleft/w + impu_right_sign*(w-wleft)/w

    @staticmethod
    def _sign_node_impu_all(wyleft, wleft, wy, w):
        ''' Signed impurity for all four child-label assignments in one pass.

        Returns the values for [1,1], [0,0], [0,1] and [1,0] in that order, to
        match ``child_labels_lst`` in ``fit_sv``. The two child impurities do
        not depend on the labels -- only the sign flip does -- so evaluating
        them once instead of four times is exact rather than an approximation.
        Each arithmetic expression is written exactly as in
        ``Compute_SignNodeImpu`` so the results stay bit-identical.
        '''
        impu_left = 1 - (wyleft/wleft)**2 - ((wleft-wyleft)/wleft)**2
        impu_right = 1 - ((wy-wyleft)/(w-wleft))**2 - ((w-wleft-wy+wyleft)/(w-wleft))**2
        maj_left = int(wyleft/wleft>=0.5)
        maj_right = int((wy-wyleft)/(w-wleft)>=0.5)
        left_1 = impu_left if maj_left == 1 else 1 - impu_left
        left_0 = impu_left if maj_left == 0 else 1 - impu_left
        right_1 = impu_right if maj_right == 1 else 1 - impu_right
        right_0 = impu_right if maj_right == 0 else 1 - impu_right
        return (left_1*wleft/w + right_1*(w-wleft)/w,
                left_0*wleft/w + right_0*(w-wleft)/w,
                left_0*wleft/w + right_1*(w-wleft)/w,
                left_1*wleft/w + right_0*(w-wleft)/w)


    _LEAF_LABEL_ATTR = {'risk': 'class_label',
                        'majority': 'majority_label',
                        'frequency': 'frequency_label'}

    def predict(self, X, leaf_label='risk'):
        '''
        This function return predict class labels for a new data using the tree "self".

        Parameters
        ----------
        X: ndarray
            Feature matrix of new data. Must has the same number of features as
            the training data.
        leaf_label: {'risk', 'majority', 'frequency'}, default 'risk'
            Which label to read out of each leaf.

            'risk' is the tree's own label, chosen by the global risk
            minimisation over the four child-label assignments. This is the
            only one that reflects the shape penalty, and it is the default
            because it is what the model actually optimises.

            'majority' and 'frequency' both report what a plain vote would
            have said instead, and can disagree with 'risk' at any leaf --
            that is the point of the shape penalty, not a defect. They differ
            from each other only when `weight` is not 1: 'majority' uses the
            weight-adjusted counts wy/wn, 'frequency' uses raw sample counts.

        Returns
        -------
        var: ndarray
            One-dimensional array contains the predicted class labels of new data.
        '''
        if leaf_label not in self._LEAF_LABEL_ATTR:
            raise ValueError("leaf_label must be one of %s, got %r"
                             % (sorted(self._LEAF_LABEL_ATTR), leaf_label))
        X = np.array(X)
        d = np.shape(X)[1]
        if not self.standardize_para == None:
            shifts, multipliers = self.standardize_para
            X = np.matmul(X + np.reshape(shifts, (1,d)), multipliers)
        return self.localpredict(X, self._LEAF_LABEL_ATTR[leaf_label])

    def predict_proportion(self, X):
        ''' Weighted fraction of class 1 in the leaf each sample lands in.

        Note this can disagree with predict(): a leaf may be labelled 0 while
        its proportion exceeds 0.5, which is exactly what the shape penalty is
        for. Callers wanting the two to agree should predict with
        leaf_label='majority'.
        '''
        X = np.array(X)
        d = np.shape(X)[1]
        if not self.standardize_para == None:
            shifts, multipliers = self.standardize_para
            X = np.matmul(X + np.reshape(shifts, (1,d)), multipliers)
        return self._local_proportion(X)

    def _local_proportion(self, X):
        if self.leaf:
            return float(self.leaf_proportion) * np.ones(np.shape(X)[0], dtype=float)
        out = np.zeros(np.shape(X)[0], dtype=float)
        featureid, thre = self.split
        featureid = np.int_(featureid)
        leftind = np.flatnonzero(X[:,featureid]<=thre)
        out[leftind] = self.left._local_proportion(X[leftind,:])
        rightind = np.flatnonzero(X[:,featureid]>thre)
        out[rightind] = self.right._local_proportion(X[rightind,:])
        return out

    def localpredict(self, X, label_attr='class_label'):
        ''' This recursive functions is called by function "predict" to complete
        its taks of predicting class labels. '''
        if self.leaf:
            return getattr(self, label_attr) * np.ones(np.shape(X)[0],dtype=int)
        else:
            Y = np.zeros(np.shape(X)[0],dtype=int)
            featureid, thre = self.split
            featureid = np.int_(featureid)
            leftind = np.flatnonzero(X[:,featureid]<=thre)
            Y[leftind] = self.left.localpredict(X[leftind,:], label_attr)
            rightind = np.flatnonzero(X[:,featureid]>thre)
            Y[rightind] = self.right.localpredict(X[rightind,:], label_attr)
            return Y

    def vc(self,d):
        if self.leaf:
           rtn = math.floor(math.log2(d)) + 1
           return rtn
        else:
           left = self.left.vc(d)
           right = self.right.vc(d)
           return left+right

    def print(self, init=True, print_weight=False, print_impu=False):
        '''
        This function print a tree.

        Parameters
        ----------
        init: boolean
            Whether the printing is started from root node. If not called by the
            the function "print" itself, it should always set to be True. Default
            value is True.
        print_weight: boolean
            Whether to print the weight of training samples in each node. Default
            is False.
        print_impu: boolean
            Whether to print the impurity of training samples in each node. Default
            is False.

        Returns
        -------
        This function returns nothing.

        Outputs
        -------
        This function will print all the nodes of the tree in a depth-first order.
        '''
        if init:
            self.codename = 'root'
        if self.leaf:
            print(self.codename+':', self.class_label)
            if print_weight:
                print('class 1 weight, total weight:', self.wy, self.wn)
            if print_impu:
                print('impurity:', self.impu)
        else:
            print(self.codename+':', 'feature '+str(self.split[0])+' <= '+str(self.split[1]))
            if print_weight:
                print('class 1 weight and total weight:', self.wy, self.wn)
            if print_impu:
                print('impurity, impurity_decr:', self.impu, self.impu_decr, self.tot_impudecr, self.alpha)
            self.left.codename = self.codename + '.left'
            self.left.print(False, print_weight, print_impu)
            self.right.codename = self.codename + '.right'
            self.right.print(False, print_weight, print_impu)


    def copy(self):
        ''' Copy the current tree represented by "self". '''
        copytr = tree()
        copytr.leaf = self.leaf
        copytr.impu = self.impu
        copytr.wn = self.wn
        copytr.wy = self.wy
        if self.leaf:
            copytr.class_label = self.class_label
        else:
            copytr.split = self.split
            copytr.impu_decr = self.impu_decr
            copytr.left = self.left.copy()
            copytr.right = self.right.copy()
        return copytr
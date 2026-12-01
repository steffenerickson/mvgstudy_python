"""Internal estimation engine.

``Engine`` mirrors the state of the Stata/Mata ``mvgstudy`` class (mvgstudy.mata:132-338)
so that each Mata method can be ported line-for-line as a Python function whose first
argument is ``self``. The functions live in topic modules (``_design``, ``_sscp``,
``_cpterms``, ``_dstudy``, ``_bootstrap``, ``_crr``) and are attached here as methods.

Conventions
-----------
* Mata ``asarray`` -> ``dict`` (insertion-ordered; where Mata iteration order matters,
  the porting function sorts explicitly and says so).
* Mata vectors/matrices -> ``numpy`` float arrays. Python indices are 0-based; Mata
  anchors in comments are 1-based.
* String vectors -> ``list[str]``.
* ``J(0,0,.)`` sentinel -> ``None``.
* Effect/facet names keep Mata's spelling ("p", "p#i", "i|p", "emcp1", ...).

The public API never exposes an ``Engine``; result objects copy what they need out of it.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from . import _bootstrap, _cpterms, _crr, _design, _dstudy, _sscp, _sscp_nested


class Engine:
    # ---- G-study core (mata:181-191) ----
    effects: list[str]
    facets: list[str]
    varlist: list[str]
    facetlevels: np.ndarray
    flproducts: np.ndarray
    df: np.ndarray
    P: np.ndarray
    compsstacked: np.ndarray
    sscplist: dict[str, np.ndarray]
    mscplist: dict[str, np.ndarray]
    covcomps: dict[str, np.ndarray]

    def __init__(self) -> None:
        # G-study
        self.effects = []
        self.facets = []
        self.varlist = []
        self.facetlevels = np.zeros(0)
        self.flproducts = np.zeros(0)
        self.df = np.zeros(0)
        self.P = np.zeros((0, 0))
        self.compsstacked = np.zeros((0, 0))
        self.sscplist = {}
        self.mscplist = {}
        self.covcomps = {}
        # unbalanced (TP-terms) path (mata:194-196)
        self.K_mat: np.ndarray | None = None
        self.cpcache: dict[str, Any] = {}
        self.cp_solved = 0
        # v1.6.0: missing-data rule and per-element method record (SPEC_16 Sec. 3-5)
        self.missing_rule = "listwise"
        self.method_ = ""
        self.pair_method: np.ndarray | None = None
        self.n_pair: np.ndarray | None = None
        self.df_outcome: np.ndarray | None = None
        self.npsd = 0
        self.err_rc = 0
        self.err_msg = ""
        self.pw_done = 0
        # raw data (mata:199-200); Z_data holds 1-based sequential facet codes
        self.Y_data = np.zeros((0, 0))
        self.Z_data = np.zeros((0, 0))
        # direct-SSCP caches (mata:264-267)
        self.cmcache: dict[str, Any] = {}
        self.szcache: dict[str, Any] = {}
        self.is_bal = 1
        self.eff_fl_mat: np.ndarray | None = None
        # bootstrap (mata:203-224)
        self.boot_B: float = np.nan
        self.boot_ci_alpha: float = np.nan
        self.boot_cluster_col: float = np.nan
        self.boot_store: dict[str, Any] = {}
        self.jack_store: dict[str, Any] = {}
        self.quiet_ = 0
        self.boot_means: np.ndarray | None = None
        self.jack_means: np.ndarray | None = None
        self.boot_pwmeans: np.ndarray | None = None
        self.jack_pwmeans: np.ndarray | None = None
        self.dstudy_boot_summary: dict[str, np.ndarray] = {}
        self.ds_trunc_ = 0
        self.ds_ntrunc_ = 0
        # v1.5.2: jackknife row -> bootunit facet group (S34); BCa percentile fallbacks (S32)
        self.jack_grp_: np.ndarray | None = None
        self.bca_nfb_ = 0
        # fixed-facet save slots (mata:227-230)
        self.orig_effects: list[str] | None = None
        self.orig_covcomps: dict[str, np.ndarray] | None = None
        self.orig_facets: list[str] | None = None
        self.orig_facetlevels: np.ndarray | None = None
        # D-study inputs (mata:233-240)
        self.objmeasurement = ""
        self.errortype = 0
        self.projectionnum = np.zeros(0)
        self.observe_only = 0
        self.weights: np.ndarray | None = None
        self.projectionmat: Any = None
        self.uniqueffects: list[str] = []
        self.projections: dict[str, np.ndarray] = {}
        self.projection_colnames: list[str] = []
        self.errorvariances = np.zeros(0)
        self.objmeasurevariance = np.nan
        # mvcrr state (mata:171-174, 304-325)
        self.crr_facets: list[str] = []
        self.crr_facetn = np.zeros(0)
        self.crr_deps = np.nan
        self.aug_w: np.ndarray | None = None
        self.crr_state: dict[str, Any] = {}
        # messages that Stata prints with printf; the API layer turns them into
        # warnings or notes on the result object
        self.notes: list[str] = []

    def copy(self) -> Engine:
        """Deep copy (D-study / CRR calls work on a copy, never mutate the G-study)."""
        return copy.deepcopy(self)

    # ---- (1) covariance component calculation (mata:247-251) ----
    get_facetlevelproducts = _design.get_facetlevelproducts
    get_p = _sscp.get_p
    get_mscplist = _sscp.get_mscplist
    get_compsstacked = _sscp.get_compsstacked
    emcpmatrixprocedure = _sscp.emcpmatrixprocedure
    mvgstudy_main_routine = _sscp.mvgstudy_main_routine

    # ---- (2) direct SSCP engine (mata:254-267) ----
    init_inputs = _design.init_inputs
    init_inputs_direct = _design.init_inputs_direct
    get_df_balanced = _sscp.get_df_balanced
    get_sscp_all = _sscp.get_sscp_all
    get_sscp_for_effect = _sscp.get_sscp_for_effect
    get_sscp_nested = _sscp_nested.get_sscp_nested
    _cache_cellmeans = _sscp._cache_cellmeans
    get_eff_facetlevels = _design.get_eff_facetlevels
    is_balanced = _design.is_balanced
    _canonical_key = _design._canonical_key
    _build_idx_map = _design._build_idx_map

    # ---- (3) unbalanced engine: TP terms, pairwise (mata16) ----
    filter_missing_values = _design.filter_missing_values
    get_df_unbalanced = _cpterms.get_df_unbalanced
    get_tp_all = _cpterms.get_tp_all
    get_tp_coefficients = _cpterms.get_tp_coefficients
    solve_cp_system = _cpterms.solve_cp_system
    force_unbal_solve = _cpterms.force_unbal_solve
    estimate_pairwise = _cpterms.estimate_pairwise
    _count_npsd = _cpterms.count_npsd
    _flat_key = _cpterms._flat_key
    _flat_facets = _cpterms._flat_facets
    _setdiff = _cpterms._setdiff
    _find_facet_cols_in_key = _cpterms._find_facet_cols_in_key
    _kcoef_tp = _cpterms._kcoef_tp
    _get_means_only = _cpterms._get_means_only

    # ---- D-study (mata:145-149, 283-285, 328-337) ----
    init_dstudyinputs = _dstudy.init_dstudyinputs
    mvdstudy_main_routine = _dstudy.mvdstudy_main_routine
    export_projections = _dstudy.export_projections
    relativevariance = _dstudy.relativevariance
    profilevar = _dstudy.profilevar
    errorprofilevar = _dstudy.errorprofilevar
    absolute_errors_effects = _dstudy.absolute_errors_effects
    relative_errors_effects = _dstudy.relative_errors_effects
    errorprojections = _dstudy.errorprojections
    combine_matrices = _dstudy.combine_matrices
    rowwise_nonzero_product = _dstudy.rowwise_nonzero_product
    compositevariance = _dstudy.compositevariance
    extract_bracket_numbers = _dstudy.extract_bracket_numbers
    apply_fixed_facets = _dstudy.apply_fixed_facets
    restore_fixed_facets = _dstudy.restore_fixed_facets

    # ---- bootstrap (mata:152-158, 288-289) ----
    run_bootstrap = _bootstrap.run_bootstrap
    push_boot_r_matrix = _bootstrap.push_boot_r_matrix
    _nesting_parents = _bootstrap._nesting_parents
    run_dstudy_bootstrap = _bootstrap.run_dstudy_bootstrap
    push_dstudy_r_matrix = _bootstrap.push_dstudy_r_matrix
    bca_acceleration = _bootstrap.bca_acceleration
    bca_ci = _bootstrap.bca_ci

    # ---- mvcrr (mata:165-168, 292-300) ----
    _crr_setup = _crr._crr_setup
    compute_crr = _crr.compute_crr
    run_crr_bootstrap = _crr.run_crr_bootstrap
    compute_crr_sr = _crr.compute_crr_sr
    _crr_resolve_idx = _crr._crr_resolve_idx
    _crr_core = _crr._crr_core
    _pw_means = _crr._pw_means
    _crr_obj_col = _crr._crr_obj_col
    _crr_facet_set = _crr._crr_facet_set
    _crr_union_effect = _crr._crr_union_effect
    _crr_psd = _crr._crr_psd
    _crr_raw_stack = _crr._crr_raw_stack
    _crr_push = _crr._crr_push

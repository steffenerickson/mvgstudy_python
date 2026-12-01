"""Balanced G-study: SSCP matrices for nested effects.

Port of the Mata method ``get_sscp_nested`` (within-group SSCP for ``A|B``, ``A|B|C``,
``A#B|C``, ...).  Also used, with ``is_bal == 0``, by the rank-deficient CP fallback.
"""

from __future__ import annotations

import numpy as np

from ._linalg import mm as _mm
from ._sscp import _lookup_rows, _tokens_pipe


# mata:1021-1189
def get_sscp_nested(self, effect):
    """Within-group SSCP of a nested effect.

    ``adj[c] = mean_all[c] - mean_nesting[c]`` for one nested facet; for several nested
    facets, Moebius inclusion-exclusion over the nested facets conditioned on the nesting
    facets.  Balanced: ``(N / ncells) * adj' adj``; unbalanced: ``sum_c n_c adj_c' adj_c``.

    Cache keys follow Mata: ``all_effect`` in canonical facet order, ``nesting_effect`` in
    nesting-token order, the Moebius keys via ``_canonical_key``.
    """
    nested_facs, nesting_facs = _tokens_pipe(effect)
    k_out = self.Y_data.shape[1]

    # Combined effect key in canonical (self.facets) order
    all_in_eff = nested_facs + nesting_facs
    all_eff_facs = [f for f in self.facets if f in all_in_eff]
    all_effect = "#".join(all_eff_facs)
    nesting_effect = "#".join(nesting_facs)

    self._cache_cellmeans(all_effect)
    self._cache_cellmeans(nesting_effect)

    entry_all = self.cmcache[all_effect]
    entry_nesting = self.cmcache[nesting_effect]
    n_all_cells = entry_all.shape[0]
    cell_idx_all = entry_all[:, : len(all_eff_facs)]
    means_all = entry_all[:, len(all_eff_facs):]

    def _first(seq, x):
        return seq.index(x)  # Mata loops break at the first match

    if len(nested_facs) == 1:
        # Simple nesting: deviation from the nesting-group mean
        means_nesting = entry_nesting[:, len(nesting_facs):]
        nesting_in_all_pos = [_first(all_eff_facs, f) for f in nesting_facs]
        nesting_level_counts = [
            self.facetlevels[_first(self.facets, f)] for f in nesting_facs
        ]
        rows = _lookup_rows(self, cell_idx_all[:, nesting_in_all_pos], nesting_level_counts,
                            entry_nesting[:, : len(nesting_facs)], self.is_bal)
        adj = means_all - means_nesting[rows, :]
    else:
        # Crossed-nested: Moebius over nested_facs,
        # adj[c] = sum_{S subset nested} (-1)^{|nested|-|S|} mean_{S u nesting}[c]
        adj = np.zeros((n_all_cells, k_out))
        nn = len(nested_facs)
        for b_s in range(2 ** nn):
            beta_s = [nested_facs[j] for j in range(nn) if (b_s >> j) & 1]
            nbeta_s = len(beta_s)
            sign_s = (-1.0) ** (nn - nbeta_s)

            combined_s = beta_s + nesting_facs
            key_s = self._canonical_key(combined_s)
            self._cache_cellmeans(key_s)
            entry_s = self.cmcache[key_s]
            nkey_s = nbeta_s + len(nesting_facs)
            means_s = entry_s[:, nkey_s:]

            # Positions in cell_idx_all and level counts, in canonical key order
            key_in_all_cols_s = []
            key_level_counts_s = []
            for fi, f in enumerate(all_eff_facs):
                if f in combined_s:
                    key_in_all_cols_s.append(fi)
                    key_level_counts_s.append(self.facetlevels[_first(self.facets, f)])

            rows = _lookup_rows(self, cell_idx_all[:, key_in_all_cols_s], key_level_counts_s,
                                entry_s[:, :nkey_s], self.is_bal)
            adj = adj + sign_s * means_s[rows, :]

    if self.is_bal:
        n_outside = self.Y_data.shape[0] / n_all_cells
        return n_outside * _mm(adj.T, adj)
    sz_n = np.asarray(self.szcache[all_effect], dtype=float)
    return _mm((adj * sz_n[:, None]).T, adj)

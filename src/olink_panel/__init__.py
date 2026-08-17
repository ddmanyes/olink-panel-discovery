"""Leakage-resistant biomarker panel discovery for Olink NPX data.

The modules are independent. Import one, or compose several — none of them assume
another was called first, and none of them hold state between calls.

``olink_panel.plots`` and ``olink_panel.enrichment`` are not re-exported here
because they need optional dependencies; import them directly when you want them.
"""

from olink_panel.contracts import ContractError, NPXDataset, from_long
from olink_panel.layout import ProjectLayout
from olink_panel.report import Report
from olink_panel.resampling import Interval, ReferenceBand, bootstrap_auc
from olink_panel.stratified import Concordance, split_by, transfer
from olink_panel.validation import NestedCVResult, batch_only_control, nested_cv

__version__ = "0.1.0"
__all__ = [
    "Concordance",
    "ContractError",
    "Interval",
    "NPXDataset",
    "NestedCVResult",
    "ProjectLayout",
    "ReferenceBand",
    "Report",
    "batch_only_control",
    "bootstrap_auc",
    "from_long",
    "nested_cv",
    "split_by",
    "transfer",
]

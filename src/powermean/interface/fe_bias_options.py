"""Normalize distinct BBP and published WZ coefficient requests."""

from typing import Literal

from powermean.data.inference_requests import ClusterRequest
from powermean.errors import SpecificationError

BiasRequest = Literal["auto", "short_group", "cell", "wz"] | None


def cell_sampling_names(
    bias_group: str | None, covariance: object, *, explicit_cluster: bool,
) -> tuple[str, ...]:
    """Resolve the scientific declaration separately from a reporting view."""
    labels = covariance.dimensions if isinstance(covariance, ClusterRequest) else ()
    if bias_group is not None:
        if explicit_cluster and labels != (bias_group,):
            raise SpecificationError(
                "specification.conflicting",
                {"first": f"bias_group={bias_group!r}", "second": f"cluster={labels!r}"},
            )
        return (bias_group,)
    if covariance == "cluster_cancelled" or len(labels) > 2:
        raise SpecificationError(
            "specification.invalid_value",
            {"argument": "cluster", "value": labels or "unnamed cluster",
             "valid": "one or two named sampling clusters for cell correction"},
        )
    return labels


def resolve_bias_correction(value: object = False) -> BiasRequest:
    """Validate an existing request; WZ and undeclared methods are not BBP aliases."""
    if value is False:
        return None
    if value is True:
        return "auto"
    if isinstance(value, str):
        if value == "short_group":
            return "short_group"
        if value == "cell":
            return "cell"
        if value == "wz":
            return "wz"
    raise SpecificationError(
        "specification.invalid_value",
        {
            "argument": "bias_correction",
            "value": value,
            "valid": "False, True, 'short_group', 'cell', or 'wz'",
        },
    )

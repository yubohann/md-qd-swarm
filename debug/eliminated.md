# Eliminated hypotheses

No hypotheses eliminated yet.

## H-11 eliminated: public component flood was not unbounded in the failing run

The incomplete `00626` route-extreme progress record reports only three
component floods and `component_cache_free_voxel_count=324` after decision 0.
The completed route-progress control record reaches only `2125` and `2360`
cached FREE voxels at decisions 1 and 2.  This is a finite sparse belief and
does not support an unbounded coordinate-region explanation for the native
access violation.  The component cache remains a performance concern, but it
is not the confirmed crash cause for this reproduction.

## H-8: audit counted disconnected proposals as route supply

Eliminated as an active code defect after the status-classification test. The
receipt field is overloaded diagnostically, but the audit now restricts its
connected-route metric to statuses that certify a public FREE route. The
underlying planner issue remains under H-4/H-7; this item was only an accounting
error.

## H-12 as the primary native-crash cause

The route-extreme branch was not shown to be the sole native trigger. After the
public frontier generation and per-decision path search were bounded, both
`00626` and `00803` completed fresh 40-second PhysX episodes without access
violation. The remaining route-length concern is a candidate-quality issue, not
the crash root cause. H-12 is eliminated as the primary explanation for the
observed native access violation.

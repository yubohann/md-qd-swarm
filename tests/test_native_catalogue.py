from __future__ import annotations

from md_qd_swarm.native_evidence import (
    NativeBox,
    NativeGeometryScan,
    NativeSupportDomain,
    NativeTarget,
)
from md_qd_swarm.runtime.richness import (
    audit_native_target_richness,
    audit_realized_descriptor_spread,
)
from md_qd_swarm.scene.native_catalogue import catalogue_from_native_scan


def _scan() -> NativeGeometryScan:
    boxes = (
        NativeBox((-10.0, -3.0, 0.0), (-6.0, 3.0, 12.0), "/facade", "facade"),
        NativeBox((6.0, -3.0, 0.0), (10.0, 3.0, 12.0), "/rubble", "rubble_edge"),
    )
    domains = tuple(
        NativeSupportDomain(
            f"domain-{index}",
            box.source_kind,
            box,
            0.2 + index * 0.1,
            0.75,
            (2, 2, 4),
            tuple(
                (x, y, z)
                for x in range(2)
                for y in range(2)
                for z in range(4)
                if x == 0 or y == 0
            ),
            f"{index + 1:064x}",
        )
        for index, box in enumerate(boxes)
    )
    return NativeGeometryScan(
        "native-test",
        "a" * 64,
        "scan-tool",
        NativeBox((-20.0, -20.0, 2.0), (20.0, 20.0, 16.0), "/flight", "flight"),
        boxes,
        domains,
        "b" * 64,
    )


def test_native_planning_catalogue_is_target_free_deterministic_and_3d() -> None:
    scan = _scan()
    first = catalogue_from_native_scan(scan)
    second = catalogue_from_native_scan(scan)
    assert first.content_hash == second.content_hash
    assert first.layout_hash == scan.scan_sha256
    assert first.bounds_min.as_tuple() == scan.bounds.minimum
    assert first.bounds_max.as_tuple() == scan.bounds.maximum
    assert len(first.legal_viewposes()) >= 32
    assert len({pose.altitude_band for pose in first.legal_viewposes()}) == 4
    assert all("target" not in pose.pose_id for pose in first.legal_viewposes())


def test_native_target_richness_rejects_structure_collapse_but_not_3d_spread() -> None:
    scan = _scan()
    targets = tuple(
        NativeTarget(
            f"t-{index}",
            (-8.0 + 16.0 * (index % 2), -2.0 + index * 0.5, 3.0 + index * 1.5),
            f"domain-{index % 2}",
            "facade",
            index % 4,
            1.0,
            0.25,
            f"native:/target/{index}",
            geometric_exposure_fraction=0.2 + index * 0.05,
        )
        for index in range(8)
    )
    audit = audit_native_target_richness(
        scan, targets, minimum_structure_types=2, minimum_support_domains=2
    )
    assert audit.three_dimensional_admitted
    assert not audit.structural_richness_admitted
    assert not audit.planned_richness_admitted
    assert audit.formal is False


def test_realized_descriptor_spread_rejects_planned_only_qd_richness() -> None:
    planned = tuple((index / 8.0, (index % 4) / 4.0, (index % 2) / 2.0) for index in range(8))
    collapsed = tuple((0.25, 0.25, 0.0) for _ in planned)
    audit = audit_realized_descriptor_spread(planned, collapsed, minimum_realized_cell_count=4)
    assert audit.planned_cell_count >= 4
    assert audit.realized_cell_count == 1
    assert not audit.admitted


def test_realized_descriptor_spread_admits_stable_execution_diversity() -> None:
    descriptors = tuple((index / 8.0, (index % 4) / 4.0, (index % 2) / 2.0) for index in range(8))
    audit = audit_realized_descriptor_spread(descriptors, descriptors)
    assert audit.admitted
    assert audit.realized_to_planned_cell_ratio == 1.0


def test_native_richness_rejects_effective_single_height_coverage() -> None:
    scan = _scan()
    targets = tuple(
        NativeTarget(
            f"t-{index}",
            (-8.0 + 16.0 * (index % 2), -2.0 + index * 0.5, 3.0 + index * 1.5),
            f"domain-{index % 2}",
            "facade",
            index % 4,
            1.0,
            0.25,
            f"native:/target/{index}",
            geometric_exposure_fraction=0.2 + index * 0.05,
        )
        for index in range(8)
    )
    audit = audit_native_target_richness(
        scan,
        targets,
        minimum_structure_types=1,
        minimum_support_domains=2,
        effective_2d_single_height_fraction=0.9,
    )
    assert not audit.three_dimensional_admitted
    assert not audit.planned_richness_admitted


def test_native_richness_uses_strict_two_thirds_effective_2d_gate() -> None:
    scan = _scan()
    targets = tuple(
        NativeTarget(
            f"t-{index}",
            (-8.0 + 16.0 * (index % 2), -2.0 + index * 0.5, 3.0 + index * 1.5),
            f"domain-{index % 2}",
            "facade",
            index % 4,
            1.0,
            0.25,
            f"native:/target/{index}",
            geometric_exposure_fraction=0.2 + index * 0.05,
        )
        for index in range(8)
    )
    audit = audit_native_target_richness(
        scan,
        targets,
        minimum_structure_types=1,
        minimum_support_domains=2,
        effective_2d_single_height_fraction=2.0 / 3.0,
    )
    assert not audit.three_dimensional_admitted
    assert not audit.planned_richness_admitted

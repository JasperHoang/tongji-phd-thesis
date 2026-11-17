"""Known concave single-face interval/topology regressions; no PDE."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from analyze_vertical_sections import (analyze_front_sections, analyze_results, front_topology,
    geology_field_identity,
    genuine_three_leaf_support, genuine_two_leaf_support, vertical_slice)


def polygon(vertices: list[tuple[float, float]]) -> np.ndarray:
    points = np.asarray(vertices, dtype=float)
    return np.column_stack((points, np.roll(points, -1, axis=0)))


def two_lobes() -> np.ndarray:
    return polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 4), (6, 4), (6, 6), (0, 6)])


def test_two_leaf_support_preserves_actual_band_and_gap_thresholds() -> None:
    layers = [{"top_depth_m": 0, "bottom_depth_m": 2},
              {"top_depth_m": 4, "bottom_depth_m": 6}]
    result = genuine_two_leaf_support(two_lobes(), 3, 1, layers, [0, 1])
    assert result["single_simple_closed_loop"]
    assert result["raw_genuine_two_leaf_x_measure_m"] == 4
    assert result["gap_resolved_two_leaf_x_measure_m"] == 4
    assert result["gap_resolved_two_leaf_bands"][0]["x_range_m"] == [2, 6]
    assert result["satisfies_geometric_band_and_gap_criteria"]
    narrow = genuine_two_leaf_support(two_lobes(), 4.1, 1, layers, [0, 1])
    assert narrow["raw_genuine_two_leaf_x_measure_m"] == 4
    assert not narrow["satisfies_geometric_band_and_gap_criteria"]
    small_gap = genuine_two_leaf_support(two_lobes(), 3, 2.1, layers, [0, 1])
    assert small_gap["raw_genuine_two_leaf_x_measure_m"] == 4
    assert small_gap["gap_resolved_two_leaf_x_measure_m"] == 0


def test_same_leaf_side_pockets_do_not_become_distinct_two_leaves() -> None:
    layers = [{"top_depth_m": 0, "bottom_depth_m": 1},
              {"top_depth_m": 1, "bottom_depth_m": 2}]
    assert analyze_front_sections(two_lobes(), 1, 1)["two_interval_nonzero_x_measure_m"] == 4
    result = genuine_two_leaf_support(two_lobes(), 1, 1, layers, [0, 1])
    assert result["raw_genuine_two_leaf_x_measure_m"] == 0
    assert not result["satisfies_geometric_band_and_gap_criteria"]


def test_pairwise_two_leaf_support_does_not_count_a_three_interval_strip() -> None:
    layers = [{"top_depth_m": 0, "bottom_depth_m": 2},
              {"top_depth_m": 4, "bottom_depth_m": 6},
              {"top_depth_m": 8, "bottom_depth_m": 10}]
    result = genuine_two_leaf_support(three_lobes(), .5, 1, layers, [0, 1])
    assert result["raw_genuine_two_leaf_x_measure_m"] == 1
    assert result["gap_resolved_two_leaf_bands"][0]["x_range_m"] == [4, 5]
    assert genuine_two_leaf_support(three_lobes(), .5, 1, layers, [1, 2])["raw_genuine_two_leaf_x_measure_m"] == 0


def test_disconnected_two_rectangles_cannot_claim_one_fracture_face() -> None:
    front = np.vstack([polygon([(0, 0), (4, 0), (4, 2), (0, 2)]),
                       polygon([(0, 4), (4, 4), (4, 6), (0, 6)])])
    layers = [{"top_depth_m": 0, "bottom_depth_m": 2},
              {"top_depth_m": 4, "bottom_depth_m": 6}]
    result = genuine_two_leaf_support(front, 1, 1, layers, [0, 1])
    assert result["raw_genuine_two_leaf_x_measure_m"] == 4
    assert not result["single_simple_closed_loop"]
    assert not result["satisfies_geometric_band_and_gap_criteria"]


def test_exported_geology_metadata_prevents_mapped_2d_case_being_labelled_layered(tmp_path) -> None:
    (tmp_path/"config.json").write_text(json.dumps({"geology": {"provider": "mapped_notebook31"}}), encoding="utf-8")
    metadata_path = tmp_path/"geology_metadata.json"
    metadata_path.write_text(json.dumps({"mode": "new_layer_stack_with_mapped_2d_fields",
                                         "provider": "mapped_notebook31"}), encoding="utf-8")
    np.savez(tmp_path/"state_00300.000s.npz", time_s=300., hx_m=1., hy_m=1.,
             x_m=[1.], depth_m=[1.], aperture_m=[.001], active=[True],
             fill_fraction=[1.], front_segments_m=polygon([(0, 0), (4, 0), (4, 3), (0, 3)]))
    result = analyze_results(tmp_path, 300)
    assert result["geology_mode"] == "new_layer_stack_with_mapped_2d_fields"
    assert result["geology_provider"] == "mapped_notebook31"
    assert result["geology_metadata_sha256"] == hashlib.sha256(metadata_path.read_bytes()).hexdigest()


def test_provider_fallback_does_not_invent_layered_mode_without_metadata(tmp_path) -> None:
    (tmp_path/"config.json").write_text(json.dumps({"geology": {"provider": "mapped_notebook31"}}), encoding="utf-8")
    np.savez(tmp_path/"state_00300.000s.npz", time_s=300., hx_m=1., hy_m=1.,
             x_m=[1.], depth_m=[1.], aperture_m=[.001], active=[True],
             fill_fraction=[1.], front_segments_m=polygon([(0, 0), (4, 0), (4, 3), (0, 3)]))
    result = analyze_results(tmp_path, 300)
    assert result["geology_mode"] == "mapped_notebook31"
    assert result["geology_metadata_path"] is None


@pytest.mark.parametrize("stress_scale,k_exponent,stress_varies,k_varies,effective", [
    (0., 0., False, False, "layered_baseline_sigma_and_toughness_by_depth"),
    (.125, .125, True, True, "layered_baseline_with_lateral_geological_variation"),
    (0., .125, False, True, "layered_baseline_with_lateral_geological_variation"),
])
def test_mapped_provider_does_not_mislabel_zero_contrast_as_lateral_heterogeneity(
        stress_scale, k_exponent, stress_varies, k_varies, effective) -> None:
    metadata = {"mode": "new_layer_stack_with_mapped_2d_fields", "provider": "mapped_notebook31",
                "contrast": {"stress_residual_scale": stress_scale,
                             "toughness_multiplier_exponent": k_exponent}}
    result = geology_field_identity({"geology": {"provider": "mapped_notebook31"}}, metadata)
    assert result["geology_provider"] == "mapped_notebook31"
    assert result["stress_has_declared_lateral_variation"] is stress_varies
    assert result["toughness_has_declared_lateral_variation"] is k_varies
    assert result["geology_effective_field_kind"] == effective


def three_lobes() -> np.ndarray:
    # Three unequal arms joined by the same continuous left-hand stem.
    return polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 4), (5, 4),
                    (5, 6), (2, 6), (2, 8), (4, 8), (4, 10), (0, 10)])


def test_single_connected_concave_face_has_two_true_vertical_intervals() -> None:
    front = two_lobes()
    result = vertical_slice(front, 4, 1)
    assert result["valid"] and result["interval_count"] == 2
    assert result["depth_intervals_m"] == [[0, 2], [4, 6]]
    assert result["occupied_height_m"] == 4
    assert result["bounding_height_m"] == 6
    assert result["gaps_m"] == [{"top_depth_m": 2, "bottom_depth_m": 4, "height_m": 2}]
    topology = front_topology(front)
    assert topology["single_simple_closed_loop"]
    assert topology["single_connected_planar_region_supported"]
    assert topology["closed_loop_count"] == 1


def test_unequal_three_lobes_have_exact_nonzero_two_and_three_support() -> None:
    front = three_lobes()
    three = vertical_slice(front, 3, 1)
    two = vertical_slice(front, 4.5, 1)
    assert three["depth_intervals_m"] == [[0, 2], [4, 6], [8, 10]]
    assert [gap["height_m"] for gap in three["gaps_m"]] == [2, 2]
    assert two["depth_intervals_m"] == [[0, 2], [4, 6]]
    report = analyze_front_sections(front, 1, 1)
    assert report["single_connected_three_interval_support"]
    assert report["single_connected_two_interval_support"]
    assert report["three_interval_nonzero_x_measure_m"] == 2
    assert report["two_interval_nonzero_x_measure_m"] == 1
    assert report["support_by_interval_count"]["3"]["bands"][0]["x_range_m"] == [2, 4]
    assert report["support_by_interval_count"]["2"]["bands"][0]["x_range_m"] == [4, 5]
    assert report["vertical_slice_area_m2"] == 38
    assert report["vertical_area_absolute_difference_to_single_loop_m2"] == 0


def test_collinear_critical_cut_reports_both_limits_without_fake_count() -> None:
    front = three_lobes()
    critical = vertical_slice(front, 2, 1)
    assert not critical["valid"] and critical["interval_count"] is None
    assert critical["collinear_segment_count_at_query"] == 2
    assert critical["one_sided_limits"]["left"]["depth_intervals_m"] == [[0, 10]]
    assert critical["one_sided_limits"]["right"]["depth_intervals_m"] == [[0, 2], [4, 6], [8, 10]]
    explicit = vertical_slice(front, 2, 1, side="right")
    assert explicit["valid"] and explicit["interval_count"] == 3
    assert explicit["evaluated_x_m"] > 2 and explicit["selected_one_sided_limit"] == "right"


def test_rectangle_boundaries_and_diamond_tangency_do_not_add_intervals() -> None:
    box = polygon([(0, 0), (4, 0), (4, 3), (0, 3)])
    boundary = vertical_slice(box, 4, 1)
    assert boundary["interval_count"] is None
    assert boundary["one_sided_limits"]["left"]["depth_intervals_m"] == [[0, 3]]
    assert boundary["one_sided_limits"]["right"]["depth_intervals_m"] == []
    assert vertical_slice(box, 4.01, 1)["interval_count"] == 0
    diamond = polygon([(-1, 0), (0, -1), (1, 0), (0, 1)])
    tangent = vertical_slice(diamond, 1, 1)
    assert tangent["interval_count"] is None
    assert tangent["one_sided_limits"]["right"]["interval_count"] == 0
    report = analyze_front_sections(diamond, 1, 1)
    assert report["maximum_vertical_interval_count"] == 1
    assert report["two_interval_nonzero_x_measure_m"] == 0


def test_exact_intervals_are_invariant_to_segment_order_and_direction() -> None:
    front = three_lobes()
    reordered = front[np.array([5, 9, 1, 4, 2, 8, 11, 6, 7, 10, 3, 0])]
    reversed_front = reordered[:, [2, 3, 0, 1]]
    assert vertical_slice(reversed_front, 3, 1)["depth_intervals_m"] == [[0, 2], [4, 6], [8, 10]]
    assert front_topology(reversed_front)["single_simple_closed_loop"]


def test_missing_edge_and_crossed_closed_loop_are_not_single_faces() -> None:
    incomplete = front_topology(two_lobes()[:-1])
    assert not incomplete["closed_loop_walk_valid"]
    assert incomplete["bad_endpoint_degrees"]
    crossed = polygon([(0, 0), (4, 4), (0, 4), (4, 0)])
    topology = front_topology(crossed)
    assert topology["all_endpoint_degrees_two"]
    assert topology["geometric_contact_count"] == 1
    assert not topology["single_connected_planar_region_supported"]


def test_two_separate_loops_do_not_claim_single_connected_lobes() -> None:
    front = np.vstack((polygon([(0, 0), (4, 0), (4, 2), (0, 2)]),
                       polygon([(0, 4), (4, 4), (4, 6), (0, 6)])))
    report = analyze_front_sections(front, 1, 1)
    assert report["topology"]["closed_loop_count"] == 2
    assert report["two_interval_nonzero_x_measure_m"] == 4
    assert not report["single_connected_two_interval_support"]


def test_static_neck_evidence_does_not_claim_temporal_retreat() -> None:
    layers = [{"name": f"layer_{i}", "top_depth_m": float(2*i), "bottom_depth_m": float(2*i+2),
               "stress_pa": 30e6 if i%2 else 27e6} for i in range(5)]
    report = analyze_front_sections(three_lobes(), 1, 1, layers)
    necks = report["horizontal_layer_and_neck_evidence"]["neck_candidates"]
    assert {neck["layer_index"] for neck in necks if neck["strict_local_outer_span_neck"]} == {1, 3}
    assert not report["static_vs_temporal"]["temporal_retreat_claimed"]
    representative = report["support_by_interval_count"]["3"]["bands"][0]["representative_section"]
    assert [gap["layers"][0]["layer_name"] for gap in representative["gap_layer_overlaps"]] == ["layer_1", "layer_3"]


def test_sub_mesh_width_support_is_kept_and_critical_limit_stays_inside_strip() -> None:
    front = polygon([(0, 0), (2.00000001, 0), (2.00000001, 2), (2, 2),
                     (2, 4), (2.00000001, 4), (2.00000001, 6), (0, 6)])
    report = analyze_front_sections(front, 10, 1)
    assert report["two_interval_nonzero_x_measure_m"] == pytest.approx(1e-8)
    limit = vertical_slice(front, 2, 10, side="right")
    assert 2 < limit["evaluated_x_m"] < 2.00000001
    assert limit["interval_count"] == 2


def test_positive_sub_mesh_depth_gap_is_not_merged_or_rounded_away() -> None:
    front = polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 2.00000001),
                     (6, 2.00000001), (6, 4), (0, 4)])
    section = vertical_slice(front, 4, 10)
    assert section["interval_count"] == 2
    assert section["depth_intervals_m"] == [[0, 2], [2.00000001, 4]]
    assert section["gaps_m"][0]["height_m"] == pytest.approx(1e-8)


def test_absolute_depth_and_bad_input_regressions() -> None:
    front = three_lobes().copy()
    front[:, [1, 3]] += 2052
    assert vertical_slice(front, 3, 1)["depth_intervals_m"] == [[2052, 2054], [2056, 2058], [2060, 2062]]
    with pytest.raises(ValueError, match="finite"):
        vertical_slice(front, np.nan, 1)
    with pytest.raises(ValueError, match="side"):
        vertical_slice(front, 3, 1, side="auto")
    with pytest.raises(ValueError, match="Nx4"):
        analyze_front_sections(np.ones((3, 3)), 1, 1)


def test_genuine_three_leaf_support_keeps_original_counts_and_real_roles() -> None:
    layers = [{"name": f"layer_{i}", "top_depth_m": float(2*i), "bottom_depth_m": float(2*i+2)} for i in range(5)]
    result = genuine_three_leaf_support(three_lobes(), 1, 1, layers, [0, 2, 4])
    assert result["raw_genuine_three_leaf_x_measure_m"] == 2
    assert result["gap_resolved_three_leaf_x_measure_m"] == 2
    assert result["satisfies_geometric_band_and_gap_criteria"]
    assert result["gap_resolved_three_leaf_bands"][0]["representative_gap_heights_m"] == [2, 2]
    # Three intervals alone cannot establish upper/target/lower leaf membership.
    layers[-1] = {"name": "lower_leaf", "top_depth_m": 12, "bottom_depth_m": 14}
    wrong_roles = genuine_three_leaf_support(three_lobes(), 1, 1, layers, [0, 2, 4])
    assert wrong_roles["raw_genuine_three_leaf_x_measure_m"] == 0
    assert not wrong_roles["satisfies_geometric_band_and_gap_criteria"]


def test_gap_inequality_limits_actual_x_support_instead_of_a_good_cut() -> None:
    # Upper interval is [0, x/2], so its gap to the middle [4,6] is 4-x/2.
    front = polygon([(0, 0), (6, 0), (6, 3), (2, 1), (2, 4), (6, 4),
                     (6, 6), (2, 6), (2, 8), (6, 8), (6, 10), (0, 10)])
    layers = [{"name": "upper", "top_depth_m": 0, "bottom_depth_m": 2},
              {"name": "target", "top_depth_m": 4, "bottom_depth_m": 6},
              {"name": "lower", "top_depth_m": 8, "bottom_depth_m": 10}]
    result = genuine_three_leaf_support(front, 3, 2, layers, [0, 1, 2])
    assert result["raw_genuine_three_leaf_bands"][0]["x_range_m"] == [2, 6]
    assert result["gap_resolved_three_leaf_bands"][0]["x_range_m"] == [2, 4]
    assert result["largest_gap_resolved_band_width_m"] == 2
    assert not result["satisfies_geometric_band_and_gap_criteria"]


def test_layer_membership_change_inside_vertex_strip_is_partitioned() -> None:
    front = polygon([(0, 0), (6, 0), (6, 3), (2, 1), (2, 4), (6, 4),
                     (6, 6), (2, 6), (2, 8), (6, 8), (6, 10), (0, 10)])
    layers = [{"name": "upper", "top_depth_m": 2, "bottom_depth_m": 4},
              {"name": "target", "top_depth_m": 4, "bottom_depth_m": 6},
              {"name": "lower", "top_depth_m": 8, "bottom_depth_m": 10}]
    result = genuine_three_leaf_support(front, 1, 1, layers, [0, 1, 2])
    assert result["raw_genuine_three_leaf_bands"][0]["x_range_m"] == [4, 6]
    assert result["raw_genuine_three_leaf_x_measure_m"] == 2
    blocked = genuine_three_leaf_support(front, 1, 2, layers, [0, 1, 2])
    assert blocked["gap_resolved_three_leaf_x_measure_m"] == 0


def test_genuine_layer_membership_does_not_join_disconnected_faces() -> None:
    front = np.vstack([polygon([(0, z), (6, z), (6, z+2), (0, z+2)]) for z in (0, 4, 8)])
    layers = [{"top_depth_m": z, "bottom_depth_m": z+2} for z in (0, 4, 8)]
    result = genuine_three_leaf_support(front, 1, 1, layers, [0, 1, 2])
    assert result["gap_resolved_three_leaf_x_measure_m"] == 6
    assert not result["single_simple_closed_loop"]
    assert not result["satisfies_geometric_band_and_gap_criteria"]

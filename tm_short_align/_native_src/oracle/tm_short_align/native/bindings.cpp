#include "internal.hpp"
#include "spectral/internal.hpp"

using namespace tm_short_align_pkg::oracle::tm_short_align::native;

PYBIND11_MODULE(_native, module) {
    module.doc() =
        "Native approximate ordered or gapless TM-short alignment";
    module.def(
        "build_regular_spectral_token_bank_scales",
        &spectral::build_regular_spectral_token_bank_scales_native,
        py::arg("coordinates"),
        py::arg("scales"),
        py::arg("stride_fraction") = 0.5,
        py::arg("num_threads") = 0
    );
    module.def(
        "align_batch",
        &align_batch_native,
        py::arg("query_coordinates"),
        py::arg("target_coordinates"),
        py::arg("query_token_centroids"),
        py::arg("target_token_centroids"),
        py::arg("query_token_axes"),
        py::arg("target_token_axes"),
        py::arg("query_token_descriptors"),
        py::arg("target_token_descriptors"),
        py::arg("query_token_weights"),
        py::arg("target_token_weights"),
        py::arg("query_token_starts"),
        py::arg("target_token_starts"),
        py::arg("query_token_lengths"),
        py::arg("target_token_lengths"),
        py::arg("alignment_d0"),
        py::arg("min_matches"),
        py::arg("max_matches"),
        py::arg("support_pair_mode") = "equal_length",
        py::arg("pose_init") = "pca",
        py::arg("gap_open") = 0.0,
        py::arg("minimum_window") = "2-half",
        py::arg("scale_order") = "coarse_to_fine",
        py::arg("correspondence_pose_solver") = "full_refine",
        py::arg("initial_support_cutoff") = 0.5,
        py::arg("refinement_support_cutoff") = 0.75,
        py::arg("refinement_iterations") = 30,
        py::arg("seed_budget") = 0,
        py::arg("use_band") = true,
        py::arg("num_threads") = 0,
        py::arg("alignment_mode") = "ordered"
    );
    module.def(
        "align_indexed_pairs",
        &align_indexed_pairs_native,
        py::arg("query_coordinates"),
        py::arg("target_coordinates"),
        py::arg("query_indices"),
        py::arg("target_indices"),
        py::arg("query_token_centroids"),
        py::arg("target_token_centroids"),
        py::arg("query_token_axes"),
        py::arg("target_token_axes"),
        py::arg("query_token_descriptors"),
        py::arg("target_token_descriptors"),
        py::arg("query_token_weights"),
        py::arg("target_token_weights"),
        py::arg("query_token_starts"),
        py::arg("target_token_starts"),
        py::arg("query_token_lengths"),
        py::arg("target_token_lengths"),
        py::arg("alignment_d0"),
        py::arg("min_matches"),
        py::arg("max_matches"),
        py::arg("support_pair_mode") = "equal_length",
        py::arg("pose_init") = "pca",
        py::arg("gap_open") = 0.0,
        py::arg("minimum_window") = "2-half",
        py::arg("scale_order") = "coarse_to_fine",
        py::arg("correspondence_pose_solver") = "full_refine",
        py::arg("initial_support_cutoff") = 0.5,
        py::arg("refinement_support_cutoff") = 0.75,
        py::arg("refinement_iterations") = 30,
        py::arg("seed_budget") = 0,
        py::arg("use_band") = true,
        py::arg("num_threads") = 0,
        py::arg("alignment_mode") = "ordered"
    );
    module.def("max_threads", &available_threads);
    module.attr("DTYPE_CONTRACT_VERSION") = kDtypeContractVersion;
    module.attr("TM_SHORT_ALIGN_API_VERSION") = kTmShortAlignApiVersion;
    module.attr("COORD_DTYPE_NAME") = py::dtype::of<Scalar>().attr("name");
    module.attr("COORD_DTYPE_ITEMSIZE") = sizeof(Scalar);
    module.attr("RESULT_DTYPE_NAME") = py::dtype::of<ResultScalar>().attr("name");
    module.attr("RESULT_DTYPE_ITEMSIZE") = sizeof(ResultScalar);
#ifdef _OPENMP
    module.attr("OPENMP_ENABLED") = true;
#else
    module.attr("OPENMP_ENABLED") = false;
#endif
}

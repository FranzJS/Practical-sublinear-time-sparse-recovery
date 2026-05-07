#include "fastcs_cpp/hash_utils.hpp"
#include "fastcs_cpp/manuscript_signals.hpp"
#include "fastcs_cpp/study.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(fastcs_cpp_ext, m) {
  m.doc() = "Thin validation bindings for the native fastcs C++ benchmark port";
  m.def("splitmix64", &fastcs_cpp::splitmix64);
  m.def("hash_to_bucket", &fastcs_cpp::hash_to_bucket, py::arg("seed"), py::arg("index"), py::arg("modulo"), py::arg("stream") = 0);
  m.def("hash_to_sign", &fastcs_cpp::hash_to_sign, py::arg("seed"), py::arg("index"), py::arg("stream") = 0);
  m.def("scheduled_count_sketch_depth", &fastcs_cpp::scheduled_count_sketch_depth);
  m.def("analytical_rms_calibration_scale", &fastcs_cpp::analytical_rms_calibration_scale);
}
